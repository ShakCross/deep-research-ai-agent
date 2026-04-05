"""Planner node – generates search queries using Gemini."""

import json
import logging

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

from src.config import GOOGLE_API_KEY, GEMINI_MODEL, MAX_QUERIES_PER_ITERATION
from src.retry import with_retry
from src.state import AgentState

logger = logging.getLogger(__name__)

_llm = ChatGoogleGenerativeAI(
    model=GEMINI_MODEL,
    google_api_key=GOOGLE_API_KEY,
    temperature=0.3,
    timeout=120,
)

SYSTEM_PROMPT = """You are an expert OSINT research planner. Your job is to generate
targeted web search queries to investigate a person for due-diligence purposes.

Rules:
- Generate {max_queries} diverse search queries.
- Cover these angles: biographical, professional history, financial ties,
  legal/regulatory, associations, public statements, news coverage.
- Do NOT repeat any query from the "already searched" list.
- On follow-up iterations, use the identified gaps to generate precise queries.
- Return ONLY a JSON array of strings. No markdown, no explanation.

Example output:
["John Doe CEO Acme Corp", "John Doe SEC filing", "John Doe lawsuit court records"]"""

FIRST_ITERATION_PROMPT = """Target: {target_name}

This is the FIRST search iteration. Generate broad discovery queries covering
all major angles (identity, career, companies, legal, financial, news).

Already searched: {completed}

Return a JSON array of query strings."""

FOLLOWUP_PROMPT = """Target: {target_name}

Iteration {iteration}. Previous searches found these facts:
{fact_summary}

Information GAPS to fill:
{gaps}

Already searched (do NOT repeat): {completed}

Generate targeted queries to fill the gaps above. Return a JSON array of query strings."""


def _summarize_facts(state: AgentState) -> str:
    if not state.extracted_facts:
        return "No facts extracted yet."
    lines = []
    for f in state.extracted_facts[:30]:
        lines.append(f"- [{f.category}] {f.claim}")
    return "\n".join(lines)


def planner_node(state: AgentState) -> dict:
    """Generate search queries for the current iteration."""
    logger.info("Planner: iteration %d", state.iteration)

    completed = json.dumps(state.completed_queries) if state.completed_queries else "[]"

    if state.iteration == 0:
        user_msg = FIRST_ITERATION_PROMPT.format(
            target_name=state.target_name,
            completed=completed,
        )
    else:
        user_msg = FOLLOWUP_PROMPT.format(
            target_name=state.target_name,
            iteration=state.iteration,
            fact_summary=_summarize_facts(state),
            gaps=json.dumps(state.gaps) if state.gaps else "None identified yet",
            completed=completed,
        )

    @with_retry(max_retries=2, base_delay=2.0)
    def _invoke_planner():
        return _llm.invoke([
            SystemMessage(content=SYSTEM_PROMPT.format(max_queries=MAX_QUERIES_PER_ITERATION)),
            HumanMessage(content=user_msg),
        ])

    try:
        response = _invoke_planner()
    except Exception:
        logger.exception("Planner: LLM call failed after retries")
        return {"search_queries": [], "iteration": state.iteration + 1}

    raw = response.content.strip()
    # Strip markdown fences if the model wraps the output
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()

    try:
        queries = json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("Planner returned non-JSON, falling back to line split")
        queries = [line.strip().strip('"') for line in raw.splitlines() if line.strip()]

    queries = [q for q in queries if q not in state.completed_queries][:MAX_QUERIES_PER_ITERATION]
    logger.info("Planner generated %d queries", len(queries))

    return {"search_queries": queries, "iteration": state.iteration + 1}
