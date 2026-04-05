"""Analyzer node – assesses risks, scores confidence, finds gaps using Claude."""

import json
import logging

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage, HumanMessage

from src.config import ANTHROPIC_API_KEY, CLAUDE_MODEL
from src.state import AgentState, RiskFlag

logger = logging.getLogger(__name__)

_llm = ChatAnthropic(
    model=CLAUDE_MODEL,
    anthropic_api_key=ANTHROPIC_API_KEY,
    temperature=0.2,
    max_tokens=4096,
)

SYSTEM_PROMPT = """You are a senior risk analyst reviewing intelligence gathered on
a target individual. Your job is to:

1. **Score confidence** for each fact (0.0–1.0) based on how many independent
   sources support it and how credible those sources are.
2. **Identify risk flags** – red flags such as:
   - Lawsuits, regulatory actions, sanctions
   - Shell companies or opaque corporate structures
   - Inconsistent biographical claims across sources
   - Connections to politically exposed or controversial persons
   - Unexplained gaps in career timeline
   - Negative press or fraud allegations
3. **Identify information gaps** – important areas where data is missing:
   - Education details, early career, financial disclosures, etc.
4. **Decide** whether to continue searching or stop.

Return valid JSON with these keys:
- confidence_updates: list of {claim: str, confidence: float}
- risk_flags: list of {description: str, severity: "low"|"medium"|"high"|"critical", evidence: [str], source_urls: [str]}
- gaps: list of strings describing missing info
- continue_searching: boolean (true if important gaps remain AND more searching could help)

No markdown, no explanation outside the JSON."""

ANALYSIS_PROMPT = """Target: {target_name}
Iteration: {iteration} / {max_iterations}

=== FACTS GATHERED ({fact_count}) ===
{facts_block}

=== ENTITIES ({entity_count}) ===
{entities_block}

=== RELATIONSHIPS ({rel_count}) ===
{rels_block}

=== PREVIOUS RISK FLAGS ===
{existing_risks}

Analyze the above. Return JSON with confidence_updates, risk_flags, gaps, continue_searching."""


def _format_facts(state: AgentState) -> str:
    lines = []
    for f in state.extracted_facts:
        lines.append(f"- [{f.category}] {f.claim} (source: {f.source_url})")
    return "\n".join(lines) or "None"


def _format_entities(state: AgentState) -> str:
    return "\n".join(f"- {e.name} ({e.entity_type})" for e in state.entities) or "None"


def _format_rels(state: AgentState) -> str:
    return "\n".join(
        f"- {r.source} --[{r.relation_type}]--> {r.target}" for r in state.relationships
    ) or "None"


def _format_risks(state: AgentState) -> str:
    if not state.risk_flags:
        return "None identified yet."
    return "\n".join(f"- [{r.severity}] {r.description}" for r in state.risk_flags)


def analyzer_node(state: AgentState) -> dict:
    """Analyze gathered intel, score confidence, flag risks, find gaps."""
    logger.info("Analyzer: iteration %d, %d facts, %d entities",
                state.iteration, len(state.extracted_facts), len(state.entities))

    try:
        response = _llm.invoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=ANALYSIS_PROMPT.format(
                target_name=state.target_name,
                iteration=state.iteration,
                max_iterations=state.max_iterations,
                fact_count=len(state.extracted_facts),
                facts_block=_format_facts(state),
                entity_count=len(state.entities),
                entities_block=_format_entities(state),
                rel_count=len(state.relationships),
                rels_block=_format_rels(state),
                existing_risks=_format_risks(state),
            )),
        ])
    except Exception:
        logger.exception("Analyzer: LLM call failed, stopping search loop")
        return {"continue_searching": False}

    raw = response.content.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        logger.error("Analyzer JSON parse failed: %s", raw[:300])
        return {"continue_searching": False}

    # Apply confidence updates
    updated_facts = list(state.extracted_facts)
    conf_map = {c["claim"]: c["confidence"] for c in data.get("confidence_updates", [])}
    for fact in updated_facts:
        if fact.claim in conf_map:
            fact.confidence = conf_map[fact.claim]

    new_risk_flags = [RiskFlag(**rf) for rf in data.get("risk_flags", [])]
    merged_risks = list(state.risk_flags) + new_risk_flags

    gaps = data.get("gaps", [])
    should_continue = data.get("continue_searching", False)

    # Force stop if we've hit max iterations
    if state.iteration >= state.max_iterations:
        should_continue = False
        logger.info("Analyzer: max iterations reached, stopping")

    logger.info("Analyzer: %d risk flags, %d gaps, continue=%s",
                len(new_risk_flags), len(gaps), should_continue)

    return {
        "extracted_facts": updated_facts,
        "risk_flags": merged_risks,
        "gaps": gaps,
        "continue_searching": should_continue,
    }
