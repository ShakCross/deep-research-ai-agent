"""Evaluation script — scores the agent's findings against ground truth personas."""

import json
import logging
import sys
import os

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage, HumanMessage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import ANTHROPIC_API_KEY, CLAUDE_MODEL
from src.graph import build_graph
from src.state import AgentState

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-28s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

_judge_llm = ChatAnthropic(
    model=CLAUDE_MODEL,
    anthropic_api_key=ANTHROPIC_API_KEY,
    temperature=0.0,
    max_tokens=4096,
)

JUDGE_PROMPT = """You are an evaluation judge. You must determine whether the agent's
findings contain each expected fact from the ground truth.

For EACH expected fact below, respond with FOUND or MISSED and a brief reason.

Rules:
- A fact is FOUND if the agent's report or extracted facts contain the same information,
  even if worded differently. Partial matches count if the core claim is present.
- A fact is MISSED only if no matching information appears anywhere in the agent's output.
- Be generous with matching — synonyms, paraphrases, and approximate numbers count.

Expected facts to check:
{expected_facts}

=== AGENT'S EXTRACTED FACTS ===
{agent_facts}

=== AGENT'S REPORT ===
{agent_report}

Respond with a JSON array where each item has:
- "expected": the expected fact string
- "status": "FOUND" or "MISSED"
- "reason": brief explanation

Return ONLY the JSON array, no markdown fences."""


def load_persona(name: str) -> dict | None:
    """Load a persona from personas.json by name (partial match)."""
    personas_path = os.path.join(os.path.dirname(__file__), "personas.json")
    with open(personas_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    for persona in data["personas"]:
        if name.lower() in persona["name"].lower():
            return persona

    return None


def run_evaluation(target_name: str, max_iterations: int = 5):
    """Run the agent and evaluate its findings against ground truth."""
    persona = load_persona(target_name)
    if not persona:
        logger.error("No persona found matching: %s", target_name)
        available = [p["name"] for p in json.load(
            open(os.path.join(os.path.dirname(__file__), "personas.json"))
        )["personas"]]
        logger.error("Available personas: %s", available)
        return

    logger.info("=" * 60)
    logger.info("EVALUATION: %s", persona["name"])
    logger.info("=" * 60)

    # Run the agent
    logger.info("Running agent...")
    graph = build_graph()
    initial_state = AgentState(
        target_name=persona["name"],
        max_iterations=max_iterations,
    )

    final_state = None
    for step in graph.stream(initial_state.model_dump(), stream_mode="values"):
        final_state = AgentState(**step)

    if final_state is None or not final_state.report:
        logger.error("Agent failed to produce output")
        return

    logger.info("Agent finished: %d facts, %d entities, %d risks",
                len(final_state.extracted_facts),
                len(final_state.entities),
                len(final_state.risk_flags))

    # Save the report
    from src.main import save_report
    report_path = save_report(final_state.report, persona["name"])
    logger.info("Report saved to %s", report_path)

    # Collect all expected facts across difficulty levels
    expected = persona["expected_findings"]
    all_expected: list[tuple[str, str]] = []  # (difficulty, fact)
    for difficulty in ("easy", "medium", "hard"):
        for fact in expected.get(difficulty, []):
            all_expected.append((difficulty, fact))

    # Use Claude as a judge to match facts
    expected_list = "\n".join(
        f"- [{diff}] {fact}" for diff, fact in all_expected
    )
    agent_facts_text = "\n".join(
        f"- [{f.category}] {f.claim}" for f in final_state.extracted_facts
    )

    logger.info("Judging %d expected facts against %d agent facts...",
                len(all_expected), len(final_state.extracted_facts))

    response = _judge_llm.invoke([
        SystemMessage(content="You are an evaluation judge."),
        HumanMessage(content=JUDGE_PROMPT.format(
            expected_facts=expected_list,
            agent_facts=agent_facts_text,
            agent_report=final_state.report,
        )),
    ])

    raw = response.content.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()

    try:
        results = json.loads(raw)
    except json.JSONDecodeError:
        logger.error("Judge returned invalid JSON: %s", raw[:500])
        return

    # Score results
    scores = {"easy": {"found": 0, "total": 0},
              "medium": {"found": 0, "total": 0},
              "hard": {"found": 0, "total": 0}}

    found_list = []
    missed_list = []

    for (difficulty, fact), result in zip(all_expected, results):
        scores[difficulty]["total"] += 1
        status = result.get("status", "MISSED").upper()
        reason = result.get("reason", "")

        if status == "FOUND":
            scores[difficulty]["found"] += 1
            found_list.append(f"  [OK]  [{difficulty}] {fact}")
        else:
            missed_list.append(f"  [MISS] [{difficulty}] {fact} — {reason}")

    # Print scorecard
    total_found = sum(s["found"] for s in scores.values())
    total_expected = sum(s["total"] for s in scores.values())

    print("\n" + "=" * 70)
    print(f"  EVALUATION SCORECARD: {persona['name']}")
    print("=" * 70)

    for diff in ("easy", "medium", "hard"):
        s = scores[diff]
        pct = (s["found"] / s["total"] * 100) if s["total"] else 0
        filled = int(pct / 5)
        bar = "#" * filled + "-" * (20 - filled)
        print(f"  {diff:>6} facts:  {s['found']:>2}/{s['total']:<2}  [{bar}]  {pct:.0f}%")

    overall_pct = (total_found / total_expected * 100) if total_expected else 0
    filled = int(overall_pct / 5)
    print(f"  {'TOTAL':>6}:       {total_found:>2}/{total_expected:<2}  [{'#' * filled + '-' * (20 - filled)}]  {overall_pct:.0f}%")

    print(f"\n  FOUND ({len(found_list)}):")
    for line in found_list:
        try:
            print(line)
        except UnicodeEncodeError:
            print(line.encode("ascii", errors="replace").decode())

    print(f"\n  MISSED ({len(missed_list)}):")
    for line in missed_list:
        try:
            print(line)
        except UnicodeEncodeError:
            print(line.encode("ascii", errors="replace").decode())

    print("=" * 70)

    # Save results
    os.makedirs("logs", exist_ok=True)
    slug = persona["name"].lower().replace(" ", "_").replace(",", "")[:40]
    log_path = f"logs/eval_{slug}.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump({
            "persona": persona["name"],
            "scores": scores,
            "total_found": total_found,
            "total_expected": total_expected,
            "overall_pct": overall_pct,
            "details": [
                {"difficulty": d, "fact": fact, "status": r.get("status"), "reason": r.get("reason")}
                for (d, fact), r in zip(all_expected, results)
            ],
            "agent_stats": {
                "facts": len(final_state.extracted_facts),
                "entities": len(final_state.entities),
                "relationships": len(final_state.relationships),
                "risk_flags": len(final_state.risk_flags),
                "iterations": final_state.iteration,
            },
        }, f, indent=2)

    logger.info("Evaluation log saved to %s", log_path)
    return overall_pct


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m evaluation.evaluate <persona name>")
        print("Example: python -m evaluation.evaluate Timothy")
        sys.exit(1)

    target = sys.argv[1]
    from src.config import MAX_SEARCH_ITERATIONS
    max_iter = int(sys.argv[2]) if len(sys.argv) > 2 else MAX_SEARCH_ITERATIONS
    run_evaluation(target, max_iter)
