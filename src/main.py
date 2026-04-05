"""CLI entry point for the Deep Research AI Agent."""

import argparse
import logging
import os
import sys
from datetime import datetime

from src.graph import build_graph
from src.state import AgentState

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-28s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def run_agent(target_name: str, max_iterations: int = 5) -> str:
    """Execute the research agent and return the report."""
    logger.info("Starting research on: %s", target_name)

    graph = build_graph()

    initial_state = AgentState(
        target_name=target_name,
        max_iterations=max_iterations,
    )

    # Stream node execution for real-time progress
    final_state = None
    for step in graph.stream(initial_state.model_dump(), stream_mode="values"):
        node_state = AgentState(**step)
        facts = len(node_state.extracted_facts)
        entities = len(node_state.entities)
        risks = len(node_state.risk_flags)
        iteration = node_state.iteration
        logger.info(
            "Progress │ iter=%d  facts=%d  entities=%d  risks=%d",
            iteration, facts, entities, risks,
        )
        final_state = node_state

    if final_state is None or not final_state.report:
        logger.error("Agent finished without producing a report")
        return ""

    return final_state.report


def save_report(report: str, target_name: str) -> str:
    """Save the report to the reports/ directory."""
    os.makedirs("reports", exist_ok=True)
    slug = target_name.lower().replace(" ", "_").replace(",", "")[:40]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"reports/{slug}_{timestamp}.md"

    with open(filename, "w", encoding="utf-8") as f:
        f.write(report)

    return filename


def main():
    parser = argparse.ArgumentParser(
        description="Deep Research AI Agent — autonomous due-diligence investigator"
    )
    parser.add_argument(
        "target",
        help='Name of the person to investigate (e.g. "Timothy Overturf, CEO of Sisu Capital")',
    )
    parser.add_argument(
        "--max-iterations", type=int, default=5,
        help="Maximum search loop iterations (default: 5)",
    )
    args = parser.parse_args()

    report = run_agent(args.target, args.max_iterations)

    if report:
        filepath = save_report(report, args.target)
        logger.info("Report saved to %s", filepath)
        print("\n" + "=" * 80)
        print(report)
        print("=" * 80)
    else:
        logger.error("No report generated")
        sys.exit(1)


if __name__ == "__main__":
    main()
