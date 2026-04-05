"""Reporter node – generates the final risk assessment report using Claude."""

import logging

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage, HumanMessage

from src.config import ANTHROPIC_API_KEY, CLAUDE_MODEL
from src.state import AgentState

logger = logging.getLogger(__name__)

_llm = ChatAnthropic(
    model=CLAUDE_MODEL,
    anthropic_api_key=ANTHROPIC_API_KEY,
    temperature=0.3,
    max_tokens=8192,
)

SYSTEM_PROMPT = """You are a senior intelligence analyst writing a due-diligence report.

Write a comprehensive, professional risk assessment report in Markdown using the
structured data provided. The report MUST include these sections:

1. **Executive Summary** – 2-3 sentence overview of the subject and key findings.
2. **Subject Profile** – verified biographical and professional details.
3. **Key Findings** – organized by category (professional, financial, legal, associations).
4. **Risk Assessment** – each risk flag with severity rating and supporting evidence.
5. **Connection Map** – narrative summary of the most important relationships.
6. **Confidence Matrix** – table of major claims with confidence scores (Low/Medium/High).
7. **Information Gaps** – what remains unknown or unverified.
8. **Sources** – numbered list of all URLs cited.

Guidelines:
- Be factual. Never fabricate information.
- Use the confidence scores provided. Flag low-confidence items explicitly.
- Severity ratings: Low / Medium / High / Critical.
- Write in a neutral, professional tone suitable for a compliance audience."""

REPORT_PROMPT = """Target: {target_name}

=== VERIFIED FACTS ({fact_count}) ===
{facts_block}

=== ENTITIES ({entity_count}) ===
{entities_block}

=== RELATIONSHIPS ({rel_count}) ===
{rels_block}

=== RISK FLAGS ({risk_count}) ===
{risks_block}

=== INFORMATION GAPS ===
{gaps_block}

Generate the full risk assessment report in Markdown."""


def _format_facts(state: AgentState) -> str:
    lines = []
    for f in state.extracted_facts:
        conf_label = "High" if f.confidence >= 0.7 else "Medium" if f.confidence >= 0.4 else "Low"
        lines.append(f"- [{f.category}] {f.claim} (confidence: {conf_label}, source: {f.source_url})")
    return "\n".join(lines) or "None"


def _format_entities(state: AgentState) -> str:
    lines = []
    for e in state.entities:
        attrs = ", ".join(f"{k}={v}" for k, v in e.attributes.items()) if e.attributes else ""
        lines.append(f"- {e.name} ({e.entity_type}) {attrs}")
    return "\n".join(lines) or "None"


def _format_rels(state: AgentState) -> str:
    return "\n".join(
        f"- {r.source} --[{r.relation_type}]--> {r.target}: {r.evidence}"
        for r in state.relationships
    ) or "None"


def _format_risks(state: AgentState) -> str:
    lines = []
    for r in state.risk_flags:
        evidence = "; ".join(r.evidence) if r.evidence else "N/A"
        lines.append(f"- [{r.severity.upper()}] {r.description} | Evidence: {evidence}")
    return "\n".join(lines) or "None identified"


def _format_gaps(state: AgentState) -> str:
    return "\n".join(f"- {g}" for g in state.gaps) or "None"


def reporter_node(state: AgentState) -> dict:
    """Generate the final Markdown risk assessment report."""
    logger.info("Reporter: generating final report")

    try:
        response = _llm.invoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=REPORT_PROMPT.format(
                target_name=state.target_name,
                fact_count=len(state.extracted_facts),
                facts_block=_format_facts(state),
                entity_count=len(state.entities),
                entities_block=_format_entities(state),
                rel_count=len(state.relationships),
                rels_block=_format_rels(state),
                risk_count=len(state.risk_flags),
                risks_block=_format_risks(state),
                gaps_block=_format_gaps(state),
            )),
        ])
    except Exception:
        logger.exception("Reporter: LLM call failed, generating fallback report")
        return {"report": _fallback_report(state)}

    report = response.content.strip()
    logger.info("Reporter: report generated (%d chars)", len(report))

    return {"report": report}


def _fallback_report(state: AgentState) -> str:
    """Generate a minimal report when the LLM call fails."""
    lines = [f"# Due Diligence Report: {state.target_name}", ""]
    lines.append("## Facts Discovered")
    for f in state.extracted_facts:
        lines.append(f"- [{f.category}] {f.claim} (source: {f.source_url})")
    lines.append("")
    lines.append("## Risk Flags")
    for r in state.risk_flags:
        lines.append(f"- [{r.severity}] {r.description}")
    lines.append("")
    lines.append("*Note: Full report generation failed. This is a raw data fallback.*")
    return "\n".join(lines)
