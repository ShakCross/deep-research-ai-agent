"""Extractor node – pulls structured facts from search results using Gemini."""

import json
import logging

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

from src.config import GOOGLE_API_KEY, GEMINI_MODEL
from src.retry import with_retry
from src.state import AgentState, Fact, Entity, Relationship

logger = logging.getLogger(__name__)

_llm = ChatGoogleGenerativeAI(
    model=GEMINI_MODEL,
    google_api_key=GOOGLE_API_KEY,
    temperature=0.1,
    timeout=180,
)

SYSTEM_PROMPT = """You are an expert intelligence analyst extracting structured data
from web search results about a target person.

For each search result provided, extract:

1. **facts** – verifiable claims with these fields:
   - claim (string): the factual statement
   - category (string): one of biographical, professional, financial, legal, association
   - source_url (string): the URL this fact came from
   - raw_quote (string): exact supporting quote from the text

2. **entities** – people, companies, organizations, locations mentioned:
   - name (string)
   - entity_type (string): person, company, organization, location, event
   - attributes (object): any key details (role, founding year, etc.)

3. **relationships** – connections between entities:
   - source (string): entity name
   - target (string): entity name
   - relation_type (string): e.g. CEO_OF, FOUNDED, INVESTED_IN, PARTNER_OF, SUED_BY
   - evidence (string): brief supporting text
   - source_url (string)

Rules:
- Only extract what is explicitly stated or strongly implied. Never fabricate.
- Deduplicate: skip facts/entities already in the "existing" lists.
- Return valid JSON with keys: facts, entities, relationships.
- No markdown fences, no explanation outside the JSON."""

EXTRACTION_PROMPT = """Target person: {target_name}

=== EXISTING FACTS (do not duplicate) ===
{existing_facts}

=== NEW SEARCH RESULTS TO PROCESS ===
{results_block}

Extract facts, entities, and relationships from the NEW results only.
Return JSON with keys: facts, entities, relationships."""


def _build_results_block(state: AgentState) -> str:
    """Format only unprocessed search results for the prompt."""
    processed_urls = {f.source_url for f in state.extracted_facts}
    new_results = [r for r in state.search_results if r.url not in processed_urls]

    if not new_results:
        return "No new results to process."

    blocks = []
    for r in new_results[:10]:  # cap to avoid token overflow
        blocks.append(
            f"URL: {r.url}\nTitle: {r.title}\nContent:\n{r.content[:1500]}\n---"
        )
    return "\n".join(blocks)


def _existing_facts_summary(state: AgentState) -> str:
    if not state.extracted_facts:
        return "None yet."
    return "\n".join(f"- {f.claim}" for f in state.extracted_facts[:40])


def extractor_node(state: AgentState) -> dict:
    """Extract structured facts, entities, and relationships from new search results."""
    results_block = _build_results_block(state)
    if results_block == "No new results to process.":
        logger.info("Extractor: nothing new to process")
        return {}

    logger.info("Extractor: processing new results")

    @with_retry(max_retries=2, base_delay=3.0)
    def _invoke_extractor():
        return _llm.invoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=EXTRACTION_PROMPT.format(
                target_name=state.target_name,
                existing_facts=_existing_facts_summary(state),
                results_block=results_block,
            )),
        ])

    try:
        response = _invoke_extractor()
    except Exception:
        logger.exception("Extractor: LLM call failed after retries, skipping batch")
        return {}

    raw = response.content.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        logger.error("Extractor JSON parse failed: %s", raw[:300])
        return {}

    new_facts = [Fact(**f) for f in data.get("facts", [])]
    new_entities = [Entity(**e) for e in data.get("entities", [])]
    new_relationships = [Relationship(**r) for r in data.get("relationships", [])]

    # Merge with existing (simple dedup by claim text / entity name)
    existing_claims = {f.claim for f in state.extracted_facts}
    merged_facts = list(state.extracted_facts) + [f for f in new_facts if f.claim not in existing_claims]

    existing_entity_names = {e.name for e in state.entities}
    merged_entities = list(state.entities) + [e for e in new_entities if e.name not in existing_entity_names]

    existing_rels = {(r.source, r.target, r.relation_type) for r in state.relationships}
    merged_rels = list(state.relationships) + [
        r for r in new_relationships if (r.source, r.target, r.relation_type) not in existing_rels
    ]

    logger.info("Extractor: %d new facts, %d new entities, %d new relationships",
                len(merged_facts) - len(state.extracted_facts),
                len(merged_entities) - len(state.entities),
                len(merged_rels) - len(state.relationships))

    return {
        "extracted_facts": merged_facts,
        "entities": merged_entities,
        "relationships": merged_rels,
    }
