"""Graph Builder node – writes entities and relationships to Neo4j."""

import logging
import re

from neo4j import GraphDatabase

from src.config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
from src.state import AgentState

logger = logging.getLogger(__name__)

LABEL_MAP = {
    "person": "Person",
    "company": "Company",
    "organization": "Organization",
    "location": "Location",
    "event": "Event",
    "legal_document": "LegalDocument",
}

_SAFE_REL = re.compile(r"[^A-Z0-9_]")


def _sanitize_rel_type(rel_type: str) -> str:
    return _SAFE_REL.sub("_", rel_type.upper().strip())


def _build_name_index(entities) -> dict[str, str]:
    """Build a mapping from all name variants to the canonical entity name.

    This handles cases where the extractor refers to "Timothy Overturf" but the
    entity was stored as "Timothy Silas Prugh Overturf". We map partial names
    (substrings) to the full canonical name so relationships can be matched.
    """
    canonical_names = {e.name for e in entities}
    alias_map: dict[str, str] = {}

    for name in canonical_names:
        alias_map[name] = name
        alias_map[name.lower()] = name

    # Build substring aliases: if "Timothy Overturf" is a substring of
    # "Timothy Silas Prugh Overturf", map the short form to the long form.
    sorted_names = sorted(canonical_names, key=len, reverse=True)
    for long_name in sorted_names:
        for short_name in sorted_names:
            if short_name != long_name and short_name.lower() in long_name.lower():
                if short_name not in alias_map or len(alias_map[short_name]) < len(long_name):
                    alias_map[short_name] = long_name
                    alias_map[short_name.lower()] = long_name

    return alias_map


def _resolve_name(name: str, alias_map: dict[str, str]) -> str | None:
    """Resolve a relationship endpoint name to a canonical entity name."""
    if name in alias_map:
        return alias_map[name]
    if name.lower() in alias_map:
        return alias_map[name.lower()]
    return None


def _get_driver():
    return GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))


def _clear_investigation(tx, investigation: str):
    """Only delete nodes belonging to this specific investigation."""
    tx.run("MATCH (n {investigation: $inv}) DETACH DELETE n", inv=investigation)


def _create_entity(tx, entity, investigation: str):
    label = LABEL_MAP.get(entity.entity_type, "Entity")
    flat_attrs = {k: str(v) for k, v in entity.attributes.items()}
    query = (
        f"MERGE (e:{label} {{name: $name, investigation: $inv}}) "
        f"SET e.entity_type = $entity_type "
        f"SET e += $attributes"
    )
    tx.run(query, name=entity.name, entity_type=entity.entity_type,
           attributes=flat_attrs, inv=investigation)


def _create_relationship(tx, source, target, rel_type, evidence, source_url, investigation: str):
    query = (
        f"MATCH (a {{name: $source, investigation: $inv}}) "
        f"MATCH (b {{name: $target, investigation: $inv}}) "
        f"MERGE (a)-[r:{rel_type}]->(b) "
        f"SET r.evidence = $evidence, r.source_url = $source_url"
    )
    try:
        tx.run(query, source=source, target=target,
               evidence=evidence, source_url=source_url, inv=investigation)
    except Exception:
        logger.warning("Failed to create relationship: %s -[%s]-> %s",
                       source, rel_type, target)


def _delete_orphans(tx, investigation: str):
    """Remove unconnected nodes belonging to this investigation only."""
    tx.run("MATCH (n {investigation: $inv}) WHERE NOT (n)--() DELETE n",
           inv=investigation)


def graph_builder_node(state: AgentState) -> dict:
    """Persist entities and relationships to Neo4j."""
    if not state.entities:
        logger.info("Graph builder: no entities to write")
        return {}

    investigation = state.target_name

    logger.info("Graph builder: writing %d entities, %d relationships for [%s]",
                len(state.entities), len(state.relationships), investigation)

    alias_map = _build_name_index(state.entities)

    try:
        driver = _get_driver()
        with driver.session() as session:
            session.execute_write(_clear_investigation, investigation)

            for entity in state.entities:
                session.execute_write(_create_entity, entity, investigation)

            resolved_count = 0
            for rel in state.relationships:
                rel_type = _sanitize_rel_type(rel.relation_type) or "RELATED_TO"
                source = _resolve_name(rel.source, alias_map)
                target = _resolve_name(rel.target, alias_map)

                if source and target:
                    session.execute_write(
                        _create_relationship, source, target,
                        rel_type, rel.evidence, rel.source_url,
                        investigation,
                    )
                    resolved_count += 1
                else:
                    logger.debug("Skipped unresolved rel: %s -> %s", rel.source, rel.target)

            session.execute_write(_delete_orphans, investigation)

            result = session.run(
                "MATCH (n {investigation: $inv}) RETURN count(n) as nodes",
                inv=investigation,
            )
            node_count = result.single()["nodes"]
            result = session.run(
                "MATCH (a {investigation: $inv})-[r]->(b) RETURN count(r) as rels",
                inv=investigation,
            )
            rel_count = result.single()["rels"]

        driver.close()
        logger.info("Graph builder: done — %d nodes, %d relationships (resolved %d/%d)",
                     node_count, rel_count, resolved_count, len(state.relationships))
    except Exception:
        logger.exception("Graph builder: Neo4j write failed — continuing without graph")

    return {}
