from __future__ import annotations

from typing import Annotated
from pydantic import BaseModel, Field
from langgraph.graph.message import add_messages


# ── Structured data models ────────────────────────────────────────────

class SearchResult(BaseModel):
    query: str
    title: str
    url: str
    content: str
    score: float = 0.0


class Fact(BaseModel):
    claim: str
    category: str  # biographical, professional, financial, legal, association
    source_url: str
    raw_quote: str = ""
    confidence: float = 0.0  # 0-1, set by analyzer


class Entity(BaseModel):
    name: str
    entity_type: str  # person, company, organization, location, event
    attributes: dict = Field(default_factory=dict)


class Relationship(BaseModel):
    source: str
    target: str
    relation_type: str  # e.g. CEO_OF, ASSOCIATED_WITH, INVESTED_IN
    evidence: str = ""
    source_url: str = ""


class RiskFlag(BaseModel):
    description: str
    severity: str  # low, medium, high, critical
    evidence: list[str] = Field(default_factory=list)
    source_urls: list[str] = Field(default_factory=list)


# ── LangGraph agent state ─────────────────────────────────────────────

class AgentState(BaseModel):
    """Shared state flowing through every node in the LangGraph."""

    target_name: str = ""

    # Search loop
    search_queries: list[str] = Field(default_factory=list)
    completed_queries: list[str] = Field(default_factory=list)
    search_results: list[SearchResult] = Field(default_factory=list)

    # Extraction
    extracted_facts: list[Fact] = Field(default_factory=list)
    entities: list[Entity] = Field(default_factory=list)
    relationships: list[Relationship] = Field(default_factory=list)

    # Analysis
    risk_flags: list[RiskFlag] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    continue_searching: bool = True

    # Loop control
    iteration: int = 0
    max_iterations: int = 5

    # Output
    report: str = ""
