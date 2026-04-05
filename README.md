# Deep Research AI Agent

Autonomous due-diligence research agent that investigates individuals to uncover hidden connections, potential risks, and strategic insights. Built with **LangGraph** for orchestration, **LangSmith** for observability, and **Neo4j** for identity graph visualization.

## Architecture

```
┌──────────┐     ┌──────────┐     ┌───────────┐     ┌──────────┐
│ Planner  │────▶│ Searcher │────▶│ Extractor │────▶│ Analyzer │
│ (Gemini) │     │ (Tavily) │     │ (Gemini)  │     │ (Claude) │
└──────────┘     └──────────┘     └───────────┘     └──────────┘
     ▲                                                   │
     │              loop if gaps remain                  │
     └───────────────────────────────────────────────────┘
                                                         │
                                               ┌─────────▼─────────┐
                                               │   Graph Builder   │
                                               │     (Neo4j)       │
                                               └─────────┬─────────┘
                                                         │
                                               ┌─────────▼─────────┐
                                               │     Reporter      │
                                               │    (Claude)       │
                                               └───────────────────┘
```

**Multi-Model Strategy:**

| Model | Role | Why |
|-------|------|-----|
| Gemini (`gemini-2.5-flash-lite`) | Query planning, fact extraction | Fast structured output, grounding capability |
| Claude (`claude-sonnet-4-20250514`) | Risk analysis, report generation | Strong reasoning, long-context analytical writing |

**Node Responsibilities:**

1. **Planner** — generates targeted search queries based on gaps in current knowledge
2. **Searcher** — executes queries via Tavily's advanced search API
3. **Extractor** — pulls structured facts, entities, and relationships from raw results
4. **Analyzer** — assesses risks, scores confidence, identifies gaps, decides whether to continue
5. **Graph Builder** — writes entities and relationships to Neo4j with typed labels (scoped per investigation)
6. **Reporter** — produces a comprehensive Markdown risk assessment report

## Evaluation Results

Benchmarked against manually curated ground truth with expected findings at three difficulty levels:

| Persona | Easy | Medium | Hard | **Total** |
|---------|------|--------|------|-----------|
| Timothy Overturf, CEO of Sisu Capital | 5/5 (100%) | 6/8 (75%) | 2/7 (29%) | **13/20 (65%)** |
| Baba Nadimpalli, Former CEO of SKAEL | 5/5 (100%) | 8/8 (100%) | 5/9 (56%) | **18/22 (82%)** |
| Paul Pereira, Former CEO of Alfi Inc. | 4/4 (100%) | 6/8 (75%) | 6/7 (86%) | **16/19 (84%)** |
| **Average** | **100%** | **83%** | **57%** | **77%** |

- 100% recall on easy facts across all personas
- Uses Claude as an LLM judge for fuzzy fact matching (paraphrases, synonyms count)
- Each evaluation run takes ~3-5 minutes per persona

## Setup

### Prerequisites

- Python 3.10+
- API keys for: Google AI (Gemini), Anthropic (Claude), Tavily, LangSmith
- Neo4j instance (free tier on [Neo4j Aura](https://console.neo4j.io/) works)

### Installation

```bash
# Clone the repository
git clone <repo-url>
cd deep-research-ai-agent

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

### Environment Variables

Create a `.env` file in the project root:

```
GOOGLE_API_KEY=your_google_api_key
ANTHROPIC_API_KEY=your_anthropic_api_key
TAVILY_API_KEY=your_tavily_api_key

NEO4J_URI=neo4j+ssc://your-instance.databases.neo4j.io
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_neo4j_password

LANGCHAIN_TRACING_V2=true
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=your_langsmith_api_key
LANGCHAIN_PROJECT=deep-research-agent
```

> **Note:** Neo4j Aura requires `neo4j+ssc://` (not `neo4j+s://`) for SSL certificate handling.

## Usage

### Run the Agent

```bash
python -m src.main "Timothy Overturf, CEO of Sisu Capital"
```

Optional flags:

```bash
python -m src.main "John Doe, CTO of Acme Corp" --max-iterations 5
```

Reports are saved to the `reports/` directory as timestamped Markdown files.

### Run the Evaluation

The evaluation script runs the agent on a persona and scores findings against ground truth using Claude as a judge.

```bash
# Run against a specific persona (partial name match)
python -m evaluation.evaluate "Timothy Overturf"
python -m evaluation.evaluate "Baba Nadimpalli"
python -m evaluation.evaluate "Paul Pereira"

# Custom iteration limit
python -m evaluation.evaluate "Timothy Overturf" 5
```

Results are printed as a scorecard and saved to `logs/` as JSON.

### View the Identity Graph

Each investigation is scoped in Neo4j — all personas coexist in the same database.

```cypher
-- View all investigations at once
MATCH p=()-[]->() RETURN p LIMIT 500

-- View a specific persona's graph
MATCH p=(a)-[]->(b)
WHERE a.investigation = "Timothy Overturf, CEO of Sisu Capital"
RETURN p

-- List all nodes for a persona
MATCH (n {investigation: "Baba Nadimpalli, Former CEO of SKAEL"})
RETURN n
```

Nodes are labeled by type: `Person`, `Company`, `Organization`, `Location`, `Event`.
Relationships use dynamic types: `CEO_OF`, `FOUNDED`, `CHARGED_BY`, `SUSPENDED_BY`, etc.

## Project Structure

```
deep-research-ai-agent/
├── src/
│   ├── __init__.py
│   ├── config.py           # Environment variables and constants
│   ├── state.py            # Pydantic models (AgentState, Fact, Entity, etc.)
│   ├── graph.py            # LangGraph state machine definition
│   ├── main.py             # CLI entry point
│   ├── retry.py            # Exponential backoff retry utility
│   └── nodes/
│       ├── __init__.py
│       ├── planner.py      # Search query generation (Gemini)
│       ├── searcher.py     # Web search execution (Tavily)
│       ├── extractor.py    # Structured data extraction (Gemini)
│       ├── analyzer.py     # Risk assessment & gap analysis (Claude)
│       ├── graph_builder.py# Neo4j graph population (scoped per investigation)
│       └── reporter.py     # Report generation (Claude)
├── evaluation/
│   ├── __init__.py
│   ├── evaluate.py         # Evaluation script with recall scoring
│   ├── personas.json       # 3 test persona profiles with expected findings
│   └── ground_truth.json   # 25 detailed facts for primary target
├── reports/                # Generated risk assessment reports (gitignored)
├── logs/                   # Evaluation logs as JSON (gitignored)
├── requirements.txt
├── PLAN.md                 # Implementation plan
├── CLAUDE.MD               # Full project context
├── .env                    # API keys (not committed)
├── .gitignore
└── README.md
```

## Design Decisions & Trade-offs

**Why two models instead of one?**
Gemini excels at fast, structured extraction from search results (grounding + JSON output). Claude excels at nuanced reasoning and professional-grade analytical writing. Using each where it's strongest produces better results than either alone.

**Why Tavily over raw Google Search?**
Tavily returns pre-extracted content with relevance scores, eliminating the need for HTML parsing and significantly reducing token usage in the extraction step.

**Why Neo4j Aura?**
Zero infrastructure overhead. The free tier handles the scale of a single investigation comfortably, and the Aura browser provides built-in graph visualization.

**Why scoped investigations?**
Each persona's graph is tagged with an `investigation` property. Re-running a persona only replaces that persona's subgraph — others stay untouched. This allows multiple investigations to coexist and be visualized together or separately.

**Search iteration limit (default: 3)**
Balances thoroughness against cost and time. Each iteration takes ~30-60 seconds. The analyzer can stop early if it determines sufficient coverage.

**Claude as evaluation judge**
Instead of exact string matching, the evaluation script uses Claude to judge whether agent findings match expected facts. This handles paraphrases, synonyms, and partial matches robustly.

## Error Handling

- All LLM calls wrapped in `try/except` with graceful degradation
- Retry with exponential backoff (`src/retry.py`) on all API calls (Gemini, Claude, Tavily)
- Rate limiting between Tavily API calls to avoid 429 errors
- Reporter generates a fallback raw-data report if Claude is unavailable
- Neo4j connection failures are logged but don't crash the agent
- Planner falls back to line-split parsing if Gemini returns non-JSON

## Monitoring with LangSmith

All agent runs are traced to LangSmith when `LANGCHAIN_TRACING_V2=true`. You can:

- View the full execution graph for each run
- Inspect token usage per node
- Debug slow steps or failures
- Compare runs across different personas
