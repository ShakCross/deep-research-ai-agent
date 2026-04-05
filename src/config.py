import os
from dotenv import load_dotenv

load_dotenv()


GOOGLE_API_KEY = os.environ["GOOGLE_API_KEY"]
ANTHROPIC_API_KEY = os.environ["ANTHROPIC_API_KEY"]
TAVILY_API_KEY = os.environ["TAVILY_API_KEY"]

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")

LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY", "")

# Agent defaults
MAX_SEARCH_ITERATIONS = 3
SEARCH_RESULTS_PER_QUERY = 5
MAX_QUERIES_PER_ITERATION = 6

# Model names
GEMINI_MODEL = "gemini-2.5-flash-lite"
CLAUDE_MODEL = "claude-sonnet-4-20250514"
