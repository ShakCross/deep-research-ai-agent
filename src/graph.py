"""LangGraph state machine – wires all nodes into the research agent."""

from langgraph.graph import StateGraph, START, END

from src.state import AgentState
from src.nodes.planner import planner_node
from src.nodes.searcher import searcher_node
from src.nodes.extractor import extractor_node
from src.nodes.analyzer import analyzer_node
from src.nodes.graph_builder import graph_builder_node
from src.nodes.reporter import reporter_node


def _should_continue(state: AgentState) -> str:
    """Conditional edge: loop back to planner or proceed to graph building."""
    if state.continue_searching and state.iteration < state.max_iterations:
        return "planner"
    return "graph_builder"


def build_graph() -> StateGraph:
    """Construct and compile the research agent graph."""

    graph = StateGraph(AgentState)

    # Register nodes
    graph.add_node("planner", planner_node)
    graph.add_node("searcher", searcher_node)
    graph.add_node("extractor", extractor_node)
    graph.add_node("analyzer", analyzer_node)
    graph.add_node("graph_builder", graph_builder_node)
    graph.add_node("reporter", reporter_node)

    # Linear flow: planner → searcher → extractor → analyzer
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "searcher")
    graph.add_edge("searcher", "extractor")
    graph.add_edge("extractor", "analyzer")

    # Conditional: analyzer decides to loop or finalize
    graph.add_conditional_edges("analyzer", _should_continue, {
        "planner": "planner",
        "graph_builder": "graph_builder",
    })

    # Finalization: graph_builder → reporter → END
    graph.add_edge("graph_builder", "reporter")
    graph.add_edge("reporter", END)

    return graph.compile()
