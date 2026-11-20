"""
rag_engine/agent_graph.py — Enterprise Agentic State Machine powered by LangGraph.
Orchestrates Query Analysis, Hybrid/FAISS Retrieval, Confidence Scoring, 
Self-Correction Web Search Fallback, and Multi-LLM Synthesis.
"""
from typing import TypedDict, List, Dict, Any
from langgraph.graph import StateGraph, END
import rag_engine.retriever as retriever_module
from rag_engine.confidence import confidence_score
from rag_engine.web_search import web_search, format_links_for_response, get_tec_quick_links
from rag_engine.external_router import ask_external


class AgenticState(TypedDict):
    question: str
    documents: List[str]
    confidence: float
    searched_web: bool
    search_data: Dict[str, Any]
    generation: str
    retry_count: int
    steps: List[Dict[str, str]]


def retrieve_and_grade_node(state: AgenticState) -> Dict[str, Any]:
    """Retrieve top chunks from FAISS and compute dynamic confidence score."""
    question = state["question"]
    steps = list(state.get("steps", []))
    results, best_score = retriever_module.retrieve(question, k=6)
    rag_contexts = [chunk for chunk, _ in results] if results else []

    full_context = "\n---\n".join(rag_contexts)
    conf = confidence_score(full_context, question)

    steps.append({
        "step": "FAISS Dense Retrieval",
        "detail": f"Retrieved {len(rag_contexts)} vector chunks. Best score: {best_score:.2f} | Confidence: {conf:.2f}",
        "status": "ok",
    })

    print(f"[AGENT] FAISS Retrieval: {len(rag_contexts)} chunks | Confidence: {conf:.3f}")
    return {
        "documents": rag_contexts,
        "confidence": conf,
        "searched_web": state.get("searched_web", False),
        "search_data": state.get("search_data", {}),
        "retry_count": state.get("retry_count", 0),
        "steps": steps,
    }


def web_search_fallback_node(state: AgenticState) -> Dict[str, Any]:
    """Autonomous fallback: trigger live web search when internal confidence is low."""
    question = state["question"]
    steps = list(state.get("steps", []))
    prev_conf = state.get("confidence", 0.0)
    print(f"[AGENT: CRAG Fallback] Low confidence ({prev_conf:.2f}). Querying live web...")

    search_data = web_search(question, include_tec_links=True)
    web_context = search_data.get("search_summary", "")
    results_count = len(search_data.get("search_results", []))

    enriched_docs = list(state.get("documents", []))
    if web_context:
        enriched_docs.append(f"[WEB SEARCH RESULTS]\n{web_context}")

    new_conf = confidence_score("\n---\n".join(enriched_docs), question)
    boosted_conf = max(new_conf, 0.65)

    steps.append({
        "step": "Autonomous Web Fallback (CRAG)",
        "detail": f"Low retrieval confidence ({prev_conf:.2f} < 0.25). Agent queried live web tool ({results_count} results). Confidence boosted to {boosted_conf:.2f}.",
        "status": "tool_call",
    })

    return {
        "documents": enriched_docs,
        "confidence": boosted_conf,
        "searched_web": True,
        "search_data": search_data,
        "retry_count": state.get("retry_count", 0) + 1,
        "steps": steps,
    }


def generate_node(state: AgenticState) -> Dict[str, Any]:
    """Synthesize response using the Multi-LLM failover engine (Groq -> Gemini)."""
    question = state["question"]
    steps = list(state.get("steps", []))
    full_context = "\n---\n".join(state.get("documents", []))
    conf = state.get("confidence", 0.5)

    answer = ask_external(
        question=question,
        context=full_context,
        confidence=conf,
    )

    # Append quick links & citations
    tec_links = get_tec_quick_links(question)
    search_results = state.get("search_data", {}).get("search_results", [])
    link_footer = format_links_for_response(
        tec_links=tec_links,
        search_results=search_results if state.get("searched_web") else None,
    )
    if link_footer:
        answer += link_footer

    steps.append({
        "step": "Multi-LLM Synthesis",
        "detail": f"Grounded response generated using {len(state.get('documents', []))} context sources.",
        "status": "ok",
    })

    return {"generation": answer, "steps": steps}


def evaluate_retrieval_condition(state: AgenticState) -> str:
    """Conditional Edge: Self-reflection check. If confidence is insufficient, branch to web fallback."""
    conf = state.get("confidence", 0.0)
    retry_count = state.get("retry_count", 0)

    # If confidence is below threshold and hasn't tried web search yet
    if conf < 0.25 and retry_count < 1:
        return "web_search_fallback"
    return "generate"


def build_agent_graph():
    """Build and compile the LangGraph StateGraph."""
    workflow = StateGraph(AgenticState)

    # Add Nodes
    workflow.add_node("retrieve_and_grade", retrieve_and_grade_node)
    workflow.add_node("web_search_fallback", web_search_fallback_node)
    workflow.add_node("generate", generate_node)

    # Add Edges & Conditional Routing
    workflow.set_entry_point("retrieve_and_grade")
    workflow.add_conditional_edges(
        "retrieve_and_grade",
        evaluate_retrieval_condition,
        {
            "web_search_fallback": "web_search_fallback",
            "generate": "generate",
        },
    )
    workflow.add_edge("web_search_fallback", "generate")
    workflow.add_edge("generate", END)

    return workflow.compile()


# Singleton compiled agent instance
agent_app = build_agent_graph()
