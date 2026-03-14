"""
Orchestrator: LangGraph StateGraph managing the agent pipeline.

Flow: classify → retrieve → analyze/assess_risk → respond → (summarize every 5 turns)
Conditional routing based on query classification (FACTUAL, CROSS_DOCUMENT, RISK_ANALYSIS, OUT_OF_SCOPE).
MemorySaver provides conversation checkpointing. Conversation history is summarized
every 5 turns to manage context window size. All LLM calls go through our LLMClient.
"""

import json
from typing import Optional, TypedDict
from uuid import uuid4

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from config import settings
from prompts.templates import (
    ORCHESTRATOR_SYSTEM_PROMPT,
    ORCHESTRATOR_USER_PROMPT,
    OUT_OF_SCOPE_RESPONSE,
)


class GraphState(TypedDict):
    query: str
    category: str
    doc_filter: Optional[str]
    reformulated_query: str
    reasoning: str
    context: str
    sources: list[dict]
    answer: str
    risk_flags: Optional[str]
    conversation_history: str
    summary: str
    turn_count: int


def route_by_category(state: GraphState) -> str:
    """Route to retrieve or directly to respond for out-of-scope queries."""
    if state["category"] == "OUT_OF_SCOPE":
        return "respond"
    return "retrieve"


def route_after_retrieve(state: GraphState) -> str:
    """Route to risk or analysis agent based on category."""
    if state["category"] == "RISK_ANALYSIS":
        return "assess_risk"
    return "analyze"


def route_after_respond(state: GraphState) -> str:
    """Trigger summarization every 5 turns to keep context manageable."""
    if state["turn_count"] > 0 and state["turn_count"] % 5 == 0:
        return "summarize"
    return END


class Orchestrator:
    """Wraps the LangGraph pipeline for a clean API used by main.py."""

    def __init__(self):
        from agents.analysis_agent import AnalysisAgent
        from agents.llm import LLMClient
        from agents.retrieval_agent import RetrievalAgent
        from agents.risk_agent import RiskAgent

        self.llm = LLMClient()
        self.retrieval_agent = RetrievalAgent()
        self.analysis_agent = AnalysisAgent()
        self.risk_agent = RiskAgent()

        self.graph = self._build_graph()
        self.thread_id = str(uuid4())
        self._current_history = ""
        self._current_summary = ""
        self._turn_count = 0

    def _build_graph(self):
        """Construct and compile the StateGraph with conditional routing."""
        workflow = StateGraph(GraphState)

        workflow.add_node("classify", self._classify_node)
        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("analyze", self._analyze_node)
        workflow.add_node("assess_risk", self._assess_risk_node)
        workflow.add_node("respond", self._respond_node)
        workflow.add_node("summarize", self._summarize_node)

        workflow.set_entry_point("classify")

        workflow.add_conditional_edges(
            "classify",
            route_by_category,
            {"retrieve": "retrieve", "respond": "respond"},
        )
        workflow.add_conditional_edges(
            "retrieve",
            route_after_retrieve,
            {"analyze": "analyze", "assess_risk": "assess_risk"},
        )
        workflow.add_edge("analyze", "respond")
        workflow.add_edge("assess_risk", "respond")
        workflow.add_conditional_edges(
            "respond",
            route_after_respond,
            {"summarize": "summarize", END: END},
        )
        workflow.add_edge("summarize", END)

        memory = MemorySaver()
        return workflow.compile(checkpointer=memory)

    def _classify_node(self, state: GraphState) -> dict:
        """Classify the query into a category and extract doc_filter."""
        history = state.get("conversation_history") or "No prior conversation."
        user_prompt = ORCHESTRATOR_USER_PROMPT.format(
            conversation_history=history,
            query=state["query"],
        )
        response = self.llm.call(
            system_prompt=ORCHESTRATOR_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=settings.TEMPERATURE["orchestrator"],
        )

        try:
            cleaned = response.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0]
            parsed = json.loads(cleaned)
        except (json.JSONDecodeError, IndexError):
            parsed = {
                "category": "FACTUAL",
                "doc_filter": None,
                "reformulated_query": state["query"],
                "reasoning": "Failed to parse LLM response, defaulting to factual",
            }

        return {
            "category": parsed.get("category", "FACTUAL"),
            "doc_filter": parsed.get("doc_filter"),
            "reformulated_query": parsed.get("reformulated_query", state["query"]),
            "reasoning": parsed.get("reasoning", ""),
        }

    def _retrieve_node(self, state: GraphState) -> dict:
        """Retrieve relevant contract chunks from the vector store."""
        result = self.retrieval_agent.retrieve(
            query=state["reformulated_query"],
            doc_filter=state["doc_filter"],
        )
        return {"context": result["context"], "sources": result["results"]}

    def _analyze_node(self, state: GraphState) -> dict:
        """Generate a grounded answer with citations."""
        answer = self.analysis_agent.analyze(
            query=state["reformulated_query"],
            context=state["context"],
        )
        return {"answer": answer, "risk_flags": None}

    def _assess_risk_node(self, state: GraphState) -> dict:
        """Identify legal/financial risks in the retrieved chunks."""
        risk_response = self.risk_agent.assess_risks(
            query=state["reformulated_query"],
            context=state["context"],
        )
        return {"answer": risk_response, "risk_flags": risk_response}

    def _respond_node(self, state: GraphState) -> dict:
        """Handle out-of-scope queries and update conversation history."""
        answer = state.get("answer", "")
        sources = state.get("sources", [])
        risk_flags = state.get("risk_flags")

        if state["category"] == "OUT_OF_SCOPE":
            answer = OUT_OF_SCOPE_RESPONSE
            sources = []
            risk_flags = None

        history = state.get("conversation_history", "")
        new_turn = f"User: {state['query']}\nAssistant: {answer}"
        updated_history = f"{history}\n\n{new_turn}".strip() if history else new_turn

        return {
            "answer": answer,
            "sources": sources,
            "risk_flags": risk_flags,
            "conversation_history": updated_history,
            "turn_count": state.get("turn_count", 0) + 1,
        }

    def _summarize_node(self, state: GraphState) -> dict:
        """Condense conversation history to keep context window manageable."""
        system = (
            "You are a conversation summarizer. Condense the following conversation "
            "history into a brief summary (3-5 sentences) capturing the key topics "
            "discussed, documents referenced, and any important findings. Preserve "
            "specific details like clause numbers and risk flags."
        )
        summary = self.llm.call(
            system_prompt=system,
            user_prompt=state["conversation_history"],
            temperature=0.1,
        )

        # Keep last 2 turns alongside the summary
        turns = state["conversation_history"].split("\n\nUser: ")
        recent = "\n\nUser: ".join(turns[-2:]) if len(turns) >= 2 else state["conversation_history"]

        return {
            "summary": summary,
            "conversation_history": f"Previous conversation summary:\n{summary}\n\nRecent:\n{recent}",
        }

    def process(self, query: str) -> dict:
        """
        Process a user query through the full agent pipeline.

        Returns a dict with: answer, sources, risk_flags, category, reasoning.
        """
        initial_state = {
            "query": query,
            "category": "",
            "doc_filter": None,
            "reformulated_query": "",
            "reasoning": "",
            "context": "",
            "sources": [],
            "answer": "",
            "risk_flags": None,
            "conversation_history": self._current_history,
            "summary": self._current_summary,
            "turn_count": self._turn_count,
        }

        try:
            config = {"configurable": {"thread_id": self.thread_id}}
            result = self.graph.invoke(initial_state, config=config)
        except Exception as e:
            return {
                "answer": "I encountered an error processing your query. Please try again.",
                "sources": [],
                "risk_flags": None,
                "category": "ERROR",
                "reasoning": str(e),
            }

        self._current_history = result["conversation_history"]
        self._current_summary = result.get("summary", self._current_summary)
        self._turn_count = result["turn_count"]

        return {
            "answer": result["answer"],
            "sources": result["sources"],
            "risk_flags": result["risk_flags"],
            "category": result["category"],
            "reasoning": result["reasoning"],
            "context": result.get("context", ""),
        }
