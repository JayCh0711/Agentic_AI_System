"""
LangGraph Workflow — Assembles all agents into a state graph.
This is the CORE orchestration engine of AgentBanker.
Now with RAG-powered context retrieval.
"""

from langgraph.graph import StateGraph, END

from agents.state import AgentState, create_initial_state
from agents.router_agent import router_agent
from agents.customer_service_agent import customer_service_agent
from agents.fraud_detection_agent import fraud_detection_agent
from agents.loan_officer_agent import loan_officer_agent
from agents.financial_advisor_agent import financial_advisor_agent
from agents.kyc_agent import kyc_agent
from models.hf_models import hf_models
from rag.vector_store import vector_store
from utils.helper import sanitize_input
from utils.logger import get_logger

logger = get_logger("graph")


# ─── NODE FUNCTIONS ──────────────────────────────────────

def preprocess_node(state: AgentState) -> AgentState:
    """
    PREPROCESS NODE — First node in the graph.
    Cleans input, runs sentiment analysis, extracts entities.
    """
    logger.info("📥 Preprocessing user query...")

    query = state.get("user_query", "")

    # Step 1: Sanitize input
    sanitized = sanitize_input(query)
    state["sanitized_query"] = sanitized

    # Step 2: Sentiment analysis
    try:
        sentiment = hf_models.sentiment.analyze_banking_context(sanitized)
        state["sentiment"] = sentiment
        logger.info(
            f"Sentiment: {sentiment.get('sentiment')} | "
            f"Priority: {sentiment.get('priority')} | "
            f"Escalation: {sentiment.get('needs_escalation')}"
        )
        if sentiment.get("needs_escalation"):
            state["needs_escalation"] = True
    except Exception as e:
        logger.warning(f"Sentiment analysis failed: {e}")
        state["sentiment"] = {"sentiment": "neutral", "priority": "low"}

    # Step 3: Extract entities
    try:
        entities = hf_models.ner.extract_banking_entities(sanitized)
        state["entities"] = entities
        logger.info(f"Entities found: {[k for k, v in entities.items() if v and k != 'raw_entities']}")
    except Exception as e:
        logger.warning(f"NER extraction failed: {e}")
        state["entities"] = {}

    # Step 4: Free HF model memory after preprocessing
    hf_models.sentiment.unload()
    hf_models.ner.unload()

    return state


def router_node(state: AgentState) -> AgentState:
    """
    ROUTER NODE — Classifies query and decides which agent handles it.
    """
    logger.info("🔀 Routing query...")
    state = router_agent.route(state)
    logger.info(f"Route decision: {state['route']} (confidence: {state['confidence']})")
    return state


def rag_retrieval_node(state: AgentState) -> AgentState:
    """
    RAG RETRIEVAL NODE — Fetches relevant policy context from knowledge base.
    Runs after routing, before the agent processes the query.
    """
    logger.info("📚 Retrieving relevant knowledge base context...")

    query = state.get("sanitized_query", "") or state.get("user_query", "")
    route = state.get("route", "customer_service")

    try:
        # Search knowledge base for relevant policies
        rag_context = vector_store.search_for_agent(
            query=query,
            agent_type=route,
            top_k=3,
        )

        # Store in tool_results so agents can use it
        existing_results = state.get("tool_results", {})
        existing_results["rag_context"] = rag_context
        state["tool_results"] = existing_results

        logger.info(f"RAG context retrieved: {len(rag_context)} chars")

    except Exception as e:
        logger.warning(f"RAG retrieval failed: {e}")
        existing_results = state.get("tool_results", {})
        existing_results["rag_context"] = "No policy information available."
        state["tool_results"] = existing_results

    return state


def customer_service_node(state: AgentState) -> AgentState:
    """CUSTOMER SERVICE NODE"""
    logger.info("👤 Customer Service Agent processing...")
    return customer_service_agent.process(state)


def fraud_detection_node(state: AgentState) -> AgentState:
    """FRAUD DETECTION NODE"""
    logger.info("🔍 Fraud Detection Agent processing...")
    return fraud_detection_agent.process(state)


def loan_officer_node(state: AgentState) -> AgentState:
    """LOAN OFFICER NODE"""
    logger.info("🏦 Loan Officer Agent processing...")
    return loan_officer_agent.process(state)


def financial_advisor_node(state: AgentState) -> AgentState:
    """FINANCIAL ADVISOR NODE"""
    logger.info("💰 Financial Advisor Agent processing...")
    return financial_advisor_agent.process(state)


def kyc_node(state: AgentState) -> AgentState:
    """KYC NODE"""
    logger.info("📄 KYC Agent processing...")
    return kyc_agent.process(state)


def response_node(state: AgentState) -> AgentState:
    """
    RESPONSE NODE — Final node. Formats and enriches the response.
    """
    logger.info("📤 Formatting final response...")

    response = state.get("response", "")
    agent_name = state.get("agent_name", "Assistant")
    metadata = state.get("response_metadata", {})

    # Add escalation notice if needed
    if state.get("needs_escalation"):
        escalation_note = (
            "\n\n⚠️ **This issue has been flagged for priority handling.** "
            "A senior representative will review your case shortly."
        )
        response += escalation_note

    # Add error fallback
    if not response or len(response.strip()) < 10:
        response = (
            "I apologize, but I wasn't able to fully process your request. "
            "Could you please rephrase your question? Or you can contact our "
            "support at 1-800-BANK for immediate assistance."
        )

    state["response"] = response

    # Update conversation history
    history = state.get("conversation_history", [])
    history.append({"role": "user", "content": state.get("user_query", "")})
    history.append({"role": "assistant", "content": response, "agent": agent_name})
    state["conversation_history"] = history

    logger.info(f"✅ Response generated by {agent_name} ({len(response)} chars)")

    return state


# ─── ROUTING FUNCTION ────────────────────────────────────

def route_to_agent(state: AgentState) -> str:
    """
    Conditional edge function — returns the next node name based on route.
    """
    route = state.get("route", "customer_service")

    route_map = {
        "customer_service": "customer_service",
        "fraud_detection": "fraud_detection",
        "loan_officer": "loan_officer",
        "financial_advisor": "financial_advisor",
        "kyc": "kyc",
    }

    next_node = route_map.get(route, "customer_service")
    logger.info(f"Routing to node: {next_node}")
    return next_node


# ─── BUILD THE GRAPH ─────────────────────────────────────

def build_graph() -> StateGraph:
    """
    Build and compile the LangGraph workflow.

    Graph Flow:
    Entry → preprocess → router → rag_retrieval → [agent] → response → END

    Returns:
        Compiled LangGraph StateGraph
    """
    logger.info("🔨 Building AgentBanker LangGraph (with RAG)...")

    # Create graph with state schema
    workflow = StateGraph(AgentState)

    # ─── ADD NODES ────────────────────────
    workflow.add_node("preprocess", preprocess_node)
    workflow.add_node("router", router_node)
    workflow.add_node("rag_retrieval", rag_retrieval_node)
    workflow.add_node("customer_service", customer_service_node)
    workflow.add_node("fraud_detection", fraud_detection_node)
    workflow.add_node("loan_officer", loan_officer_node)
    workflow.add_node("financial_advisor", financial_advisor_node)
    workflow.add_node("kyc", kyc_node)
    workflow.add_node("response", response_node)

    # ─── ADD EDGES ────────────────────────

    # Entry → Preprocess
    workflow.set_entry_point("preprocess")

    # Preprocess → Router
    workflow.add_edge("preprocess", "router")

    # Router → RAG Retrieval
    workflow.add_edge("router", "rag_retrieval")

    # RAG Retrieval → Agent (conditional edge)
    workflow.add_conditional_edges(
        "rag_retrieval",
        route_to_agent,
        {
            "customer_service": "customer_service",
            "fraud_detection": "fraud_detection",
            "loan_officer": "loan_officer",
            "financial_advisor": "financial_advisor",
            "kyc": "kyc",
        }
    )

    # All agents → Response
    workflow.add_edge("customer_service", "response")
    workflow.add_edge("fraud_detection", "response")
    workflow.add_edge("loan_officer", "response")
    workflow.add_edge("financial_advisor", "response")
    workflow.add_edge("kyc", "response")

    # Response → END
    workflow.add_edge("response", END)

    # Compile
    app = workflow.compile()
    logger.info("✅ LangGraph compiled successfully (with RAG)!")

    return app


# ─── CONVENIENCE CLASS ───────────────────────────────────

class BankingAgentSystem:
    """
    High-level interface for the multi-agent banking system.
    Wraps LangGraph for easy usage.
    """

    def __init__(self):
        self._graph = None
        self._conversation_history = []
        self._current_customer = None
        self._rag_initialized = False
        logger.info("BankingAgentSystem initialized")

    @property
    def graph(self):
        """Lazy-load the graph."""
        if self._graph is None:
            self._graph = build_graph()
        return self._graph

    def initialize_rag(self, force_rebuild: bool = False):
        """
        Initialize RAG knowledge base.
        Call once before first use or when documents change.
        """
        logger.info("📚 Initializing RAG knowledge base...")
        result = vector_store.build_index(force_rebuild=force_rebuild)
        self._rag_initialized = True
        logger.info(f"RAG initialization result: {result}")
        return result

    def set_customer(self, customer_id: str):
        """Set the active customer for the session."""
        self._current_customer = customer_id
        self._conversation_history = []
        logger.info(f"Active customer set to: {customer_id}")

    def chat(self, user_query: str, customer_id: str = None) -> dict:
        """
        Send a message to the banking agent system.

        Args:
            user_query: User's question/message
            customer_id: Customer ID (uses session customer if not provided)

        Returns:
            Dict with response, agent name, metadata
        """
        cid = customer_id or self._current_customer
        if not cid:
            return {
                "response": "Please provide your customer ID first.",
                "agent": "system",
                "error": "No customer ID",
            }

        # Auto-initialize RAG if not done
        if not self._rag_initialized:
            stats = vector_store.get_stats()
            if stats.get("total_documents", 0) == 0:
                self.initialize_rag()
            else:
                self._rag_initialized = True

        logger.info(f"\n{'='*60}")
        logger.info(f"📨 New query from {cid}: {user_query}")
        logger.info(f"{'='*60}")

        # Create initial state
        state = create_initial_state(
            user_query=user_query,
            customer_id=cid,
            conversation_history=self._conversation_history,
        )

        # Run the graph
        try:
            result = self.graph.invoke(state)

            # Update conversation history
            self._conversation_history = result.get("conversation_history", [])

            return {
                "response": result.get("response", "No response generated."),
                "agent": result.get("agent_name", "Unknown"),
                "route": result.get("route", "unknown"),
                "confidence": result.get("confidence", 0.0),
                "sentiment": result.get("sentiment", {}),
                "needs_escalation": result.get("needs_escalation", False),
                "metadata": result.get("response_metadata", {}),
                "error": result.get("error", ""),
            }

        except Exception as e:
            logger.error(f"Graph execution error: {e}")
            return {
                "response": "I'm sorry, something went wrong. Please try again.",
                "agent": "system",
                "error": str(e),
            }

    def get_history(self) -> list:
        """Get conversation history."""
        return self._conversation_history

    def clear_history(self):
        """Clear conversation history."""
        self._conversation_history = []
        logger.info("Conversation history cleared")


# Singleton
banking_system = BankingAgentSystem()