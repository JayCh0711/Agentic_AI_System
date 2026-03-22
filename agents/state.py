"""
LangGraph State Definition — Shared state across all agent nodes.
"""

from typing import TypedDict, Optional, Annotated
from operator import add


class AgentState(TypedDict):
    """
    Shared state that flows through the LangGraph.
    Every node reads from and writes to this state.
    """

    # ─── INPUT ────────────────────────────
    user_query: str                          # Original user question
    customer_id: str                         # Authenticated customer ID

    # ─── PREPROCESSING ────────────────────
    sanitized_query: str                     # Cleaned user input
    sentiment: dict                          # Sentiment analysis result
    entities: dict                           # NER extracted entities
    detected_intent: str                     # Keyword-based intent

    # ─── ROUTING ──────────────────────────
    route: str                               # Which agent to use
    confidence: float                        # Router confidence (0-1)

    # ─── AGENT CONTEXT ────────────────────
    tool_results: dict                       # Data fetched by tools
    agent_name: str                          # Name of active agent

    # ─── OUTPUT ───────────────────────────
    response: str                            # Final response to user
    response_metadata: dict                  # Extra info (risk, priority, etc.)

    # ─── CONVERSATION ─────────────────────
    conversation_history: list               # Previous messages
    turn_count: int                          # Current conversation turn

    # ─── FLAGS ────────────────────────────
    needs_escalation: bool                   # Should escalate to human?
    error: str                               # Error message if any


def create_initial_state(
    user_query: str,
    customer_id: str,
    conversation_history: list = None
) -> AgentState:
    """
    Create a fresh state for a new user query.

    Args:
        user_query: The user's question
        customer_id: Customer ID (e.g., 'CUST00001')
        conversation_history: Previous conversation turns

    Returns:
        Initialized AgentState
    """
    return AgentState(
        user_query=user_query,
        customer_id=customer_id,
        sanitized_query="",
        sentiment={},
        entities={},
        detected_intent="",
        route="",
        confidence=0.0,
        tool_results={},
        agent_name="",
        response="",
        response_metadata={},
        conversation_history=conversation_history or [],
        turn_count=len(conversation_history) + 1 if conversation_history else 1,
        needs_escalation=False,
        error="",
    )