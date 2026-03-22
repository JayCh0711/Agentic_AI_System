"""
Router Agent — Classifies user queries and routes to the correct specialist.
Uses keyword matching (fast) + LLM fallback (for ambiguous queries).
Optimized for TinyLlama on CPU.
"""

import re
from agents.base_agent import BaseAgent
from agents.state import AgentState
from utils.logger import get_agent_logger

logger = get_agent_logger("router")


class RouterAgent(BaseAgent):
    """Routes user queries to specialized banking agents."""

    def __init__(self):
        super().__init__(
            name="router",
            description="Routes customer queries to the appropriate specialist agent"
        )

        # Keyword patterns for fast routing (no LLM needed)
        self._route_patterns = {
            "customer_service": {
                "keywords": [
                    "balance", "account", "statement", "profile", "details",
                    "update", "change", "address", "phone", "email",
                    "complaint", "issue", "problem", "help", "support",
                    "status", "information", "info", "tell me about",
                    "how much", "check", "show me", "my account",
                    "debit card", "credit card", "card", "pin", "password",
                    "branch", "hours", "contact", "close account", "open account",
                ],
                "weight": 1.0,
            },
            "fraud_detection": {
                "keywords": [
                    "fraud", "suspicious", "unauthorized", "stolen", "hacked",
                    "scam", "phishing", "security", "breach", "unknown transaction",
                    "didn't make", "not mine", "block", "freeze", "lock",
                    "suspicious activity", "identity theft", "compromised",
                    "alert", "flagged", "weird transaction", "strange",
                ],
                "weight": 1.5,  # Higher weight — fraud is urgent
            },
            "loan_officer": {
                "keywords": [
                    "loan", "emi", "borrow", "mortgage", "interest rate",
                    "eligibility", "apply", "application", "installment",
                    "repayment", "tenure", "principal", "collateral",
                    "home loan", "car loan", "personal loan", "education loan",
                    "business loan", "refinance", "prepay", "foreclose",
                    "loan status", "loan balance", "how much can i borrow",
                ],
                "weight": 1.2,
            },
            "financial_advisor": {
                "keywords": [
                    "spending", "budget", "save", "savings", "invest",
                    "advice", "tip", "suggest", "recommend", "plan",
                    "expense", "income", "cash flow", "financial",
                    "money management", "reduce spending", "category",
                    "where is my money", "spending pattern", "analysis",
                    "how to save", "retirement", "goal",
                ],
                "weight": 1.0,
            },
            "kyc": {
                "keywords": [
                    "kyc", "document", "verification", "verify", "identity",
                    "passport", "license", "driving license", "ssn",
                    "social security", "id proof", "address proof",
                    "upload", "submit document", "pending verification",
                    "kyc status", "document status",
                ],
                "weight": 1.1,
            },
        }

    def route(self, state: AgentState) -> AgentState:
        """
        Determine which agent should handle the query.
        Uses fast keyword matching.

        This is a LangGraph NODE function.
        """
        query = state.get("sanitized_query", "") or state.get("user_query", "")
        query_lower = query.lower().strip()

        self.logger.info(f"Routing query: '{query_lower[:80]}...'")

        # Step 1: Keyword-based scoring
        scores = {}
        for route_name, config in self._route_patterns.items():
            score = 0
            matched_keywords = []

            for keyword in config["keywords"]:
                if keyword in query_lower:
                    score += config["weight"]
                    matched_keywords.append(keyword)

            scores[route_name] = {
                "score": score,
                "matched": matched_keywords,
            }

        # Step 2: Check sentiment for fraud urgency boost
        sentiment = state.get("sentiment", {})
        if sentiment.get("has_urgency_keywords", False):
            scores["fraud_detection"]["score"] += 2.0

        # Step 3: Check extracted entities for routing hints
        entities = state.get("entities", {})

        if entities.get("loan_ids"):
            scores["loan_officer"]["score"] += 2.0

        if entities.get("complaint_ids"):
            scores["customer_service"]["score"] += 1.5

        if entities.get("transaction_ids") and sentiment.get("sentiment") == "negative":
            scores["fraud_detection"]["score"] += 1.5

        # Step 4: Find best route
        best_route = max(scores, key=lambda k: scores[k]["score"])
        best_score = scores[best_route]["score"]

        # If no keywords matched at all, default to customer service
        if best_score == 0:
            best_route = "customer_service"
            confidence = 0.5
            self.logger.info("No keywords matched, defaulting to customer_service")
        else:
            # Calculate confidence
            total_score = sum(s["score"] for s in scores.values())
            confidence = best_score / total_score if total_score > 0 else 0.5

        self.logger.info(
            f"Route: {best_route} (confidence: {confidence:.2f}) | "
            f"Matched: {scores[best_route]['matched'][:5]}"
        )

        # Update state
        state["route"] = best_route
        state["confidence"] = round(confidence, 2)

        return state

    def get_route_explanation(self, state: AgentState) -> str:
        """Get human-readable explanation of routing decision."""
        route = state.get("route", "unknown")
        confidence = state.get("confidence", 0.0)

        route_names = {
            "customer_service": "Customer Service Agent",
            "fraud_detection": "Fraud Detection Agent",
            "loan_officer": "Loan Officer Agent",
            "financial_advisor": "Financial Advisor Agent",
            "kyc": "KYC Verification Agent",
        }

        agent_name = route_names.get(route, route)
        return f"Routed to: {agent_name} (confidence: {confidence:.0%})"


# Singleton
router_agent = RouterAgent()