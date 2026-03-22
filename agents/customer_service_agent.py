"""
Customer Service Agent — Handles account queries, complaints, general help.
Uses tools for data retrieval and RAG for policy-aware responses.
"""

from agents.base_agent import BaseAgent
from agents.state import AgentState
from tools.account_tools import (
    get_customer_profile, get_account_balance,
    get_all_accounts, get_account_summary,
    check_account_status
)
from tools.transaction_tools import get_transaction_history
from models.llm_provider import llm_provider, banking_prompts
from utils.logger import get_agent_logger

logger = get_agent_logger("customer_service")


class CustomerServiceAgent(BaseAgent):
    """Handles customer account queries, complaints, and general banking help."""

    def __init__(self):
        super().__init__(
            name="customer_service",
            description="Handles account inquiries, balance checks, complaints, and general support"
        )

    def process(self, state: AgentState) -> AgentState:
        """
        Process customer service query.
        LangGraph NODE function.
        """
        query = state.get("sanitized_query", "") or state.get("user_query", "")
        customer_id = state.get("customer_id", "")
        query_lower = query.lower()

        self.logger.info(f"Processing query for {customer_id}: {query[:80]}")
        state["agent_name"] = "Customer Service Agent"

        try:
            # Step 1: Gather context using tools
            tool_results = state.get("tool_results", {})

            # Always get customer profile
            profile = get_customer_profile(customer_id)
            if "error" in profile:
                state["response"] = f"I couldn't find customer {customer_id}. Please check the ID."
                state["error"] = profile["error"]
                return state

            tool_results["customer_profile"] = profile

            # Step 2: Determine sub-intent and fetch relevant data
            if any(kw in query_lower for kw in ["balance", "how much", "money", "funds"]):
                tool_results.update(self._handle_balance_query(customer_id))

            elif any(kw in query_lower for kw in ["transaction", "history", "recent", "last", "payment"]):
                tool_results.update(self._handle_transaction_query(customer_id))

            elif any(kw in query_lower for kw in ["summary", "overview", "all account", "total"]):
                tool_results.update(self._handle_summary_query(customer_id))

            elif any(kw in query_lower for kw in ["complaint", "issue", "problem", "resolve", "dispute"]):
                tool_results.update(self._handle_complaint_query(customer_id))

            elif any(kw in query_lower for kw in ["status", "active", "frozen", "blocked", "closed"]):
                tool_results.update(self._handle_status_query(customer_id))

            elif any(kw in query_lower for kw in ["card", "debit", "credit card", "pin", "block card"]):
                tool_results.update(self._handle_card_query(customer_id))

            elif any(kw in query_lower for kw in ["transfer", "send money", "wire", "limit"]):
                tool_results.update(self._handle_transfer_query(customer_id))

            else:
                # General query — get accounts overview
                tool_results.update(self._handle_account_query(customer_id))

            state["tool_results"] = tool_results

            # Step 3: Build context strings
            data_context = self._build_context_string(tool_results)
            rag_context = self._get_rag_context(tool_results)
            history_context = self._build_history_string(
                state.get("conversation_history", [])
            )

            # Step 4: Build combined context for LLM
            combined_context = ""
            if rag_context and rag_context != "No policy information available.":
                combined_context = f"Previous Conversation:\n{history_context}\n\nBank Policies:\n{self._truncate(rag_context, 300)}"
            else:
                combined_context = f"Previous Conversation:\n{history_context}"

            # Step 5: Generate response using LLM with RAG context
            response = llm_provider.invoke_with_prompt_template(
                template=banking_prompts.CUSTOMER_SERVICE.template,
                variables={
                    "customer_name": profile.get("name", "Customer"),
                    "query": query,
                    "account_info": self._truncate(data_context, 400),
                    "context": self._truncate(combined_context, 400),
                },
                system_message=(
                    "You are a helpful bank customer service agent. "
                    "Use the account information AND bank policies provided to answer accurately. "
                    "Always reference specific numbers (balances, rates, fees) from the data. "
                    "Be polite, concise, and professional. Keep response under 150 words."
                )
            )

            state["response"] = response
            state["response_metadata"] = {
                "agent": self.name,
                "sub_intent": self._detect_sub_intent(query_lower),
                "data_sources": list(tool_results.keys()),
                "has_rag_context": rag_context != "No policy information available.",
            }

        except Exception as e:
            self.logger.error(f"Customer service processing error: {e}")
            state["response"] = (
                "I apologize, but I'm having trouble accessing your account information. "
                "Please try again or contact our support line at 1-800-BANK-HELP."
            )
            state["error"] = str(e)

        return state

    # ─── SUB-INTENT HANDLERS ─────────────────────────────

    def _handle_balance_query(self, customer_id: str) -> dict:
        """Fetch balance information for all accounts."""
        self.logger.info("Sub-intent: balance_query")
        accounts = get_all_accounts(customer_id)
        return {"accounts": accounts}

    def _handle_account_query(self, customer_id: str) -> dict:
        """Fetch account overview with summary."""
        self.logger.info("Sub-intent: account_query")
        accounts = get_all_accounts(customer_id)
        summary = get_account_summary(customer_id)
        return {"accounts": accounts, "summary": summary}

    def _handle_transaction_query(self, customer_id: str) -> dict:
        """Fetch recent transactions across accounts."""
        self.logger.info("Sub-intent: transaction_query")
        from database.db_manager import db_manager

        accounts = db_manager.get_customer_accounts(customer_id)
        results = {"transactions": {}}

        for acc in accounts[:2]:  # Limit to 2 accounts to save processing time
            txns = get_transaction_history(acc.account_number, limit=5)
            results["transactions"][acc.account_number] = txns

        return results

    def _handle_summary_query(self, customer_id: str) -> dict:
        """Fetch full financial summary."""
        self.logger.info("Sub-intent: summary_query")
        summary = get_account_summary(customer_id)
        accounts = get_all_accounts(customer_id)
        return {"summary": summary, "accounts": accounts}

    def _handle_complaint_query(self, customer_id: str) -> dict:
        """Fetch customer complaints and their status."""
        self.logger.info("Sub-intent: complaint_query")
        from database.db_manager import db_manager

        complaints = db_manager.get_customer_complaints(customer_id)

        complaint_list = []
        for c in complaints[:5]:  # Last 5 complaints
            complaint_list.append({
                "complaint_id": c.complaint_id,
                "subject": c.subject,
                "status": c.status.value,
                "category": c.category.value,
                "priority": c.priority,
                "filed_date": str(c.filed_date) if c.filed_date else "N/A",
                "resolution": c.resolution or "Pending",
                "assigned_to": c.assigned_to or "Unassigned",
            })

        summary = {
            "total_complaints": len(complaints),
            "open": sum(1 for c in complaints if c.status.value in ("open", "in_progress")),
            "resolved": sum(1 for c in complaints if c.status.value in ("resolved", "closed")),
        }

        return {
            "complaints": complaint_list,
            "complaint_summary": summary,
        }

    def _handle_status_query(self, customer_id: str) -> dict:
        """Fetch account status for all accounts."""
        self.logger.info("Sub-intent: status_query")
        from database.db_manager import db_manager

        accounts = db_manager.get_customer_accounts(customer_id)
        statuses = {}

        for acc in accounts:
            status_info = check_account_status(acc.account_number)
            statuses[acc.account_number] = status_info

        return {"account_statuses": statuses}

    def _handle_card_query(self, customer_id: str) -> dict:
        """Handle card-related queries."""
        self.logger.info("Sub-intent: card_query")

        # Get accounts (cards are linked to accounts)
        accounts = get_all_accounts(customer_id)

        card_info = {
            "accounts": accounts,
            "card_help": {
                "block_card": "You can block your card instantly through the mobile app or by calling 1-800-BANK-SAFE.",
                "replace_card": "Card replacement costs $10 ($0 for fraud). New card arrives in 5-7 business days.",
                "pin_reset": "Reset your PIN at any AgentBanker ATM or through the mobile app.",
                "card_limit": "Daily debit card purchase limit is $5,000. Call to request a temporary increase.",
            }
        }

        return {"card_information": card_info}

    def _handle_transfer_query(self, customer_id: str) -> dict:
        """Handle transfer-related queries."""
        self.logger.info("Sub-intent: transfer_query")

        accounts = get_all_accounts(customer_id)

        transfer_info = {
            "accounts": accounts,
            "transfer_limits": {
                "internal_transfer": "Free, instant between AgentBanker accounts",
                "ach_transfer": "Free, 1-3 business days",
                "domestic_wire": "$25 fee, same day (before 4 PM ET)",
                "international_wire": "$45 fee, 3-5 business days",
                "daily_online_limit": "$10,000",
                "daily_wire_limit": "$25,000 domestic, $10,000 international",
            }
        }

        return {"transfer_information": transfer_info}

    # ─── HELPERS ─────────────────────────────────────────

    def _detect_sub_intent(self, query_lower: str) -> str:
        """Detect the sub-intent for metadata tracking."""
        intent_keywords = {
            "balance": ["balance", "how much", "money", "funds"],
            "transaction": ["transaction", "history", "recent", "payment"],
            "summary": ["summary", "overview", "all account", "total"],
            "complaint": ["complaint", "issue", "problem", "dispute"],
            "status": ["status", "active", "frozen", "blocked"],
            "card": ["card", "debit", "credit card", "pin"],
            "transfer": ["transfer", "send money", "wire", "limit"],
        }

        for intent, keywords in intent_keywords.items():
            if any(kw in query_lower for kw in keywords):
                return intent

        return "general"


# Singleton
customer_service_agent = CustomerServiceAgent()