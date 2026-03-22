"""
Loan Officer Agent — Handles loan queries, EMI calculations, eligibility.
Uses tools for loan data and RAG for loan policy context.
"""

from agents.base_agent import BaseAgent
from agents.state import AgentState
from tools.loan_tools import (
    calculate_loan_emi, check_loan_eligibility,
    get_loan_status, compare_loan_options
)
from tools.account_tools import get_customer_profile
from models.llm_provider import llm_provider, banking_prompts
from utils.helper import extract_amount_from_text
from utils.logger import get_agent_logger

logger = get_agent_logger("loan_officer")


class LoanOfficerAgent(BaseAgent):
    """Handles loan applications, EMI queries, loan status, eligibility checks."""

    def __init__(self):
        super().__init__(
            name="loan_officer",
            description="Handles loan applications, EMI calculations, eligibility, and loan status"
        )

    def process(self, state: AgentState) -> AgentState:
        """
        Process loan-related query.
        LangGraph NODE function.
        """
        query = state.get("sanitized_query", "") or state.get("user_query", "")
        customer_id = state.get("customer_id", "")
        query_lower = query.lower()

        self.logger.info(f"Loan query for {customer_id}: {query[:80]}")
        state["agent_name"] = "Loan Officer Agent"

        try:
            # Step 1: Get customer profile
            profile = get_customer_profile(customer_id)
            if "error" in profile:
                state["response"] = f"Customer {customer_id} not found."
                state["error"] = profile["error"]
                return state

            # Step 2: Get existing tool results (includes RAG context)
            tool_results = state.get("tool_results", {})
            tool_results["customer_profile"] = profile

            # Step 3: Determine sub-intent and fetch data
            sub_intent = self._detect_sub_intent(query_lower)

            if sub_intent == "emi":
                tool_results.update(self._handle_emi_query(query, query_lower))

            elif sub_intent == "eligibility":
                tool_results.update(self._handle_eligibility_query(customer_id, query_lower))

            elif sub_intent == "status":
                tool_results.update(self._handle_status_query(customer_id))

            elif sub_intent == "compare":
                tool_results.update(self._handle_compare_query(query, query_lower))

            elif sub_intent == "prepay":
                tool_results.update(self._handle_prepay_query(customer_id))

            else:
                # General loan query — show status + eligibility overview
                tool_results.update(self._handle_status_query(customer_id))
                loan_type = self._detect_loan_type(query_lower)
                amount = extract_amount_from_text(query) or 25000
                tool_results.update(
                    self._handle_eligibility_query(customer_id, query_lower)
                )

            state["tool_results"] = tool_results

            # Step 4: Build context with RAG policies
            data_context = self._build_context_string(tool_results)
            rag_context = self._get_rag_context(tool_results)

            # Step 5: Get existing loans info
            loan_status = get_loan_status(customer_id)
            existing_loans_str = "None"
            if loan_status.get("loans"):
                existing_loans_str = str([
                    {
                        "type": l["type"],
                        "remaining": l["remaining"],
                        "status": l["status"],
                        "emi": l["emi"],
                    }
                    for l in loan_status["loans"][:3]
                ])

            # Step 6: Combine loan policies from RAG
            combined_info = self._truncate(data_context, 300)
            if rag_context and rag_context != "No policy information available.":
                combined_info += f"\n\nLoan Policies:\n{self._truncate(rag_context, 300)}"

            # Step 7: Generate response using LLM
            response = llm_provider.invoke_with_prompt_template(
                template=banking_prompts.LOAN_ASSESSMENT.template,
                variables={
                    "customer_name": profile.get("name", "Customer"),
                    "credit_score": str(profile.get("credit_score", "N/A")),
                    "income_info": combined_info,
                    "loan_request": query,
                    "existing_loans": self._truncate(existing_loans_str, 200),
                },
                system_message=(
                    "You are a bank loan officer. Help the customer with their loan query. "
                    "Use the data AND loan policies provided to give accurate information. "
                    "Always mention specific rates, amounts, and requirements from the policies. "
                    "Be professional and concise. Keep under 150 words."
                )
            )

            state["response"] = response
            state["response_metadata"] = {
                "agent": self.name,
                "sub_intent": sub_intent,
                "data_sources": list(tool_results.keys()),
                "has_rag_context": rag_context != "No policy information available.",
            }

        except Exception as e:
            self.logger.error(f"Loan processing error: {e}")
            state["response"] = (
                "I apologize, I'm having trouble processing your loan query. "
                "Please visit your nearest branch or call our loan helpline at 1-800-BANK-LOAN."
            )
            state["error"] = str(e)

        return state

    # ─── SUB-INTENT HANDLERS ─────────────────────────────

    def _handle_emi_query(self, query: str, query_lower: str) -> dict:
        """Handle EMI calculation requests."""
        self.logger.info("Sub-intent: emi_calculation")

        amount = extract_amount_from_text(query)
        if not amount:
            amount = 50000  # Default

        loan_type = self._detect_loan_type(query_lower)

        rate_defaults = {
            "personal": 12.0, "home": 8.0, "auto": 9.0,
            "education": 7.0, "business": 11.0
        }
        rate = rate_defaults.get(loan_type, 12.0)

        tenure_defaults = {
            "personal": 36, "home": 240, "auto": 60,
            "education": 84, "business": 48
        }
        tenure = tenure_defaults.get(loan_type, 36)

        emi = calculate_loan_emi(amount, rate, tenure)
        return {"emi_calculation": emi, "loan_type_detected": loan_type}

    def _handle_eligibility_query(self, customer_id: str, query_lower: str) -> dict:
        """Handle eligibility check requests."""
        self.logger.info("Sub-intent: eligibility_check")

        loan_type = self._detect_loan_type(query_lower)
        amount = extract_amount_from_text(query_lower) or 25000

        eligibility = check_loan_eligibility(customer_id, loan_type, amount)
        return {"eligibility": eligibility}

    def _handle_status_query(self, customer_id: str) -> dict:
        """Handle loan status requests."""
        self.logger.info("Sub-intent: loan_status")

        status = get_loan_status(customer_id)
        return {"loan_status": status}

    def _handle_compare_query(self, query: str, query_lower: str) -> dict:
        """Handle loan comparison requests."""
        self.logger.info("Sub-intent: loan_comparison")

        loan_type = self._detect_loan_type(query_lower)
        amount = extract_amount_from_text(query) or 30000

        comparison = compare_loan_options(amount, loan_type)
        return {"loan_comparison": comparison}

    def _handle_prepay_query(self, customer_id: str) -> dict:
        """Handle prepayment queries."""
        self.logger.info("Sub-intent: prepayment")

        status = get_loan_status(customer_id)
        return {
            "loan_status": status,
            "prepayment_info": {
                "policy": "Prepayment allowed after 6 months with no penalty.",
                "methods": "Online banking, mobile app, or at any branch.",
                "note": "Both partial and full prepayment accepted.",
            }
        }

    # ─── HELPERS ─────────────────────────────────────────

    def _detect_loan_type(self, query_lower: str) -> str:
        """Detect loan type from query."""
        if any(kw in query_lower for kw in ["home", "house", "mortgage", "property"]):
            return "home"
        elif any(kw in query_lower for kw in ["car", "auto", "vehicle"]):
            return "auto"
        elif any(kw in query_lower for kw in ["education", "student", "college", "university"]):
            return "education"
        elif any(kw in query_lower for kw in ["business", "startup", "company"]):
            return "business"
        else:
            return "personal"

    def _detect_sub_intent(self, query_lower: str) -> str:
        """Detect the loan sub-intent."""
        if any(kw in query_lower for kw in ["emi", "calculate", "monthly payment", "installment"]):
            return "emi"
        elif any(kw in query_lower for kw in ["eligible", "eligibility", "qualify", "can i get", "apply"]):
            return "eligibility"
        elif any(kw in query_lower for kw in ["status", "my loan", "existing", "current loan", "remaining"]):
            return "status"
        elif any(kw in query_lower for kw in ["compare", "options", "best rate", "which loan"]):
            return "compare"
        elif any(kw in query_lower for kw in ["prepay", "foreclose", "early payment", "pay off"]):
            return "prepay"
        else:
            return "general"


# Singleton
loan_officer_agent = LoanOfficerAgent()