"""
Financial Advisor Agent — Spending analysis, savings tips, budgeting advice.
Uses tools for financial data and RAG for fee/policy context.
"""

from agents.base_agent import BaseAgent
from agents.state import AgentState
from tools.account_tools import get_customer_profile, get_account_summary
from tools.transaction_tools import (
    get_spending_analysis, get_income_analysis, get_cash_flow
)
from models.llm_provider import llm_provider, banking_prompts
from utils.logger import get_agent_logger

logger = get_agent_logger("financial_advisor")


class FinancialAdvisorAgent(BaseAgent):
    """Provides spending analysis, budgeting advice, and financial tips."""

    def __init__(self):
        super().__init__(
            name="financial_advisor",
            description="Analyzes spending, provides savings tips, budgeting advice"
        )

    def process(self, state: AgentState) -> AgentState:
        """
        Process financial advice query.
        LangGraph NODE function.
        """
        query = state.get("sanitized_query", "") or state.get("user_query", "")
        customer_id = state.get("customer_id", "")
        query_lower = query.lower()

        self.logger.info(f"Financial advice for {customer_id}: {query[:80]}")
        state["agent_name"] = "Financial Advisor Agent"

        try:
            # Step 1: Get customer profile & summary
            profile = get_customer_profile(customer_id)
            if "error" in profile:
                state["response"] = f"Customer {customer_id} not found."
                state["error"] = profile["error"]
                return state

            summary = get_account_summary(customer_id)

            # Step 2: Get existing tool results (includes RAG context)
            tool_results = state.get("tool_results", {})
            tool_results["customer_profile"] = profile
            tool_results["account_summary"] = summary

            # Step 3: Get financial data from accounts
            from database.db_manager import db_manager
            accounts = db_manager.get_customer_accounts(customer_id)

            spending_data = {}
            income_data = {}
            cashflow_data = {}

            # Determine analysis period from query
            period = self._detect_period(query_lower)

            for acc in accounts[:2]:  # First 2 accounts
                if acc.account_type.value in ("savings", "checking"):
                    acc_num = acc.account_number

                    spending = get_spending_analysis(acc_num, period)
                    if "error" not in spending:
                        spending_data[acc_num[-4:]] = spending

                    income = get_income_analysis(acc_num, period)
                    if "error" not in income:
                        income_data[acc_num[-4:]] = income

                    cashflow = get_cash_flow(acc_num, period)
                    if "error" not in cashflow:
                        cashflow_data[acc_num[-4:]] = cashflow

            tool_results["spending"] = spending_data
            tool_results["income"] = income_data
            tool_results["cash_flow"] = cashflow_data

            state["tool_results"] = tool_results

            # Step 4: Build spending summary for LLM
            spending_summary = self._build_spending_summary(spending_data)
            financial_summary = self._build_financial_summary(summary, cashflow_data)

            # Step 5: Get RAG context (fees, policies)
            rag_context = self._get_rag_context(tool_results)

            # Step 6: Build combined context
            combined_summary = financial_summary
            if rag_context and rag_context != "No policy information available.":
                combined_summary += f"\n\nRelevant Bank Info:\n{self._truncate(rag_context, 200)}"

            # Step 7: Generate advice using LLM
            response = llm_provider.invoke_with_prompt_template(
                template=banking_prompts.FINANCIAL_ADVICE.template,
                variables={
                    "customer_name": profile.get("name", "Customer"),
                    "spending_data": self._truncate(spending_summary, 400),
                    "financial_summary": self._truncate(combined_summary, 400),
                    "query": query,
                },
                system_message=(
                    "You are a friendly personal financial advisor at a bank. "
                    "Analyze the spending data and give practical, actionable advice. "
                    "Be specific about which categories to reduce spending. "
                    "Mention specific fees the customer can avoid (from bank policies). "
                    "Reference actual numbers from the data. "
                    "Keep response under 150 words."
                )
            )

            state["response"] = response
            state["response_metadata"] = {
                "agent": self.name,
                "accounts_analyzed": len(spending_data),
                "analysis_period": period,
                "has_rag_context": rag_context != "No policy information available.",
            }

        except Exception as e:
            self.logger.error(f"Financial advisor error: {e}")
            state["response"] = (
                "I'd be happy to help with financial advice. "
                "Could you please specify what aspect of your finances "
                "you'd like to discuss? (spending, savings, budgeting, fees, etc.)"
            )
            state["error"] = str(e)

        return state

    # ─── HELPERS ─────────────────────────────────────────

    def _build_spending_summary(self, spending_data: dict) -> str:
        """Build readable spending summary."""
        if not spending_data:
            return "No spending data available for the selected period."

        parts = []
        for acc_key, data in spending_data.items():
            total = data.get("total_spent_formatted", "$0")
            daily_avg = data.get("daily_average", "$0")
            parts.append(f"Account ***{acc_key}: Total spent: {total}, Daily avg: {daily_avg}")

            breakdown = data.get("category_breakdown", [])
            for cat in breakdown[:5]:
                parts.append(
                    f"  - {cat['category']}: {cat['amount_formatted']} "
                    f"({cat['percentage']}%, {cat['transaction_count']} txns)"
                )

            merchants = data.get("top_merchants", [])
            if merchants:
                parts.append("  Top merchants: " + ", ".join(
                    f"{m['merchant']} ({m['amount']})" for m in merchants[:3]
                ))

        return "\n".join(parts)

    def _build_financial_summary(self, summary: dict, cashflow: dict) -> str:
        """Build financial overview string."""
        parts = []

        if summary:
            parts.append(f"Total Balance: {summary.get('total_balance', 'N/A')}")
            parts.append(f"Active Loans: {summary.get('active_loans', 0)}")
            parts.append(f"Loan Outstanding: {summary.get('total_loan_outstanding', 'N/A')}")
            parts.append(f"Net Worth: {summary.get('net_worth', 'N/A')}")
            parts.append(f"Credit Score: {summary.get('credit_score', 'N/A')}")

        for acc_key, flow in cashflow.items():
            parts.append(f"Cash Flow (***{acc_key}): {flow.get('net_cash_flow', 'N/A')}")
            parts.append(f"  Income: {flow.get('total_income', 'N/A')}")
            parts.append(f"  Expenses: {flow.get('total_expenses', 'N/A')}")
            parts.append(f"  Savings Rate: {flow.get('savings_rate', 'N/A')}")

        return "\n".join(parts)

    def _detect_period(self, query_lower: str) -> str:
        """Detect time period from query."""
        if any(kw in query_lower for kw in ["week", "7 days", "past week"]):
            return "last 7 days"
        elif any(kw in query_lower for kw in ["3 month", "90 day", "quarter"]):
            return "last 90 days"
        elif any(kw in query_lower for kw in ["year", "annual", "12 month"]):
            return "this year"
        elif any(kw in query_lower for kw in ["this month", "current month"]):
            return "this month"
        else:
            return "last 30 days"


# Singleton
financial_advisor_agent = FinancialAdvisorAgent()