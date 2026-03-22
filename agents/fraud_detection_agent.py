"""
Fraud Detection Agent — Analyzes suspicious activity, manages alerts.
Uses tools for fraud analysis and RAG for security policy context.
"""

from agents.base_agent import BaseAgent
from agents.state import AgentState
from tools.fraud_tools import (
    check_transaction_risk, analyze_account_fraud_risk,
    get_flagged_transactions, get_fraud_alerts
)
from tools.account_tools import get_customer_profile, get_all_accounts
from models.llm_provider import llm_provider, banking_prompts
from utils.logger import get_agent_logger

logger = get_agent_logger("fraud_detection")


class FraudDetectionAgent(BaseAgent):
    """Handles fraud detection, suspicious transaction analysis, security concerns."""

    def __init__(self):
        super().__init__(
            name="fraud_detection",
            description="Analyzes suspicious transactions, manages fraud alerts, security concerns"
        )

    def process(self, state: AgentState) -> AgentState:
        """
        Process fraud-related query.
        LangGraph NODE function.
        """
        query = state.get("sanitized_query", "") or state.get("user_query", "")
        customer_id = state.get("customer_id", "")
        query_lower = query.lower()

        self.logger.info(f"Fraud analysis for {customer_id}: {query[:80]}")
        state["agent_name"] = "Fraud Detection Agent"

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

            # Step 3: Get accounts
            accounts_info = get_all_accounts(customer_id)
            account_numbers = []
            if "accounts" in accounts_info:
                account_numbers = [
                    a["account_number_full"]
                    for a in accounts_info["accounts"]
                ]

            # Step 4: Run fraud analysis on all accounts
            fraud_analyses = {}
            all_alerts = []
            all_flagged = []

            for acc_num in account_numbers:
                # Account-level fraud risk
                risk = analyze_account_fraud_risk(acc_num)
                fraud_analyses[acc_num[-4:]] = risk

                # Fraud alerts
                alerts = get_fraud_alerts(acc_num)
                if alerts.get("alerts"):
                    all_alerts.extend(alerts["alerts"])

                # Flagged transactions
                flagged = get_flagged_transactions(acc_num)
                if flagged.get("flagged_transactions"):
                    all_flagged.extend(flagged["flagged_transactions"])

            tool_results["fraud_analysis"] = fraud_analyses
            tool_results["fraud_alerts"] = all_alerts[:10]
            tool_results["flagged_transactions"] = all_flagged[:10]

            # Step 5: Check specific transaction if mentioned in entities
            entities = state.get("entities", {})
            if entities.get("transaction_ids"):
                for txn_id in entities["transaction_ids"][:3]:
                    txn_risk = check_transaction_risk(txn_id)
                    tool_results[f"txn_risk_{txn_id}"] = txn_risk

            state["tool_results"] = tool_results

            # Step 6: Determine overall risk level
            max_risk = "LOW"
            risk_order = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}

            for analysis in fraud_analyses.values():
                level = analysis.get("risk_level", "LOW")
                if risk_order.get(level, 0) > risk_order.get(max_risk, 0):
                    max_risk = level

            # Step 7: Check if escalation needed
            if max_risk in ("HIGH", "CRITICAL") or state.get("sentiment", {}).get("needs_escalation"):
                state["needs_escalation"] = True

            # Step 8: Build context with RAG
            rag_context = self._get_rag_context(tool_results)

            # Step 9: Generate response using LLM
            alert_summary = self._build_alert_summary(all_alerts, all_flagged)

            response = llm_provider.invoke_with_prompt_template(
                template=banking_prompts.FRAUD_ANALYSIS.template,
                variables={
                    "transaction_data": self._truncate(
                        f"Flagged Transactions: {str(all_flagged[:5])}", 400
                    ),
                    "customer_profile": self._truncate(
                        f"Customer: {profile.get('name')} | "
                        f"Risk Level: {profile.get('risk_level')} | "
                        f"Credit Score: {profile.get('credit_score')}", 200
                    ),
                    "alert_history": self._truncate(
                        f"Alerts: {alert_summary}\n\nSecurity Policies:\n{rag_context}", 400
                    ),
                },
                system_message=(
                    "You are a bank fraud detection specialist. "
                    "Analyze the data and provide a clear risk assessment. "
                    "Reference specific security policies when relevant. "
                    "If risk is HIGH or CRITICAL, recommend immediate action. "
                    "Always tell customer how to report fraud (1-800-BANK-SAFE). "
                    "Be specific but concise. Keep under 150 words."
                )
            )

            state["response"] = response
            state["response_metadata"] = {
                "agent": self.name,
                "overall_risk_level": max_risk,
                "total_alerts": len(all_alerts),
                "flagged_transactions": len(all_flagged),
                "needs_escalation": state.get("needs_escalation", False),
                "has_rag_context": rag_context != "No policy information available.",
            }

        except Exception as e:
            self.logger.error(f"Fraud detection error: {e}")
            state["response"] = (
                "I'm investigating your security concern. "
                "If you believe your account is compromised, "
                "please call our 24/7 fraud hotline at 1-800-BANK-SAFE immediately. "
                "You can also lock your card through the mobile app."
            )
            state["error"] = str(e)

        return state

    def _build_alert_summary(self, alerts: list, flagged: list) -> str:
        """Build readable alert summary."""
        parts = []

        if alerts:
            unresolved = [a for a in alerts if not a.get("is_resolved")]
            parts.append(f"Total Alerts: {len(alerts)}, Unresolved: {len(unresolved)}")
            for alert in alerts[:3]:
                parts.append(
                    f"  - {alert.get('type', 'Unknown')}: {alert.get('description', 'N/A')} "
                    f"(Risk: {alert.get('risk_score', 0)})"
                )
        else:
            parts.append("No fraud alerts on record.")

        if flagged:
            parts.append(f"\nFlagged Transactions: {len(flagged)}")
            for txn in flagged[:3]:
                parts.append(
                    f"  - {txn.get('transaction_id', '?')}: {txn.get('amount', '?')} "
                    f"- {txn.get('flag_reason', 'N/A')}"
                )

        return "\n".join(parts)


# Singleton
fraud_detection_agent = FraudDetectionAgent()