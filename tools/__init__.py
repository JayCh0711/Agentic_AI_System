"""
Tools package — All tools available for LangGraph agents.
"""

from tools.account_tools import (
    get_customer_profile,
    get_account_balance,
    get_all_accounts,
    get_account_summary,
    check_account_status,
    search_customer,
)

from tools.transaction_tools import (
    get_transaction_history,
    search_transaction,
    get_spending_analysis,
    get_income_analysis,
    get_cash_flow,
)

from tools.loan_tools import (
    calculate_loan_emi,
    check_loan_eligibility,
    get_loan_status,
    compare_loan_options,
)

from tools.fraud_tools import (
    check_transaction_risk,
    analyze_account_fraud_risk,
    get_flagged_transactions,
    get_fraud_alerts,
)

from tools.kyc_tools import (
    get_kyc_status,
    verify_document,
    get_kyc_requirements,
)

# Tool registry — maps tool names to functions (used by agents)
TOOL_REGISTRY = {
    # Account tools
    "get_customer_profile": get_customer_profile,
    "get_account_balance": get_account_balance,
    "get_all_accounts": get_all_accounts,
    "get_account_summary": get_account_summary,
    "check_account_status": check_account_status,
    "search_customer": search_customer,

    # Transaction tools
    "get_transaction_history": get_transaction_history,
    "search_transaction": search_transaction,
    "get_spending_analysis": get_spending_analysis,
    "get_income_analysis": get_income_analysis,
    "get_cash_flow": get_cash_flow,

    # Loan tools
    "calculate_loan_emi": calculate_loan_emi,
    "check_loan_eligibility": check_loan_eligibility,
    "get_loan_status": get_loan_status,
    "compare_loan_options": compare_loan_options,

    # Fraud tools
    "check_transaction_risk": check_transaction_risk,
    "analyze_account_fraud_risk": analyze_account_fraud_risk,
    "get_flagged_transactions": get_flagged_transactions,
    "get_fraud_alerts": get_fraud_alerts,

    # KYC tools
    "get_kyc_status": get_kyc_status,
    "verify_document": verify_document,
    "get_kyc_requirements": get_kyc_requirements,
}

__all__ = list(TOOL_REGISTRY.keys()) + ["TOOL_REGISTRY"]