"""
Account Tools — Lookup, balance check, account summary.
Used by: Customer Service Agent, Financial Advisor Agent.
"""

from typing import Optional
from datetime import datetime

from database.db_manager import db_manager
from database.models import AccountStatus
from utils.logger import get_tool_logger
from utils.helper import mask_account_number, format_currency

logger = get_tool_logger("account")


def get_customer_profile(customer_id: str) -> dict:
    """
    Fetch complete customer profile.

    Args:
        customer_id: Customer ID (e.g., 'CUST00001')

    Returns:
        Dict with customer details or error message
    """
    try:
        customer = db_manager.get_customer(customer_id)
        if not customer:
            return {"error": f"Customer {customer_id} not found"}

        return {
            "customer_id": customer.customer_id,
            "name": customer.full_name,
            "email": customer.email,
            "phone": customer.phone,
            "date_of_birth": str(customer.date_of_birth),
            "address": f"{customer.address}, {customer.city}, {customer.state} {customer.zip_code}",
            "credit_score": customer.credit_score,
            "risk_level": customer.risk_level.value if customer.risk_level else "unknown",
            "is_active": customer.is_active,
            "member_since": str(customer.created_at.date()) if customer.created_at else "N/A",
        }
    except Exception as e:
        logger.error(f"Error fetching customer profile: {e}")
        return {"error": str(e)}


def get_account_balance(account_number: str) -> dict:
    """
    Get account balance and basic info.

    Args:
        account_number: Account number (e.g., 'ACC1234567890')

    Returns:
        Dict with balance info
    """
    try:
        account = db_manager.get_account(account_number)
        if not account:
            return {"error": f"Account {account_number} not found"}

        return {
            "account_number": mask_account_number(account.account_number),
            "account_number_full": account.account_number,
            "account_type": account.account_type.value,
            "balance": account.balance,
            "balance_formatted": format_currency(account.balance, account.currency),
            "currency": account.currency,
            "status": account.status.value,
            "interest_rate": account.interest_rate,
            "daily_limit": account.daily_limit,
            "monthly_limit": account.monthly_limit,
            "last_activity": str(account.last_activity) if account.last_activity else "N/A",
        }
    except Exception as e:
        logger.error(f"Error fetching balance: {e}")
        return {"error": str(e)}


def get_all_accounts(customer_id: str) -> dict:
    """
    Get all accounts for a customer with balances.

    Args:
        customer_id: Customer ID

    Returns:
        Dict with list of accounts and total balance
    """
    try:
        accounts = db_manager.get_customer_accounts(customer_id)
        if not accounts:
            return {"error": f"No accounts found for {customer_id}"}

        account_list = []
        total_balance = 0.0

        for acc in accounts:
            account_list.append({
                "account_number": mask_account_number(acc.account_number),
                "account_number_full": acc.account_number,
                "type": acc.account_type.value,
                "balance": acc.balance,
                "balance_formatted": format_currency(acc.balance, acc.currency),
                "status": acc.status.value,
                "interest_rate": f"{acc.interest_rate}%",
            })
            total_balance += acc.balance

        return {
            "customer_id": customer_id,
            "total_accounts": len(account_list),
            "accounts": account_list,
            "total_balance": total_balance,
            "total_balance_formatted": format_currency(total_balance),
        }
    except Exception as e:
        logger.error(f"Error fetching accounts: {e}")
        return {"error": str(e)}


def get_account_summary(customer_id: str) -> dict:
    """
    Get comprehensive financial summary for a customer.

    Args:
        customer_id: Customer ID

    Returns:
        Dict with complete financial overview
    """
    try:
        summary = db_manager.get_account_summary(customer_id)
        customer = db_manager.get_customer(customer_id)

        if not customer:
            return {"error": f"Customer {customer_id} not found"}

        # Get complaints count
        complaints = db_manager.get_customer_complaints(customer_id)
        open_complaints = [c for c in complaints if c.status.value in ("open", "in_progress")]

        # Get KYC status
        kyc_docs = db_manager.get_customer_kyc(customer_id)
        kyc_verified = all(d.status.value == "verified" for d in kyc_docs) if kyc_docs else False

        return {
            "customer_id": customer_id,
            "customer_name": customer.full_name,
            "credit_score": customer.credit_score,
            "risk_level": customer.risk_level.value if customer.risk_level else "unknown",
            "total_accounts": summary["total_accounts"],
            "total_balance": format_currency(summary["total_balance"]),
            "active_loans": summary["active_loans"],
            "total_loan_outstanding": format_currency(summary["total_loan_outstanding"]),
            "net_worth": format_currency(summary["net_worth"]),
            "open_complaints": len(open_complaints),
            "kyc_verified": kyc_verified,
            "member_since": str(customer.created_at.date()) if customer.created_at else "N/A",
        }
    except Exception as e:
        logger.error(f"Error fetching account summary: {e}")
        return {"error": str(e)}


def check_account_status(account_number: str) -> dict:
    """
    Check if account is active and usable.

    Returns:
        Dict with status details and any restrictions
    """
    try:
        account = db_manager.get_account(account_number)
        if not account:
            return {"error": f"Account {account_number} not found"}

        is_usable = account.status == AccountStatus.ACTIVE
        restrictions = []

        if account.status == AccountStatus.FROZEN:
            restrictions.append("Account is frozen. Contact support.")
        elif account.status == AccountStatus.INACTIVE:
            restrictions.append("Account is inactive. Visit branch to reactivate.")
        elif account.status == AccountStatus.CLOSED:
            restrictions.append("Account is closed.")

        if account.balance < 0:
            restrictions.append(f"Account has negative balance: {format_currency(account.balance)}")

        return {
            "account_number": mask_account_number(account.account_number),
            "status": account.status.value,
            "is_usable": is_usable,
            "restrictions": restrictions,
            "balance": format_currency(account.balance),
            "account_type": account.account_type.value,
        }
    except Exception as e:
        logger.error(f"Error checking account status: {e}")
        return {"error": str(e)}


def search_customer(search_term: str) -> dict:
    """
    Search for customer by ID, email, or name.

    Args:
        search_term: Customer ID, email, or partial name

    Returns:
        Dict with matching customers
    """
    try:
        search_term = search_term.strip()

        # Try by customer ID
        if search_term.upper().startswith("CUST"):
            customer = db_manager.get_customer(search_term.upper())
            if customer:
                return {
                    "found": True,
                    "match_type": "customer_id",
                    "customers": [get_customer_profile(customer.customer_id)],
                }

        # Try by email
        if "@" in search_term:
            customer = db_manager.get_customer_by_email(search_term.lower())
            if customer:
                return {
                    "found": True,
                    "match_type": "email",
                    "customers": [get_customer_profile(customer.customer_id)],
                }

        # Search by name across all customers
        all_customers = db_manager.get_all_customers()
        matches = []
        for c in all_customers:
            if search_term.lower() in c.full_name.lower():
                matches.append(get_customer_profile(c.customer_id))

        if matches:
            return {
                "found": True,
                "match_type": "name",
                "customers": matches,
            }

        return {"found": False, "message": f"No customer found for: {search_term}"}

    except Exception as e:
        logger.error(f"Error searching customer: {e}")
        return {"error": str(e)}