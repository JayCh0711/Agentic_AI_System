"""
Transaction Tools — History, search, spending analysis, categorization.
Used by: Customer Service Agent, Financial Advisor Agent, Fraud Agent.
"""

from typing import Optional
from datetime import datetime, timedelta
from collections import defaultdict

from database.db_manager import db_manager
from database.models import TransactionType, TransactionStatus
from utils.logger import get_tool_logger
from utils.helper import (
    format_currency, mask_account_number,
    parse_date_range, classify_transaction_category
)

logger = get_tool_logger("transaction")


def get_transaction_history(
    account_number: str,
    limit: int = 10,
    offset: int = 0
) -> dict:
    """
    Get recent transaction history for an account.

    Args:
        account_number: Account number
        limit: Number of transactions to return
        offset: Pagination offset

    Returns:
        Dict with transaction list
    """
    try:
        transactions = db_manager.get_transactions(account_number, limit=limit, offset=offset)

        if not transactions:
            return {
                "account_number": mask_account_number(account_number),
                "transactions": [],
                "message": "No transactions found",
            }

        txn_list = []
        for txn in transactions:
            txn_list.append({
                "transaction_id": txn.transaction_id,
                "type": txn.transaction_type.value,
                "amount": txn.amount,
                "amount_formatted": format_currency(txn.amount),
                "description": txn.description,
                "category": txn.category,
                "merchant": txn.merchant_name or "N/A",
                "location": txn.location or "N/A",
                "status": txn.status.value,
                "is_flagged": txn.is_flagged,
                "date": txn.timestamp.strftime("%Y-%m-%d %H:%M") if txn.timestamp else "N/A",
            })

        return {
            "account_number": mask_account_number(account_number),
            "total_returned": len(txn_list),
            "transactions": txn_list,
        }
    except Exception as e:
        logger.error(f"Error fetching transactions: {e}")
        return {"error": str(e)}


def search_transaction(transaction_id: str) -> dict:
    """
    Search for a specific transaction by ID.

    Args:
        transaction_id: Transaction ID (e.g., 'TXN00000001')

    Returns:
        Dict with transaction details
    """
    try:
        txn = db_manager.get_transaction_by_id(transaction_id)
        if not txn:
            return {"error": f"Transaction {transaction_id} not found"}

        return {
            "transaction_id": txn.transaction_id,
            "from_account": mask_account_number(txn.from_account) if txn.from_account else "External",
            "to_account": mask_account_number(txn.to_account) if txn.to_account else "External",
            "type": txn.transaction_type.value,
            "amount": txn.amount,
            "amount_formatted": format_currency(txn.amount),
            "description": txn.description,
            "category": txn.category,
            "merchant": txn.merchant_name or "N/A",
            "location": txn.location or "N/A",
            "status": txn.status.value,
            "reference_id": txn.reference_id,
            "is_flagged": txn.is_flagged,
            "flag_reason": txn.flag_reason,
            "date": txn.timestamp.strftime("%Y-%m-%d %H:%M:%S") if txn.timestamp else "N/A",
        }
    except Exception as e:
        logger.error(f"Error searching transaction: {e}")
        return {"error": str(e)}


def get_spending_analysis(account_number: str, period: str = "last 30 days") -> dict:
    """
    Analyze spending patterns by category.

    Args:
        account_number: Account number
        period: Time period (e.g., 'last 7 days', 'last 30 days', 'this month')

    Returns:
        Dict with spending breakdown by category
    """
    try:
        start_date, end_date = parse_date_range(period)

        # Get all transactions for the period
        all_txns = db_manager.get_transactions(account_number, limit=500)

        # Filter by date and debit only
        filtered = []
        for txn in all_txns:
            if txn.timestamp and start_date <= txn.timestamp <= end_date:
                if txn.transaction_type in (TransactionType.DEBIT, TransactionType.FEE):
                    filtered.append(txn)

        if not filtered:
            return {
                "account_number": mask_account_number(account_number),
                "period": period,
                "message": "No spending transactions found for this period",
                "total_spent": format_currency(0),
            }

        # Group by category
        category_totals = defaultdict(float)
        category_counts = defaultdict(int)

        for txn in filtered:
            cat = txn.category or "other"
            category_totals[cat] += txn.amount
            category_counts[cat] += 1

        total_spent = sum(category_totals.values())

        # Build breakdown
        breakdown = []
        for cat in sorted(category_totals, key=category_totals.get, reverse=True):
            percentage = (category_totals[cat] / total_spent * 100) if total_spent > 0 else 0
            breakdown.append({
                "category": cat,
                "amount": round(category_totals[cat], 2),
                "amount_formatted": format_currency(category_totals[cat]),
                "transaction_count": category_counts[cat],
                "percentage": round(percentage, 1),
            })

        # Find top merchant
        merchant_totals = defaultdict(float)
        for txn in filtered:
            if txn.merchant_name:
                merchant_totals[txn.merchant_name] += txn.amount

        top_merchants = sorted(merchant_totals.items(), key=lambda x: x[1], reverse=True)[:5]

        return {
            "account_number": mask_account_number(account_number),
            "period": period,
            "total_spent": round(total_spent, 2),
            "total_spent_formatted": format_currency(total_spent),
            "total_transactions": len(filtered),
            "daily_average": format_currency(total_spent / max((end_date - start_date).days, 1)),
            "category_breakdown": breakdown,
            "top_merchants": [
                {"merchant": m, "amount": format_currency(a)}
                for m, a in top_merchants
            ],
        }
    except Exception as e:
        logger.error(f"Error analyzing spending: {e}")
        return {"error": str(e)}


def get_income_analysis(account_number: str, period: str = "last 30 days") -> dict:
    """
    Analyze income/credits for an account.

    Args:
        account_number: Account number
        period: Time period

    Returns:
        Dict with income breakdown
    """
    try:
        start_date, end_date = parse_date_range(period)

        all_txns = db_manager.get_transactions(account_number, limit=500)

        # Filter credits
        credits = []
        for txn in all_txns:
            if txn.timestamp and start_date <= txn.timestamp <= end_date:
                if txn.transaction_type in (TransactionType.CREDIT, TransactionType.REFUND, TransactionType.INTEREST):
                    credits.append(txn)

        if not credits:
            return {
                "account_number": mask_account_number(account_number),
                "period": period,
                "total_income": format_currency(0),
                "message": "No income transactions found",
            }

        total_income = sum(t.amount for t in credits)

        source_totals = defaultdict(float)
        for txn in credits:
            source = txn.category or "other"
            source_totals[source] += txn.amount

        sources = []
        for src in sorted(source_totals, key=source_totals.get, reverse=True):
            sources.append({
                "source": src,
                "amount": format_currency(source_totals[src]),
                "percentage": round(source_totals[src] / total_income * 100, 1),
            })

        return {
            "account_number": mask_account_number(account_number),
            "period": period,
            "total_income": format_currency(total_income),
            "total_transactions": len(credits),
            "income_sources": sources,
        }
    except Exception as e:
        logger.error(f"Error analyzing income: {e}")
        return {"error": str(e)}


def get_cash_flow(account_number: str, period: str = "last 30 days") -> dict:
    """
    Calculate net cash flow (income - expenses).

    Returns:
        Dict with cash flow summary
    """
    try:
        spending = get_spending_analysis(account_number, period)
        income = get_income_analysis(account_number, period)

        if "error" in spending or "error" in income:
            return {"error": "Failed to calculate cash flow"}

        total_in = float(income.get("total_income", "$0").replace("$", "").replace(",", "")) if isinstance(income.get("total_income"), str) else 0
        total_out = spending.get("total_spent", 0)

        # Handle formatted string
        if isinstance(total_out, str):
            total_out = float(total_out.replace("$", "").replace(",", ""))

        net_flow = total_in - total_out
        status = "positive" if net_flow >= 0 else "negative"

        return {
            "account_number": mask_account_number(account_number),
            "period": period,
            "total_income": format_currency(total_in),
            "total_expenses": format_currency(total_out),
            "net_cash_flow": format_currency(net_flow),
            "status": status,
            "savings_rate": f"{(net_flow / total_in * 100):.1f}%" if total_in > 0 else "N/A",
        }
    except Exception as e:
        logger.error(f"Error calculating cash flow: {e}")
        return {"error": str(e)}