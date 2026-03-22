"""
Loan Tools — EMI calculator, eligibility check, loan status.
Used by: Loan Officer Agent.
"""

from typing import Optional
from datetime import date

from database.db_manager import db_manager
from database.models import LoanStatus, LoanType
from utils.logger import get_tool_logger
from utils.helper import format_currency, calculate_emi

logger = get_tool_logger("loan")


def calculate_loan_emi(
    principal: float,
    annual_rate: float,
    tenure_months: int
) -> dict:
    """
    Calculate EMI for a loan.

    Args:
        principal: Loan amount
        annual_rate: Annual interest rate (e.g., 8.5)
        tenure_months: Loan tenure in months

    Returns:
        Dict with EMI details
    """
    try:
        if principal <= 0:
            return {"error": "Principal amount must be positive"}
        if annual_rate < 0:
            return {"error": "Interest rate cannot be negative"}
        if tenure_months <= 0:
            return {"error": "Tenure must be positive"}

        emi_info = calculate_emi(principal, annual_rate, tenure_months)

        return {
            "principal": format_currency(principal),
            "annual_interest_rate": f"{annual_rate}%",
            "tenure_months": tenure_months,
            "tenure_years": round(tenure_months / 12, 1),
            "monthly_emi": format_currency(emi_info["emi"]),
            "total_payment": format_currency(emi_info["total_payment"]),
            "total_interest": format_currency(emi_info["total_interest"]),
            "interest_to_principal_ratio": f"{(emi_info['total_interest'] / principal * 100):.1f}%",
        }
    except Exception as e:
        logger.error(f"EMI calculation error: {e}")
        return {"error": str(e)}


def check_loan_eligibility(customer_id: str, loan_type: str, requested_amount: float) -> dict:
    """
    Check if customer is eligible for a loan.

    Args:
        customer_id: Customer ID
        loan_type: Type of loan (personal, home, auto, education, business)
        requested_amount: Requested loan amount

    Returns:
        Dict with eligibility assessment
    """
    try:
        customer = db_manager.get_customer(customer_id)
        if not customer:
            return {"error": f"Customer {customer_id} not found"}

        # Get existing loans
        existing_loans = db_manager.get_customer_loans(customer_id)
        active_loans = [
            l for l in existing_loans
            if l.status.value in ("approved", "disbursed")
        ]

        total_outstanding = sum(
            (l.remaining_balance or 0) for l in active_loans
        )

        total_emi = sum(
            (l.emi_amount or 0) for l in active_loans
        )

        # Get account info for income estimation
        accounts = db_manager.get_customer_accounts(customer_id)
        total_balance = sum(a.balance for a in accounts)

        # Eligibility rules
        credit_score = customer.credit_score or 0
        issues = []
        recommendations = []

        # Rule 1: Credit score check
        min_scores = {
            "personal": 650, "home": 700, "auto": 650,
            "education": 600, "business": 680
        }
        min_score = min_scores.get(loan_type, 650)

        if credit_score < min_score:
            issues.append(f"Credit score {credit_score} is below minimum {min_score} for {loan_type} loan")

        # Rule 2: Existing debt ratio
        max_debt_ratio = 0.5  # Total debt should not exceed 50% of estimated capacity
        estimated_capacity = total_balance * 3  # Simple estimation
        debt_ratio = total_outstanding / estimated_capacity if estimated_capacity > 0 else 1

        if debt_ratio > max_debt_ratio:
            issues.append(f"Debt ratio ({debt_ratio:.0%}) exceeds maximum ({max_debt_ratio:.0%})")

        # Rule 3: Amount limits
        max_amounts = {
            "personal": 50000, "home": 500000, "auto": 75000,
            "education": 100000, "business": 200000
        }
        max_amount = max_amounts.get(loan_type, 50000)

        if requested_amount > max_amount:
            issues.append(f"Requested amount {format_currency(requested_amount)} exceeds max {format_currency(max_amount)}")

        # Rule 4: Risk level
        if customer.risk_level and customer.risk_level.value == "high":
            issues.append("Customer is flagged as high risk")

        # Rule 5: Too many active loans
        if len(active_loans) >= 3:
            issues.append(f"Customer already has {len(active_loans)} active loans")

        # Determine eligibility
        if not issues:
            eligibility = "ELIGIBLE"
            # Suggest interest rate based on credit score
            if credit_score >= 750:
                suggested_rate = "7.5% - 9.0%"
            elif credit_score >= 700:
                suggested_rate = "9.0% - 12.0%"
            elif credit_score >= 650:
                suggested_rate = "12.0% - 15.0%"
            else:
                suggested_rate = "15.0% - 18.0%"
        elif len(issues) <= 2 and credit_score >= min_score - 30:
            eligibility = "REVIEW_NEEDED"
            suggested_rate = "14.0% - 18.0%"
            recommendations.append("Manual review by senior loan officer recommended")
        else:
            eligibility = "NOT_ELIGIBLE"
            suggested_rate = "N/A"
            recommendations.append("Consider improving credit score before reapplying")
            recommendations.append("Reduce existing debt burden")

        return {
            "customer_id": customer_id,
            "customer_name": customer.full_name,
            "loan_type": loan_type,
            "requested_amount": format_currency(requested_amount),
            "eligibility": eligibility,
            "credit_score": credit_score,
            "existing_active_loans": len(active_loans),
            "total_outstanding_debt": format_currency(total_outstanding),
            "current_monthly_emi": format_currency(total_emi),
            "suggested_interest_rate": suggested_rate,
            "issues": issues if issues else ["None — all criteria met"],
            "recommendations": recommendations if recommendations else ["Proceed with application"],
        }
    except Exception as e:
        logger.error(f"Eligibility check error: {e}")
        return {"error": str(e)}


def get_loan_status(customer_id: str) -> dict:
    """
    Get all loans and their current status for a customer.

    Args:
        customer_id: Customer ID

    Returns:
        Dict with loan details
    """
    try:
        loans = db_manager.get_customer_loans(customer_id)

        if not loans:
            return {
                "customer_id": customer_id,
                "total_loans": 0,
                "loans": [],
                "message": "No loans found",
            }

        loan_list = []
        for loan in loans:
            progress = 0
            if loan.total_payable and loan.total_payable > 0:
                progress = round((loan.amount_paid or 0) / loan.total_payable * 100, 1)

            loan_list.append({
                "loan_id": loan.loan_id,
                "type": loan.loan_type.value,
                "principal": format_currency(loan.principal_amount),
                "interest_rate": f"{loan.interest_rate}%",
                "tenure_months": loan.tenure_months,
                "emi": format_currency(loan.emi_amount) if loan.emi_amount else "N/A",
                "total_payable": format_currency(loan.total_payable) if loan.total_payable else "N/A",
                "amount_paid": format_currency(loan.amount_paid or 0),
                "remaining": format_currency(loan.remaining_balance or 0),
                "progress": f"{progress}%",
                "status": loan.status.value,
                "next_emi_date": str(loan.next_emi_date) if loan.next_emi_date else "N/A",
                "missed_payments": loan.missed_payments or 0,
                "applied_date": str(loan.applied_date) if loan.applied_date else "N/A",
            })

        active = [l for l in loan_list if l["status"] in ("approved", "disbursed")]
        total_remaining = sum(
            (loan.remaining_balance or 0) for loan in loans
            if loan.status.value in ("approved", "disbursed")
        )

        return {
            "customer_id": customer_id,
            "total_loans": len(loan_list),
            "active_loans": len(active),
            "total_remaining_balance": format_currency(total_remaining),
            "loans": loan_list,
        }
    except Exception as e:
        logger.error(f"Error fetching loan status: {e}")
        return {"error": str(e)}


def compare_loan_options(principal: float, loan_type: str = "personal") -> dict:
    """
    Compare different loan tenure and rate options.

    Args:
        principal: Loan amount
        loan_type: Type of loan

    Returns:
        Dict with comparison of different options
    """
    try:
        rate_ranges = {
            "personal": [10.0, 12.0, 15.0],
            "home": [7.0, 8.0, 9.5],
            "auto": [8.0, 9.5, 11.0],
            "education": [6.0, 7.5, 9.0],
            "business": [10.0, 12.0, 14.0],
        }

        tenure_options = {
            "personal": [12, 24, 36, 48],
            "home": [60, 120, 180, 240],
            "auto": [24, 36, 48, 60],
            "education": [36, 60, 84, 120],
            "business": [12, 24, 36, 48],
        }

        rates = rate_ranges.get(loan_type, [10.0, 12.0, 15.0])
        tenures = tenure_options.get(loan_type, [12, 24, 36])

        comparisons = []
        for rate in rates:
            for tenure in tenures:
                emi_info = calculate_emi(principal, rate, tenure)
                comparisons.append({
                    "interest_rate": f"{rate}%",
                    "tenure_months": tenure,
                    "tenure_years": round(tenure / 12, 1),
                    "monthly_emi": format_currency(emi_info["emi"]),
                    "total_payment": format_currency(emi_info["total_payment"]),
                    "total_interest": format_currency(emi_info["total_interest"]),
                })

        return {
            "loan_type": loan_type,
            "principal": format_currency(principal),
            "options": comparisons,
            "recommendation": f"For the best rate, maintain a credit score above 750.",
        }
    except Exception as e:
        logger.error(f"Loan comparison error: {e}")
        return {"error": str(e)}