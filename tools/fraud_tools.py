"""
Fraud Detection Tools — Risk scoring, pattern analysis, alert management.
Used by: Fraud Detection Agent.
"""

from typing import Optional
from datetime import datetime, timedelta
from collections import defaultdict

from database.db_manager import db_manager
from database.models import FraudAlert, TransactionStatus
from utils.logger import get_tool_logger
from utils.helper import format_currency, mask_account_number, generate_reference_id

logger = get_tool_logger("fraud")


def check_transaction_risk(transaction_id: str) -> dict:
    """
    Assess risk level of a specific transaction.

    Args:
        transaction_id: Transaction ID

    Returns:
        Dict with risk assessment
    """
    try:
        txn = db_manager.get_transaction_by_id(transaction_id)
        if not txn:
            return {"error": f"Transaction {transaction_id} not found"}

        risk_score = 0.0
        risk_factors = []

        # Factor 1: Amount-based risk
        if txn.amount > 5000:
            risk_score += 0.3
            risk_factors.append(f"High amount: {format_currency(txn.amount)}")
        elif txn.amount > 2000:
            risk_score += 0.15
            risk_factors.append(f"Moderate amount: {format_currency(txn.amount)}")

        # Factor 2: Already flagged
        if txn.is_flagged:
            risk_score += 0.3
            risk_factors.append(f"Previously flagged: {txn.flag_reason}")

        # Factor 3: Time-based (late night transactions)
        if txn.timestamp:
            hour = txn.timestamp.hour
            if hour >= 23 or hour <= 5:
                risk_score += 0.2
                risk_factors.append(f"Late night transaction at {hour}:00")

        # Factor 4: Status check
        if txn.status == TransactionStatus.FAILED:
            risk_score += 0.1
            risk_factors.append("Transaction failed")

        # Determine risk level
        risk_score = min(risk_score, 1.0)
        if risk_score >= 0.7:
            risk_level = "CRITICAL"
        elif risk_score >= 0.5:
            risk_level = "HIGH"
        elif risk_score >= 0.3:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        return {
            "transaction_id": txn.transaction_id,
            "amount": format_currency(txn.amount),
            "type": txn.transaction_type.value,
            "merchant": txn.merchant_name or "N/A",
            "location": txn.location or "N/A",
            "risk_score": round(risk_score, 2),
            "risk_level": risk_level,
            "risk_factors": risk_factors if risk_factors else ["No risk factors identified"],
            "recommendation": _get_risk_recommendation(risk_level),
        }
    except Exception as e:
        logger.error(f"Transaction risk check error: {e}")
        return {"error": str(e)}


def analyze_account_fraud_risk(account_number: str) -> dict:
    """
    Comprehensive fraud risk analysis for an account.
    Analyzes patterns across recent transactions.

    Args:
        account_number: Account number

    Returns:
        Dict with account-level fraud analysis
    """
    try:
        account = db_manager.get_account(account_number)
        if not account:
            return {"error": f"Account {account_number} not found"}

        # Get recent transactions
        transactions = db_manager.get_transactions(account_number, limit=100)

        if not transactions:
            return {
                "account_number": mask_account_number(account_number),
                "risk_level": "LOW",
                "message": "No transactions to analyze",
            }

        risk_score = 0.0
        risk_factors = []
        suspicious_txns = []

        # Pattern 1: Rapid successive transactions
        recent_txns = [t for t in transactions if t.timestamp and
                       t.timestamp > datetime.utcnow() - timedelta(hours=24)]
        if len(recent_txns) > 10:
            risk_score += 0.25
            risk_factors.append(f"High frequency: {len(recent_txns)} transactions in 24 hours")

        # Pattern 2: Large transactions
        large_txns = [t for t in transactions if t.amount > 3000]
        if len(large_txns) > 3:
            risk_score += 0.2
            risk_factors.append(f"Multiple large transactions: {len(large_txns)} over $3,000")

        # Pattern 3: Already flagged transactions
        flagged = [t for t in transactions if t.is_flagged]
        if flagged:
            risk_score += 0.15 * min(len(flagged), 3)
            risk_factors.append(f"{len(flagged)} flagged transactions found")
            suspicious_txns.extend([
                {
                    "id": t.transaction_id,
                    "amount": format_currency(t.amount),
                    "reason": t.flag_reason or "Flagged",
                    "date": t.timestamp.strftime("%Y-%m-%d") if t.timestamp else "N/A",
                }
                for t in flagged[:5]
            ])

        # Pattern 4: Multiple locations in short time
        locations = set()
        for txn in recent_txns:
            if txn.location and txn.location != "Online":
                locations.add(txn.location)
        if len(locations) > 3:
            risk_score += 0.2
            risk_factors.append(f"Transactions from {len(locations)} different locations in 24hrs")

        # Pattern 5: Failed transactions
        failed = [t for t in transactions if t.status == TransactionStatus.FAILED]
        if len(failed) > 2:
            risk_score += 0.15
            risk_factors.append(f"{len(failed)} failed transaction attempts")

        # Get existing fraud alerts
        alerts = db_manager.get_fraud_alerts(account_number)
        unresolved_alerts = [a for a in alerts if not a.is_resolved]

        if unresolved_alerts:
            risk_score += 0.2
            risk_factors.append(f"{len(unresolved_alerts)} unresolved fraud alerts")

        risk_score = min(risk_score, 1.0)
        if risk_score >= 0.7:
            risk_level = "CRITICAL"
        elif risk_score >= 0.5:
            risk_level = "HIGH"
        elif risk_score >= 0.3:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        return {
            "account_number": mask_account_number(account_number),
            "risk_score": round(risk_score, 2),
            "risk_level": risk_level,
            "risk_factors": risk_factors if risk_factors else ["No significant risk factors"],
            "suspicious_transactions": suspicious_txns,
            "unresolved_alerts": len(unresolved_alerts),
            "total_alerts_history": len(alerts),
            "transactions_analyzed": len(transactions),
            "recommendation": _get_risk_recommendation(risk_level),
        }
    except Exception as e:
        logger.error(f"Account fraud analysis error: {e}")
        return {"error": str(e)}


def get_flagged_transactions(account_number: Optional[str] = None) -> dict:
    """
    Get all flagged/suspicious transactions.

    Args:
        account_number: Optional filter by account

    Returns:
        Dict with flagged transaction list
    """
    try:
        flagged = db_manager.get_flagged_transactions(account_number)

        txn_list = []
        for txn in flagged:
            txn_list.append({
                "transaction_id": txn.transaction_id,
                "amount": format_currency(txn.amount),
                "type": txn.transaction_type.value,
                "description": txn.description,
                "merchant": txn.merchant_name or "N/A",
                "flag_reason": txn.flag_reason or "Suspicious activity",
                "status": txn.status.value,
                "date": txn.timestamp.strftime("%Y-%m-%d %H:%M") if txn.timestamp else "N/A",
            })

        return {
            "total_flagged": len(txn_list),
            "flagged_transactions": txn_list,
        }
    except Exception as e:
        logger.error(f"Error fetching flagged transactions: {e}")
        return {"error": str(e)}


def get_fraud_alerts(account_number: Optional[str] = None) -> dict:
    """
    Get fraud alerts for an account.

    Args:
        account_number: Optional filter by account

    Returns:
        Dict with fraud alerts
    """
    try:
        alerts = db_manager.get_fraud_alerts(account_number)

        alert_list = []
        for alert in alerts:
            alert_list.append({
                "alert_id": alert.alert_id,
                "type": alert.alert_type,
                "risk_score": alert.risk_score,
                "description": alert.description,
                "is_resolved": alert.is_resolved,
                "resolution": alert.resolution_notes or "Pending",
                "detected_at": alert.detected_at.strftime("%Y-%m-%d %H:%M") if alert.detected_at else "N/A",
            })

        unresolved = [a for a in alert_list if not a["is_resolved"]]

        return {
            "total_alerts": len(alert_list),
            "unresolved_count": len(unresolved),
            "alerts": alert_list,
        }
    except Exception as e:
        logger.error(f"Error fetching fraud alerts: {e}")
        return {"error": str(e)}


def _get_risk_recommendation(risk_level: str) -> str:
    """Get recommendation based on risk level."""
    recommendations = {
        "LOW": "No immediate action needed. Continue monitoring.",
        "MEDIUM": "Review flagged transactions. Consider contacting customer for verification.",
        "HIGH": "Immediately contact customer. Consider temporary account restrictions.",
        "CRITICAL": "URGENT: Freeze account. Contact customer immediately. Report to compliance team.",
    }
    return recommendations.get(risk_level, "Review account activity.")