"""
Utility helper functions used across the AgentBanker project.
"""

import re
import json
import hashlib
from datetime import datetime, timedelta
from typing import Any, Optional


def mask_account_number(account_number: str) -> str:
    """
    Masks account number for security display.
    Example: '1234567890' -> '******7890'
    """
    if len(account_number) <= 4:
        return "****"
    return "*" * (len(account_number) - 4) + account_number[-4:]


def mask_card_number(card_number: str) -> str:
    """
    Masks card number for display.
    Example: '4111111111111111' -> '**** **** **** 1111'
    """
    cleaned = re.sub(r'\D', '', card_number)
    if len(cleaned) < 4:
        return "****"
    masked = f"**** **** **** {cleaned[-4:]}"
    return masked


def format_currency(amount: float, currency: str = "USD") -> str:
    """Format amount as currency string."""
    symbols = {"USD": "$", "EUR": "€", "GBP": "£", "INR": "₹"}
    symbol = symbols.get(currency, currency + " ")
    return f"{symbol}{amount:,.2f}"


def calculate_emi(principal: float, annual_rate: float, tenure_months: int) -> dict:
    """
    Calculate EMI (Equated Monthly Installment).

    Returns dict with emi, total_payment, total_interest.
    """
    if annual_rate == 0:
        emi = principal / tenure_months
        return {
            "emi": round(emi, 2),
            "total_payment": round(principal, 2),
            "total_interest": 0.0,
        }

    monthly_rate = annual_rate / (12 * 100)
    emi = principal * monthly_rate * (1 + monthly_rate) ** tenure_months
    emi /= ((1 + monthly_rate) ** tenure_months - 1)
    total_payment = emi * tenure_months
    total_interest = total_payment - principal

    return {
        "emi": round(emi, 2),
        "total_payment": round(total_payment, 2),
        "total_interest": round(total_interest, 2),
    }


def generate_reference_id(prefix: str = "TXN") -> str:
    """Generate a unique reference ID."""
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S%f")
    hash_str = hashlib.md5(timestamp.encode()).hexdigest()[:8].upper()
    return f"{prefix}-{hash_str}"


def parse_date_range(period: str) -> tuple[datetime, datetime]:
    """
    Parse natural language period into date range.

    Supports: 'last 7 days', 'last month', 'last 30 days', 'this month'
    """
    now = datetime.now()

    period = period.lower().strip()

    if "last 7 days" in period or "past week" in period:
        start = now - timedelta(days=7)
    elif "last 30 days" in period or "last month" in period:
        start = now - timedelta(days=30)
    elif "last 90 days" in period or "last 3 months" in period:
        start = now - timedelta(days=90)
    elif "this month" in period:
        start = now.replace(day=1, hour=0, minute=0, second=0)
    elif "this year" in period:
        start = now.replace(month=1, day=1, hour=0, minute=0, second=0)
    else:
        start = now - timedelta(days=30)  # Default: last 30 days

    return start, now


def sanitize_input(text: str) -> str:
    """Basic input sanitization."""
    # Remove potential SQL injection patterns
    dangerous_patterns = [
        r';\s*DROP', r';\s*DELETE', r';\s*UPDATE', r';\s*INSERT',
        r'--', r'/\*', r'\*/', r'xp_', r'EXEC\s',
    ]
    cleaned = text
    for pattern in dangerous_patterns:
        cleaned = re.sub(pattern, '', cleaned, flags=re.IGNORECASE)

    # Limit length
    cleaned = cleaned[:1000]
    return cleaned.strip()


def extract_amount_from_text(text: str) -> Optional[float]:
    """Extract monetary amount from text."""
    patterns = [
        r'\$\s*([\d,]+\.?\d*)',
        r'([\d,]+\.?\d*)\s*(?:dollars|usd)',
        r'(?:amount|sum|total)\s*(?:of|:)?\s*\$?\s*([\d,]+\.?\d*)',
        r'₹\s*([\d,]+\.?\d*)',
        r'([\d,]+\.?\d*)\s*(?:rupees|inr)',
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            amount_str = match.group(1).replace(',', '')
            return float(amount_str)
    return None


def classify_transaction_category(description: str) -> str:
    """Rule-based transaction categorization."""
    description = description.lower()

    categories = {
        "food": ["restaurant", "cafe", "food", "pizza", "burger", "dining",
                 "starbucks", "mcdonald", "uber eats", "doordash", "grubhub"],
        "transport": ["uber", "lyft", "gas", "fuel", "parking", "transit",
                      "airline", "flight", "taxi"],
        "shopping": ["amazon", "walmart", "target", "mall", "store", "shop",
                     "ebay", "purchase"],
        "utilities": ["electric", "water", "gas bill", "internet", "phone",
                      "utility", "cable"],
        "healthcare": ["hospital", "pharmacy", "doctor", "medical", "health",
                       "dental", "clinic"],
        "entertainment": ["netflix", "spotify", "movie", "theater", "gaming",
                          "subscription"],
        "rent": ["rent", "mortgage", "housing", "lease"],
        "salary": ["salary", "payroll", "wages", "income", "deposit"],
        "transfer": ["transfer", "zelle", "venmo", "wire"],
    }

    for category, keywords in categories.items():
        if any(kw in description for kw in keywords):
            return category

    return "other"