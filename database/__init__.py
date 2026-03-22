"""Database package - models, manager, and seed data."""
from database.db_manager import db_manager
from database.models import (
    Customer, Account, Transaction, Loan,
    Complaint, KYCDocument, FraudAlert
)

__all__ = [
    "db_manager",
    "Customer", "Account", "Transaction", "Loan",
    "Complaint", "KYCDocument", "FraudAlert",
]