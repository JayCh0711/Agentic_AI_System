"""
SQLAlchemy ORM models for AgentBanker.
Defines all database tables for the banking system.
"""

import enum
from datetime import datetime, date
from sqlalchemy import (
    Column, Integer, String, Float, Boolean, DateTime,
    Date, Text, Enum, ForeignKey, CheckConstraint, Index
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


# ─── ENUMS ───────────────────────────────────────────────

class AccountType(str, enum.Enum):
    SAVINGS = "savings"
    CHECKING = "checking"
    FIXED_DEPOSIT = "fixed_deposit"
    CREDIT = "credit"


class AccountStatus(str, enum.Enum):
    ACTIVE = "active"
    INACTIVE = "inactive"
    FROZEN = "frozen"
    CLOSED = "closed"


class TransactionType(str, enum.Enum):
    CREDIT = "credit"
    DEBIT = "debit"
    TRANSFER = "transfer"
    FEE = "fee"
    INTEREST = "interest"
    REFUND = "refund"


class TransactionStatus(str, enum.Enum):
    SUCCESS = "success"
    PENDING = "pending"
    FAILED = "failed"
    FLAGGED = "flagged"
    REVERSED = "reversed"


class LoanType(str, enum.Enum):
    PERSONAL = "personal"
    HOME = "home"
    AUTO = "auto"
    EDUCATION = "education"
    BUSINESS = "business"


class LoanStatus(str, enum.Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    DISBURSED = "disbursed"
    CLOSED = "closed"
    DEFAULTED = "defaulted"


class ComplaintStatus(str, enum.Enum):
    OPEN = "open"
    IN_PROGRESS = "in_progress"
    RESOLVED = "resolved"
    ESCALATED = "escalated"
    CLOSED = "closed"


class ComplaintCategory(str, enum.Enum):
    TRANSACTION = "transaction"
    ACCOUNT = "account"
    LOAN = "loan"
    CARD = "card"
    SERVICE = "service"
    FRAUD = "fraud"
    OTHER = "other"


class KYCStatus(str, enum.Enum):
    PENDING = "pending"
    VERIFIED = "verified"
    REJECTED = "rejected"
    EXPIRED = "expired"


class RiskLevel(str, enum.Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


# ─── MODELS ──────────────────────────────────────────────

class Customer(Base):
    __tablename__ = "customers"

    id = Column(Integer, primary_key=True, autoincrement=True)
    customer_id = Column(String(20), unique=True, nullable=False, index=True)
    first_name = Column(String(50), nullable=False)
    last_name = Column(String(50), nullable=False)
    email = Column(String(100), unique=True, nullable=False)
    phone = Column(String(20), nullable=False)
    date_of_birth = Column(Date, nullable=False)
    address = Column(Text)
    city = Column(String(50))
    state = Column(String(50))
    zip_code = Column(String(10))
    credit_score = Column(Integer, default=650)
    risk_level = Column(Enum(RiskLevel), default=RiskLevel.LOW)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    accounts = relationship("Account", back_populates="customer", cascade="all, delete-orphan")
    loans = relationship("Loan", back_populates="customer", cascade="all, delete-orphan")
    complaints = relationship("Complaint", back_populates="customer", cascade="all, delete-orphan")
    kyc_documents = relationship("KYCDocument", back_populates="customer", cascade="all, delete-orphan")

    @property
    def full_name(self):
        return f"{self.first_name} {self.last_name}"

    def __repr__(self):
        return f"<Customer {self.customer_id}: {self.full_name}>"


class Account(Base):
    __tablename__ = "accounts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    account_number = Column(String(20), unique=True, nullable=False, index=True)
    customer_id = Column(String(20), ForeignKey("customers.customer_id"), nullable=False)
    account_type = Column(Enum(AccountType), nullable=False)
    balance = Column(Float, default=0.0)
    currency = Column(String(3), default="USD")
    status = Column(Enum(AccountStatus), default=AccountStatus.ACTIVE)
    daily_limit = Column(Float, default=5000.0)
    monthly_limit = Column(Float, default=50000.0)
    interest_rate = Column(Float, default=0.0)
    opened_date = Column(Date, default=date.today)
    last_activity = Column(DateTime, default=datetime.utcnow)
    created_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        CheckConstraint("balance >= -10000", name="check_balance_floor"),
        Index("idx_customer_account", "customer_id", "account_type"),
    )

    # Relationships
    customer = relationship("Customer", back_populates="accounts")
    sent_transactions = relationship(
        "Transaction",
        foreign_keys="Transaction.from_account",
        back_populates="sender_account"
    )
    received_transactions = relationship(
        "Transaction",
        foreign_keys="Transaction.to_account",
        back_populates="receiver_account"
    )

    def __repr__(self):
        return f"<Account {self.account_number} ({self.account_type.value}): ${self.balance:.2f}>"


class Transaction(Base):
    __tablename__ = "transactions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    transaction_id = Column(String(30), unique=True, nullable=False, index=True)
    from_account = Column(String(20), ForeignKey("accounts.account_number"), nullable=True)
    to_account = Column(String(20), ForeignKey("accounts.account_number"), nullable=True)
    transaction_type = Column(Enum(TransactionType), nullable=False)
    amount = Column(Float, nullable=False)
    currency = Column(String(3), default="USD")
    description = Column(Text)
    category = Column(String(30), default="other")
    status = Column(Enum(TransactionStatus), default=TransactionStatus.SUCCESS)
    reference_id = Column(String(30))
    merchant_name = Column(String(100))
    location = Column(String(100))
    is_flagged = Column(Boolean, default=False)
    flag_reason = Column(Text)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        CheckConstraint("amount > 0", name="check_positive_amount"),
        Index("idx_transaction_date", "from_account", "timestamp"),
    )

    # Relationships
    sender_account = relationship(
        "Account",
        foreign_keys=[from_account],
        back_populates="sent_transactions"
    )
    receiver_account = relationship(
        "Account",
        foreign_keys=[to_account],
        back_populates="received_transactions"
    )

    def __repr__(self):
        return f"<Transaction {self.transaction_id}: {self.transaction_type.value} ${self.amount:.2f}>"


class Loan(Base):
    __tablename__ = "loans"

    id = Column(Integer, primary_key=True, autoincrement=True)
    loan_id = Column(String(20), unique=True, nullable=False, index=True)
    customer_id = Column(String(20), ForeignKey("customers.customer_id"), nullable=False)
    loan_type = Column(Enum(LoanType), nullable=False)
    principal_amount = Column(Float, nullable=False)
    interest_rate = Column(Float, nullable=False)
    tenure_months = Column(Integer, nullable=False)
    emi_amount = Column(Float)
    total_payable = Column(Float)
    amount_paid = Column(Float, default=0.0)
    remaining_balance = Column(Float)
    status = Column(Enum(LoanStatus), default=LoanStatus.PENDING)
    purpose = Column(Text)
    collateral = Column(Text)
    applied_date = Column(Date, default=date.today)
    approved_date = Column(Date, nullable=True)
    disbursed_date = Column(Date, nullable=True)
    next_emi_date = Column(Date, nullable=True)
    missed_payments = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        CheckConstraint("principal_amount > 0", name="check_positive_principal"),
        CheckConstraint("interest_rate >= 0", name="check_non_negative_rate"),
    )

    # Relationships
    customer = relationship("Customer", back_populates="loans")

    def __repr__(self):
        return f"<Loan {self.loan_id}: {self.loan_type.value} ${self.principal_amount:.2f}>"


class Complaint(Base):
    __tablename__ = "complaints"

    id = Column(Integer, primary_key=True, autoincrement=True)
    complaint_id = Column(String(20), unique=True, nullable=False, index=True)
    customer_id = Column(String(20), ForeignKey("customers.customer_id"), nullable=False)
    category = Column(Enum(ComplaintCategory), nullable=False)
    subject = Column(String(200), nullable=False)
    description = Column(Text, nullable=False)
    status = Column(Enum(ComplaintStatus), default=ComplaintStatus.OPEN)
    priority = Column(String(10), default="medium")
    resolution = Column(Text, nullable=True)
    assigned_to = Column(String(50), nullable=True)
    filed_date = Column(DateTime, default=datetime.utcnow)
    resolved_date = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    customer = relationship("Customer", back_populates="complaints")

    def __repr__(self):
        return f"<Complaint {self.complaint_id}: {self.category.value} - {self.status.value}>"


class KYCDocument(Base):
    __tablename__ = "kyc_documents"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(String(20), unique=True, nullable=False, index=True)
    customer_id = Column(String(20), ForeignKey("customers.customer_id"), nullable=False)
    document_type = Column(String(30), nullable=False)  # passport, license, ssn, utility_bill
    document_number = Column(String(50), nullable=False)
    issued_date = Column(Date, nullable=True)
    expiry_date = Column(Date, nullable=True)
    status = Column(Enum(KYCStatus), default=KYCStatus.PENDING)
    verification_notes = Column(Text, nullable=True)
    verified_by = Column(String(50), nullable=True)
    verified_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    customer = relationship("Customer", back_populates="kyc_documents")

    def __repr__(self):
        return f"<KYC {self.document_id}: {self.document_type} - {self.status.value}>"


class FraudAlert(Base):
    __tablename__ = "fraud_alerts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    alert_id = Column(String(20), unique=True, nullable=False, index=True)
    transaction_id = Column(String(30), ForeignKey("transactions.transaction_id"), nullable=True)
    account_number = Column(String(20), ForeignKey("accounts.account_number"), nullable=False)
    alert_type = Column(String(50), nullable=False)
    risk_score = Column(Float, default=0.0)
    description = Column(Text, nullable=False)
    is_resolved = Column(Boolean, default=False)
    resolution_notes = Column(Text, nullable=True)
    detected_at = Column(DateTime, default=datetime.utcnow)
    resolved_at = Column(DateTime, nullable=True)

    def __repr__(self):
        return f"<FraudAlert {self.alert_id}: risk={self.risk_score}>"