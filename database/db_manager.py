"""
Database connection manager and CRUD helper functions.
"""

from datetime import datetime
from typing import Optional
from contextlib import contextmanager

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, Session

from config.settings import settings
from utils.logger import get_db_logger
from database.models import (
    Base, Customer, Account, Transaction, Loan,
    Complaint, KYCDocument, FraudAlert
)

logger = get_db_logger()


class DatabaseManager:
    """Manages database connections and provides CRUD operations."""

    def __init__(self, db_url: Optional[str] = None):
        self.db_url = db_url or settings.database.url
        self.engine = create_engine(
            self.db_url,
            echo=settings.database.echo,
            connect_args={"check_same_thread": False}  # SQLite specific
        )
        self.SessionLocal = sessionmaker(bind=self.engine, autoflush=False, autocommit=False)
        logger.info(f"Database engine created: {self.db_url}")

    def create_tables(self):
        """Create all tables in the database."""
        Base.metadata.create_all(bind=self.engine)
        logger.info("✅ All database tables created successfully")

    def drop_tables(self):
        """Drop all tables (use with caution)."""
        Base.metadata.drop_all(bind=self.engine)
        logger.warning("⚠️ All database tables dropped")

    @contextmanager
    def get_session(self):
        """Context manager for database sessions."""
        session = self.SessionLocal()
        try:
            yield session
            session.commit()
        except Exception as e:
            session.rollback()
            logger.error(f"Database session error: {e}")
            raise
        finally:
            session.close()

    # ─── CUSTOMER OPERATIONS ──────────────────────────────

    def get_customer(self, customer_id: str) -> Optional[Customer]:
        """Fetch customer by customer_id."""
        with self.get_session() as session:
            customer = session.query(Customer).filter(
                Customer.customer_id == customer_id
            ).first()
            if customer:
                # Eagerly load relationships before session closes
                _ = customer.accounts
                _ = customer.loans
                _ = customer.complaints
                _ = customer.kyc_documents
                session.expunge(customer)
            return customer

    def get_customer_by_email(self, email: str) -> Optional[Customer]:
        """Fetch customer by email."""
        with self.get_session() as session:
            customer = session.query(Customer).filter(
                Customer.email == email
            ).first()
            if customer:
                session.expunge(customer)
            return customer

    def get_all_customers(self) -> list[Customer]:
        """Fetch all customers."""
        with self.get_session() as session:
            customers = session.query(Customer).all()
            for c in customers:
                session.expunge(c)
            return customers

    # ─── ACCOUNT OPERATIONS ───────────────────────────────

    def get_account(self, account_number: str) -> Optional[Account]:
        """Fetch account by account number."""
        with self.get_session() as session:
            account = session.query(Account).filter(
                Account.account_number == account_number
            ).first()
            if account:
                session.expunge(account)
            return account

    def get_customer_accounts(self, customer_id: str) -> list[Account]:
        """Fetch all accounts for a customer."""
        with self.get_session() as session:
            accounts = session.query(Account).filter(
                Account.customer_id == customer_id
            ).all()
            for a in accounts:
                session.expunge(a)
            return accounts

    def update_balance(self, account_number: str, new_balance: float) -> bool:
        """Update account balance."""
        with self.get_session() as session:
            account = session.query(Account).filter(
                Account.account_number == account_number
            ).first()
            if account:
                account.balance = new_balance
                account.last_activity = datetime.utcnow()
                logger.info(f"Balance updated: {account_number} -> ${new_balance:.2f}")
                return True
            return False

    # ─── TRANSACTION OPERATIONS ───────────────────────────

    def get_transactions(
        self,
        account_number: str,
        limit: int = 20,
        offset: int = 0
    ) -> list[Transaction]:
        """Fetch transactions for an account."""
        with self.get_session() as session:
            transactions = session.query(Transaction).filter(
                (Transaction.from_account == account_number) |
                (Transaction.to_account == account_number)
            ).order_by(
                Transaction.timestamp.desc()
            ).limit(limit).offset(offset).all()
            for t in transactions:
                session.expunge(t)
            return transactions

    def get_transaction_by_id(self, transaction_id: str) -> Optional[Transaction]:
        """Fetch a single transaction."""
        with self.get_session() as session:
            txn = session.query(Transaction).filter(
                Transaction.transaction_id == transaction_id
            ).first()
            if txn:
                session.expunge(txn)
            return txn

    def add_transaction(self, transaction: Transaction) -> Transaction:
        """Add a new transaction."""
        with self.get_session() as session:
            session.add(transaction)
            session.flush()
            session.expunge(transaction)
            logger.info(f"Transaction added: {transaction.transaction_id}")
            return transaction

    def get_flagged_transactions(self, account_number: Optional[str] = None) -> list[Transaction]:
        """Fetch flagged/suspicious transactions."""
        with self.get_session() as session:
            query = session.query(Transaction).filter(Transaction.is_flagged == True)
            if account_number:
                query = query.filter(
                    (Transaction.from_account == account_number) |
                    (Transaction.to_account == account_number)
                )
            results = query.order_by(Transaction.timestamp.desc()).all()
            for t in results:
                session.expunge(t)
            return results

    # ─── LOAN OPERATIONS ─────────────────────────────────

    def get_customer_loans(self, customer_id: str) -> list[Loan]:
        """Fetch all loans for a customer."""
        with self.get_session() as session:
            loans = session.query(Loan).filter(
                Loan.customer_id == customer_id
            ).all()
            for l in loans:
                session.expunge(l)
            return loans

    def get_loan(self, loan_id: str) -> Optional[Loan]:
        """Fetch a single loan."""
        with self.get_session() as session:
            loan = session.query(Loan).filter(Loan.loan_id == loan_id).first()
            if loan:
                session.expunge(loan)
            return loan

    def update_loan_status(self, loan_id: str, status: str) -> bool:
        """Update loan status."""
        with self.get_session() as session:
            loan = session.query(Loan).filter(Loan.loan_id == loan_id).first()
            if loan:
                loan.status = status
                logger.info(f"Loan {loan_id} status updated to {status}")
                return True
            return False

    # ─── COMPLAINT OPERATIONS ─────────────────────────────

    def get_customer_complaints(self, customer_id: str) -> list[Complaint]:
        """Fetch all complaints for a customer."""
        with self.get_session() as session:
            complaints = session.query(Complaint).filter(
                Complaint.customer_id == customer_id
            ).order_by(Complaint.filed_date.desc()).all()
            for c in complaints:
                session.expunge(c)
            return complaints

    def add_complaint(self, complaint: Complaint) -> Complaint:
        """File a new complaint."""
        with self.get_session() as session:
            session.add(complaint)
            session.flush()
            session.expunge(complaint)
            logger.info(f"Complaint filed: {complaint.complaint_id}")
            return complaint

    # ─── KYC OPERATIONS ──────────────────────────────────

    def get_customer_kyc(self, customer_id: str) -> list[KYCDocument]:
        """Fetch KYC documents for a customer."""
        with self.get_session() as session:
            docs = session.query(KYCDocument).filter(
                KYCDocument.customer_id == customer_id
            ).all()
            for d in docs:
                session.expunge(d)
            return docs

    # ─── FRAUD ALERT OPERATIONS ──────────────────────────

    def get_fraud_alerts(self, account_number: Optional[str] = None) -> list[FraudAlert]:
        """Fetch fraud alerts."""
        with self.get_session() as session:
            query = session.query(FraudAlert)
            if account_number:
                query = query.filter(FraudAlert.account_number == account_number)
            alerts = query.order_by(FraudAlert.detected_at.desc()).all()
            for a in alerts:
                session.expunge(a)
            return alerts

    def add_fraud_alert(self, alert: FraudAlert) -> FraudAlert:
        """Add a new fraud alert."""
        with self.get_session() as session:
            session.add(alert)
            session.flush()
            session.expunge(alert)
            logger.info(f"🚨 Fraud alert created: {alert.alert_id}")
            return alert

    # ─── STATISTICS ──────────────────────────────────────

    def get_account_summary(self, customer_id: str) -> dict:
        """Get a summary of customer's financial position."""
        with self.get_session() as session:
            accounts = session.query(Account).filter(
                Account.customer_id == customer_id
            ).all()

            total_balance = sum(a.balance for a in accounts)
            account_count = len(accounts)

            loans = session.query(Loan).filter(
                Loan.customer_id == customer_id
            ).all()

            active_loans = [l for l in loans if l.status in ("approved", "disbursed")]
            total_loan_outstanding = sum(
                (l.remaining_balance or 0) for l in active_loans
            )

            return {
                "customer_id": customer_id,
                "total_accounts": account_count,
                "total_balance": round(total_balance, 2),
                "active_loans": len(active_loans),
                "total_loan_outstanding": round(total_loan_outstanding, 2),
                "net_worth": round(total_balance - total_loan_outstanding, 2),
            }


# Singleton instance
db_manager = DatabaseManager()