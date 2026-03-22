"""
Generates realistic seed data for the AgentBanker database.
Run this once to populate the database with test data.
"""

import random
from datetime import datetime, date, timedelta
from database.models import (
    Customer, Account, Transaction, Loan, Complaint,
    KYCDocument, FraudAlert,
    AccountType, AccountStatus, TransactionType, TransactionStatus,
    LoanType, LoanStatus, ComplaintStatus, ComplaintCategory,
    KYCStatus, RiskLevel
)
from database.db_manager import db_manager
from utils.logger import get_logger
from utils.helper import generate_reference_id, calculate_emi

logger = get_logger("seed_data")

# ─── RAW DATA ────────────────────────────────────────────

FIRST_NAMES = [
    "James", "Mary", "Robert", "Patricia", "John",
    "Jennifer", "Michael", "Linda", "David", "Sarah",
    "William", "Jessica", "Richard", "Emily", "Joseph"
]

LAST_NAMES = [
    "Smith", "Johnson", "Williams", "Brown", "Jones",
    "Garcia", "Miller", "Davis", "Martinez", "Anderson",
    "Taylor", "Thomas", "Moore", "Jackson", "White"
]

CITIES = [
    ("New York", "NY", "10001"),
    ("Los Angeles", "CA", "90001"),
    ("Chicago", "IL", "60601"),
    ("Houston", "TX", "77001"),
    ("Phoenix", "AZ", "85001"),
    ("Philadelphia", "PA", "19101"),
    ("San Antonio", "TX", "78201"),
    ("San Diego", "CA", "92101"),
    ("Dallas", "TX", "75201"),
    ("Austin", "TX", "73301"),
]

MERCHANTS = {
    "food": [
        ("Starbucks Coffee", "New York"),
        ("McDonalds", "Los Angeles"),
        ("Chipotle", "Chicago"),
        ("Subway", "Houston"),
        ("Pizza Hut", "Phoenix"),
    ],
    "shopping": [
        ("Amazon.com", "Online"),
        ("Walmart", "Dallas"),
        ("Target", "San Diego"),
        ("Best Buy", "Austin"),
        ("Costco", "Philadelphia"),
    ],
    "transport": [
        ("Uber", "New York"),
        ("Shell Gas Station", "Houston"),
        ("Delta Airlines", "Atlanta"),
        ("Lyft", "San Francisco"),
        ("BP Fuel", "Chicago"),
    ],
    "utilities": [
        ("ConEdison Electric", "New York"),
        ("AT&T Phone", "Dallas"),
        ("Comcast Internet", "Philadelphia"),
        ("Water Authority", "Phoenix"),
        ("PG&E Gas", "San Francisco"),
    ],
    "entertainment": [
        ("Netflix", "Online"),
        ("Spotify", "Online"),
        ("AMC Theaters", "Los Angeles"),
        ("Steam Games", "Online"),
        ("HBO Max", "Online"),
    ],
    "healthcare": [
        ("CVS Pharmacy", "New York"),
        ("Walgreens", "Chicago"),
        ("City Hospital", "Houston"),
        ("Dental Care Plus", "Phoenix"),
        ("Vision Center", "Dallas"),
    ],
    "rent": [
        ("Apartment Rent", "New York"),
        ("Mortgage Payment", "Los Angeles"),
    ],
}


def generate_account_number() -> str:
    """Generate a realistic bank account number."""
    return f"ACC{random.randint(1000000000, 9999999999)}"


def generate_customer_id(index: int) -> str:
    """Generate customer ID."""
    return f"CUST{str(index).zfill(5)}"


def generate_loan_id(index: int) -> str:
    """Generate loan ID."""
    return f"LOAN{str(index).zfill(5)}"


def generate_complaint_id(index: int) -> str:
    """Generate complaint ID."""
    return f"CMP{str(index).zfill(5)}"


def generate_kyc_id(index: int) -> str:
    """Generate KYC document ID."""
    return f"KYC{str(index).zfill(5)}"


def generate_alert_id(index: int) -> str:
    """Generate fraud alert ID."""
    return f"FRD{str(index).zfill(5)}"


def seed_customers(count: int = 10) -> list[Customer]:
    """Create realistic customer records."""
    customers = []

    for i in range(1, count + 1):
        first = random.choice(FIRST_NAMES)
        last = random.choice(LAST_NAMES)
        city, state, zipcode = random.choice(CITIES)

        dob = date(
            random.randint(1960, 2000),
            random.randint(1, 12),
            random.randint(1, 28)
        )

        customer = Customer(
            customer_id=generate_customer_id(i),
            first_name=first,
            last_name=last,
            email=f"{first.lower()}.{last.lower()}{i}@email.com",
            phone=f"+1{random.randint(2000000000, 9999999999)}",
            date_of_birth=dob,
            address=f"{random.randint(100, 9999)} {random.choice(['Main', 'Oak', 'Pine', 'Elm', 'Cedar'])} St",
            city=city,
            state=state,
            zip_code=zipcode,
            credit_score=random.randint(550, 850),
            risk_level=random.choice([RiskLevel.LOW, RiskLevel.LOW, RiskLevel.MEDIUM, RiskLevel.HIGH]),
            is_active=True,
            created_at=datetime.utcnow() - timedelta(days=random.randint(30, 730)),
        )
        customers.append(customer)

    logger.info(f"Generated {len(customers)} customers")
    return customers


def seed_accounts(customers: list[Customer]) -> list[Account]:
    """Create 1-3 accounts per customer."""
    accounts = []

    for customer in customers:
        num_accounts = random.randint(1, 3)
        account_types = random.sample(
            [AccountType.SAVINGS, AccountType.CHECKING, AccountType.FIXED_DEPOSIT],
            min(num_accounts, 3)
        )

        for acc_type in account_types:
            if acc_type == AccountType.SAVINGS:
                balance = round(random.uniform(1000, 50000), 2)
                interest = 3.5
            elif acc_type == AccountType.CHECKING:
                balance = round(random.uniform(500, 20000), 2)
                interest = 0.5
            else:  # FIXED_DEPOSIT
                balance = round(random.uniform(5000, 100000), 2)
                interest = 6.5

            account = Account(
                account_number=generate_account_number(),
                customer_id=customer.customer_id,
                account_type=acc_type,
                balance=balance,
                currency="USD",
                status=AccountStatus.ACTIVE,
                daily_limit=5000.0 if acc_type != AccountType.FIXED_DEPOSIT else 0.0,
                monthly_limit=50000.0,
                interest_rate=interest,
                opened_date=date.today() - timedelta(days=random.randint(30, 500)),
            )
            accounts.append(account)

    logger.info(f"Generated {len(accounts)} accounts")
    return accounts


def seed_transactions(accounts: list[Account], count_per_account: int = 15) -> list[Transaction]:
    """Create realistic transaction history."""
    transactions = []
    txn_counter = 0

    for account in accounts:
        if account.account_type == AccountType.FIXED_DEPOSIT:
            continue  # FDs don't have frequent transactions

        for _ in range(random.randint(8, count_per_account)):
            txn_counter += 1
            days_ago = random.randint(0, 90)
            timestamp = datetime.utcnow() - timedelta(
                days=days_ago,
                hours=random.randint(0, 23),
                minutes=random.randint(0, 59)
            )

            # Pick transaction type and details
            is_debit = random.random() < 0.65  # 65% debits

            if is_debit:
                category = random.choice(list(MERCHANTS.keys()))
                merchant_name, location = random.choice(MERCHANTS[category])

                if category == "rent":
                    amount = round(random.uniform(800, 2500), 2)
                elif category == "food":
                    amount = round(random.uniform(5, 75), 2)
                elif category == "shopping":
                    amount = round(random.uniform(15, 500), 2)
                elif category == "transport":
                    amount = round(random.uniform(10, 300), 2)
                elif category == "utilities":
                    amount = round(random.uniform(30, 200), 2)
                elif category == "entertainment":
                    amount = round(random.uniform(5, 50), 2)
                elif category == "healthcare":
                    amount = round(random.uniform(20, 400), 2)
                else:
                    amount = round(random.uniform(10, 200), 2)

                txn_type = TransactionType.DEBIT
                desc = f"Payment to {merchant_name}"
                from_acc = account.account_number
                to_acc = None
            else:
                category = random.choice(["salary", "transfer", "refund"])
                amount = round(random.uniform(100, 5000), 2)

                if category == "salary":
                    amount = round(random.uniform(2000, 8000), 2)
                    desc = "Monthly Salary Deposit"
                    merchant_name = "Employer Inc."
                elif category == "refund":
                    amount = round(random.uniform(10, 200), 2)
                    desc = "Refund - Return"
                    merchant_name = random.choice(["Amazon.com", "Walmart", "Target"])
                else:
                    desc = "Incoming Transfer"
                    merchant_name = "Wire Transfer"

                txn_type = TransactionType.CREDIT
                location = "Online"
                from_acc = None
                to_acc = account.account_number

            # Randomly flag some transactions as suspicious
            is_flagged = random.random() < 0.05  # 5% flagged
            flag_reason = None
            status = TransactionStatus.SUCCESS

            if is_flagged:
                status = TransactionStatus.FLAGGED
                flag_reason = random.choice([
                    "Unusual transaction amount",
                    "Transaction from unusual location",
                    "Multiple rapid transactions detected",
                    "Transaction outside normal pattern",
                ])

            txn = Transaction(
                transaction_id=f"TXN{str(txn_counter).zfill(8)}",
                from_account=from_acc,
                to_account=to_acc,
                transaction_type=txn_type,
                amount=amount,
                currency="USD",
                description=desc,
                category=category,
                status=status,
                reference_id=generate_reference_id(),
                merchant_name=merchant_name,
                location=location,
                is_flagged=is_flagged,
                flag_reason=flag_reason,
                timestamp=timestamp,
            )
            transactions.append(txn)

    logger.info(f"Generated {len(transactions)} transactions")
    return transactions


def seed_loans(customers: list[Customer]) -> list[Loan]:
    """Create loan records for some customers."""
    loans = []
    loan_counter = 0

    for customer in customers:
        if random.random() < 0.4:  # 40% of customers have loans
            continue

        num_loans = random.randint(1, 2)
        for _ in range(num_loans):
            loan_counter += 1

            loan_type = random.choice(list(LoanType))

            if loan_type == LoanType.HOME:
                principal = round(random.uniform(100000, 500000), 2)
                rate = round(random.uniform(3.5, 7.5), 2)
                tenure = random.choice([120, 180, 240, 360])
            elif loan_type == LoanType.AUTO:
                principal = round(random.uniform(15000, 60000), 2)
                rate = round(random.uniform(4.0, 9.0), 2)
                tenure = random.choice([36, 48, 60, 72])
            elif loan_type == LoanType.PERSONAL:
                principal = round(random.uniform(5000, 50000), 2)
                rate = round(random.uniform(8.0, 18.0), 2)
                tenure = random.choice([12, 24, 36, 48])
            elif loan_type == LoanType.EDUCATION:
                principal = round(random.uniform(10000, 100000), 2)
                rate = round(random.uniform(4.0, 8.0), 2)
                tenure = random.choice([60, 84, 120])
            else:  # BUSINESS
                principal = round(random.uniform(25000, 200000), 2)
                rate = round(random.uniform(7.0, 15.0), 2)
                tenure = random.choice([24, 36, 48, 60])

            emi_info = calculate_emi(principal, rate, tenure)
            status = random.choice([
                LoanStatus.APPROVED, LoanStatus.DISBURSED,
                LoanStatus.DISBURSED, LoanStatus.PENDING
            ])

            amount_paid = 0.0
            if status in (LoanStatus.APPROVED, LoanStatus.DISBURSED):
                months_paid = random.randint(1, min(tenure // 2, 24))
                amount_paid = round(emi_info["emi"] * months_paid, 2)

            remaining = round(emi_info["total_payment"] - amount_paid, 2)

            applied = date.today() - timedelta(days=random.randint(60, 500))

            loan = Loan(
                loan_id=generate_loan_id(loan_counter),
                customer_id=customer.customer_id,
                loan_type=loan_type,
                principal_amount=principal,
                interest_rate=rate,
                tenure_months=tenure,
                emi_amount=emi_info["emi"],
                total_payable=emi_info["total_payment"],
                amount_paid=amount_paid,
                remaining_balance=remaining,
                status=status,
                purpose=f"{loan_type.value.title()} loan",
                applied_date=applied,
                approved_date=applied + timedelta(days=random.randint(3, 15)) if status != LoanStatus.PENDING else None,
                next_emi_date=date.today() + timedelta(days=random.randint(1, 30)) if status == LoanStatus.DISBURSED else None,
                missed_payments=random.choice([0, 0, 0, 0, 1, 2]),
            )
            loans.append(loan)

    logger.info(f"Generated {len(loans)} loans")
    return loans


def seed_complaints(customers: list[Customer]) -> list[Complaint]:
    """Create complaint records."""
    complaints = []
    cmp_counter = 0

    complaint_templates = [
        (ComplaintCategory.TRANSACTION, "Failed transaction not refunded",
         "I made a payment of $150 at Walmart but it failed. Amount was deducted but not refunded."),
        (ComplaintCategory.CARD, "Card declined at ATM",
         "My debit card was declined at the ATM even though I have sufficient balance."),
        (ComplaintCategory.ACCOUNT, "Unable to access online banking",
         "I cannot login to my online banking account. It shows error after entering credentials."),
        (ComplaintCategory.FRAUD, "Unauthorized transaction on my account",
         "I noticed a transaction of $500 that I did not make. Please investigate immediately."),
        (ComplaintCategory.LOAN, "EMI deduction issue",
         "Double EMI was deducted this month. Please reverse the extra payment."),
        (ComplaintCategory.SERVICE, "Long wait time at branch",
         "I waited over 2 hours at the downtown branch for a simple account update."),
        (ComplaintCategory.TRANSACTION, "International transfer stuck",
         "My wire transfer to UK has been pending for 5 days. Reference: WR-28374."),
        (ComplaintCategory.ACCOUNT, "Wrong interest rate applied",
         "My savings account shows 1.5% interest but I was promised 3.5% when I opened it."),
    ]

    for customer in customers:
        if random.random() < 0.5:  # 50% have complaints
            continue

        num_complaints = random.randint(1, 3)
        for _ in range(num_complaints):
            cmp_counter += 1
            cat, subject, desc = random.choice(complaint_templates)

            status = random.choice([
                ComplaintStatus.OPEN, ComplaintStatus.IN_PROGRESS,
                ComplaintStatus.RESOLVED, ComplaintStatus.CLOSED
            ])

            filed = datetime.utcnow() - timedelta(days=random.randint(1, 60))

            complaint = Complaint(
                complaint_id=generate_complaint_id(cmp_counter),
                customer_id=customer.customer_id,
                category=cat,
                subject=subject,
                description=desc,
                status=status,
                priority=random.choice(["low", "medium", "medium", "high"]),
                resolution="Issue has been resolved and refund processed." if status in (ComplaintStatus.RESOLVED, ComplaintStatus.CLOSED) else None,
                assigned_to=f"Agent-{random.randint(100, 999)}" if status != ComplaintStatus.OPEN else None,
                filed_date=filed,
                resolved_date=filed + timedelta(days=random.randint(1, 7)) if status in (ComplaintStatus.RESOLVED, ComplaintStatus.CLOSED) else None,
            )
            complaints.append(complaint)

    logger.info(f"Generated {len(complaints)} complaints")
    return complaints


def seed_kyc_documents(customers: list[Customer]) -> list[KYCDocument]:
    """Create KYC document records."""
    kyc_docs = []
    kyc_counter = 0

    doc_types = [
        ("passport", "P"),
        ("drivers_license", "DL"),
        ("ssn", "SSN"),
        ("utility_bill", "UTL"),
    ]

    for customer in customers:
        num_docs = random.randint(2, 4)
        selected_docs = random.sample(doc_types, min(num_docs, len(doc_types)))

        for doc_type, prefix in selected_docs:
            kyc_counter += 1
            issued = date.today() - timedelta(days=random.randint(100, 1500))

            status = random.choice([
                KYCStatus.VERIFIED, KYCStatus.VERIFIED,
                KYCStatus.VERIFIED, KYCStatus.PENDING
            ])

            doc = KYCDocument(
                document_id=generate_kyc_id(kyc_counter),
                customer_id=customer.customer_id,
                document_type=doc_type,
                document_number=f"{prefix}-{random.randint(100000, 999999)}",
                issued_date=issued,
                expiry_date=issued + timedelta(days=365 * 5) if doc_type != "ssn" else None,
                status=status,
                verification_notes="Document verified successfully" if status == KYCStatus.VERIFIED else None,
                verified_by=f"Verifier-{random.randint(1, 50)}" if status == KYCStatus.VERIFIED else None,
                verified_at=datetime.utcnow() - timedelta(days=random.randint(1, 90)) if status == KYCStatus.VERIFIED else None,
            )
            kyc_docs.append(doc)

    logger.info(f"Generated {len(kyc_docs)} KYC documents")
    return kyc_docs


def seed_fraud_alerts(transactions: list[Transaction], accounts: list[Account]) -> list[FraudAlert]:
    """Create fraud alerts from flagged transactions + some extras."""
    alerts = []
    alert_counter = 0

    flagged_txns = [t for t in transactions if t.is_flagged]
    for txn in flagged_txns:
        alert_counter += 1
        alert = FraudAlert(
            alert_id=generate_alert_id(alert_counter),
            transaction_id=txn.transaction_id,
            account_number=txn.from_account or txn.to_account,
            alert_type=random.choice([
                "unusual_amount", "unusual_location",
                "rapid_transactions", "pattern_mismatch"
            ]),
            risk_score=round(random.uniform(0.5, 1.0), 2),
            description=txn.flag_reason or "Suspicious activity detected",
            is_resolved=random.choice([True, False]),
            resolution_notes="Verified by customer - legitimate transaction" if random.random() > 0.5 else None,
            detected_at=txn.timestamp,
        )
        alerts.append(alert)

    # Add a few account-level alerts (no specific transaction)
    for _ in range(3):
        alert_counter += 1
        acc = random.choice(accounts)
        alert = FraudAlert(
            alert_id=generate_alert_id(alert_counter),
            transaction_id=None,
            account_number=acc.account_number,
            alert_type="login_anomaly",
            risk_score=round(random.uniform(0.3, 0.8), 2),
            description="Multiple failed login attempts from unknown IP address",
            is_resolved=False,
            detected_at=datetime.utcnow() - timedelta(days=random.randint(1, 10)),
        )
        alerts.append(alert)

    logger.info(f"Generated {len(alerts)} fraud alerts")
    return alerts


def seed_database():
    """Main function to seed the entire database."""
    logger.info("🌱 Starting database seeding...")

    # Create tables
    db_manager.create_tables()

    # Generate data
    customers = seed_customers(10)
    accounts = seed_accounts(customers)
    transactions = seed_transactions(accounts, count_per_account=15)
    loans = seed_loans(customers)
    complaints = seed_complaints(customers)
    kyc_docs = seed_kyc_documents(customers)
    fraud_alerts = seed_fraud_alerts(transactions, accounts)

    # Insert into database
    with db_manager.get_session() as session:
        session.add_all(customers)
        session.flush()

        session.add_all(accounts)
        session.flush()

        session.add_all(transactions)
        session.flush()

        session.add_all(loans)
        session.flush()

        session.add_all(complaints)
        session.flush()

        session.add_all(kyc_docs)
        session.flush()

        session.add_all(fraud_alerts)
        session.flush()

    # Print summary
    from rich.console import Console
    from rich.table import Table

    console = Console()
    table = Table(title="🌱 Seed Data Summary")
    table.add_column("Entity", style="cyan")
    table.add_column("Count", style="green", justify="right")

    table.add_row("Customers", str(len(customers)))
    table.add_row("Accounts", str(len(accounts)))
    table.add_row("Transactions", str(len(transactions)))
    table.add_row("Loans", str(len(loans)))
    table.add_row("Complaints", str(len(complaints)))
    table.add_row("KYC Documents", str(len(kyc_docs)))
    table.add_row("Fraud Alerts", str(len(fraud_alerts)))

    console.print(table)
    logger.info("✅ Database seeding complete!")


if __name__ == "__main__":
    seed_database()