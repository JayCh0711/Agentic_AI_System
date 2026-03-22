"""
Test script for all banking tools.
Run: python -m tests.test_tools
"""

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
import json

console = Console()


def pretty_print(title: str, data: dict):
    """Pretty print a dict result."""
    formatted = json.dumps(data, indent=2, default=str)
    console.print(Panel(formatted, title=title, border_style="green"))


def test_account_tools():
    """Test account-related tools."""
    console.print("\n[bold cyan]═══ TEST: Account Tools ═══[/bold cyan]")

    from tools.account_tools import (
        get_customer_profile, get_account_balance,
        get_all_accounts, get_account_summary,
        check_account_status, search_customer
    )
    from database.db_manager import db_manager

    # Get a real customer
    customers = db_manager.get_all_customers()
    if not customers:
        console.print("[red]No customers found. Run 'python main.py seed' first.[/red]")
        return False

    cust = customers[0]
    cid = cust.customer_id

    # Test 1: Customer Profile
    result = get_customer_profile(cid)
    pretty_print(f"👤 Customer Profile: {cid}", result)

    # Test 2: All Accounts
    result = get_all_accounts(cid)
    pretty_print(f"🏦 All Accounts: {cid}", result)

    # Test 3: Account Balance
    accounts = db_manager.get_customer_accounts(cid)
    if accounts:
        acc_num = accounts[0].account_number
        result = get_account_balance(acc_num)
        pretty_print(f"💰 Balance: {acc_num}", result)

        # Test 4: Account Status
        result = check_account_status(acc_num)
        pretty_print(f"📋 Account Status: {acc_num}", result)

    # Test 5: Account Summary
    result = get_account_summary(cid)
    pretty_print(f"📊 Account Summary: {cid}", result)

    # Test 6: Search Customer
    result = search_customer(cust.first_name)
    pretty_print(f"🔍 Search: '{cust.first_name}'", result)

    return True


def test_transaction_tools():
    """Test transaction-related tools."""
    console.print("\n[bold cyan]═══ TEST: Transaction Tools ═══[/bold cyan]")

    from tools.transaction_tools import (
        get_transaction_history, search_transaction,
        get_spending_analysis, get_income_analysis, get_cash_flow
    )
    from database.db_manager import db_manager

    customers = db_manager.get_all_customers()
    accounts = db_manager.get_customer_accounts(customers[0].customer_id)

    if not accounts:
        console.print("[red]No accounts found.[/red]")
        return False

    acc_num = accounts[0].account_number

    # Test 1: Transaction History
    result = get_transaction_history(acc_num, limit=5)
    pretty_print(f"📜 Transaction History (last 5)", result)

    # Test 2: Search Transaction
    txns = db_manager.get_transactions(acc_num, limit=1)
    if txns:
        result = search_transaction(txns[0].transaction_id)
        pretty_print(f"🔍 Transaction Details", result)

    # Test 3: Spending Analysis
    result = get_spending_analysis(acc_num, "last 90 days")
    pretty_print(f"📊 Spending Analysis (90 days)", result)

    # Test 4: Income Analysis
    result = get_income_analysis(acc_num, "last 90 days")
    pretty_print(f"💵 Income Analysis (90 days)", result)

    # Test 5: Cash Flow
    result = get_cash_flow(acc_num, "last 90 days")
    pretty_print(f"💸 Cash Flow", result)

    return True


def test_loan_tools():
    """Test loan-related tools."""
    console.print("\n[bold cyan]═══ TEST: Loan Tools ═══[/bold cyan]")

    from tools.loan_tools import (
        calculate_loan_emi, check_loan_eligibility,
        get_loan_status, compare_loan_options
    )
    from database.db_manager import db_manager

    customers = db_manager.get_all_customers()
    cid = customers[0].customer_id

    # Test 1: EMI Calculator
    result = calculate_loan_emi(50000, 10.5, 36)
    pretty_print("🧮 EMI Calculation ($50K, 10.5%, 36 months)", result)

    # Test 2: Loan Eligibility
    result = check_loan_eligibility(cid, "personal", 25000)
    pretty_print(f"✅ Loan Eligibility: {cid}", result)

    # Test 3: Loan Status
    result = get_loan_status(cid)
    pretty_print(f"📋 Loan Status: {cid}", result)

    # Test 4: Compare Options
    result = compare_loan_options(30000, "personal")
    pretty_print("📊 Loan Options Comparison ($30K Personal)", result)

    return True


def test_fraud_tools():
    """Test fraud detection tools."""
    console.print("\n[bold cyan]═══ TEST: Fraud Detection Tools ═══[/bold cyan]")

    from tools.fraud_tools import (
        check_transaction_risk, analyze_account_fraud_risk,
        get_flagged_transactions, get_fraud_alerts
    )
    from database.db_manager import db_manager

    customers = db_manager.get_all_customers()
    accounts = db_manager.get_customer_accounts(customers[0].customer_id)

    if not accounts:
        return False

    acc_num = accounts[0].account_number

    # Test 1: Account Fraud Risk
    result = analyze_account_fraud_risk(acc_num)
    pretty_print(f"🔍 Account Fraud Risk Analysis", result)

    # Test 2: Flagged Transactions
    result = get_flagged_transactions(acc_num)
    pretty_print(f"🚩 Flagged Transactions", result)

    # Test 3: Transaction Risk
    txns = db_manager.get_transactions(acc_num, limit=1)
    if txns:
        result = check_transaction_risk(txns[0].transaction_id)
        pretty_print(f"⚠️ Transaction Risk Check", result)

    # Test 4: Fraud Alerts
    result = get_fraud_alerts(acc_num)
    pretty_print(f"🚨 Fraud Alerts", result)

    return True


def test_kyc_tools():
    """Test KYC tools."""
    console.print("\n[bold cyan]═══ TEST: KYC Tools ═══[/bold cyan]")

    from tools.kyc_tools import get_kyc_status, get_kyc_requirements
    from database.db_manager import db_manager

    customers = db_manager.get_all_customers()
    cid = customers[0].customer_id

    # Test 1: KYC Status
    result = get_kyc_status(cid)
    pretty_print(f"📄 KYC Status: {cid}", result)

    # Test 2: KYC Requirements
    result = get_kyc_requirements(cid)
    pretty_print(f"📋 KYC Requirements: {cid}", result)

    return True


def run_all_tests():
    """Run all tool tests."""
    console.print(Panel(
        "[bold]AgentBanker — Tools Test Suite[/bold]\n"
        "Testing all banking tools against seed data",
        title="🧪 Tools Tests",
        border_style="blue",
    ))

    results = {}

    try:
        results["Account Tools"] = test_account_tools()
    except Exception as e:
        console.print(f"[red]Account tools failed: {e}[/red]")
        results["Account Tools"] = False

    try:
        results["Transaction Tools"] = test_transaction_tools()
    except Exception as e:
        console.print(f"[red]Transaction tools failed: {e}[/red]")
        results["Transaction Tools"] = False

    try:
        results["Loan Tools"] = test_loan_tools()
    except Exception as e:
        console.print(f"[red]Loan tools failed: {e}[/red]")
        results["Loan Tools"] = False

    try:
        results["Fraud Tools"] = test_fraud_tools()
    except Exception as e:
        console.print(f"[red]Fraud tools failed: {e}[/red]")
        results["Fraud Tools"] = False

    try:
        results["KYC Tools"] = test_kyc_tools()
    except Exception as e:
        console.print(f"[red]KYC tools failed: {e}[/red]")
        results["KYC Tools"] = False

    # Summary
    console.print("\n")
    table = Table(title="📋 Tools Test Results")
    table.add_column("Tool Category", style="cyan")
    table.add_column("Status", style="green")

    for name, passed in results.items():
        table.add_row(name, "✅ PASSED" if passed else "❌ FAILED")

    console.print(table)


if __name__ == "__main__":
    run_all_tests()