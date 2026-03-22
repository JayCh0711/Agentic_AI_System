"""
AgentBanker - Multi-Agent AI Banking System
Entry point for the application.

Commands:
    verify      - Check all dependencies and configuration
    seed        - Create database and populate with test data
    build-rag   - Build RAG knowledge base index (ChromaDB)
    test-db     - Test database CRUD operations
    test-tools  - Test all banking tools
    test-models - Test TinyLlama + Sentiment + NER + Embeddings
    test-rag    - Test RAG document loading and search
    test-agents - Test LangGraph routing and agent pipeline
    chat        - Interactive terminal chat
    ui          - Launch Streamlit web interface
    all         - Run all setup and tests in sequence
    help        - Show detailed help
"""

import sys
import os
from config.settings import settings, print_config
from utils.logger import get_logger

logger = get_logger("main")


# ─── SETUP & VERIFICATION ────────────────────────────────

def verify_setup():
    """Verify all components are properly configured."""
    logger.info("🏦 Starting AgentBanker Setup Verification...")
    print_config()

    py_version = sys.version_info
    logger.info(f"Python Version: {py_version.major}.{py_version.minor}.{py_version.micro}")

    checks = {}

    try:
        import langchain
        checks["LangChain"] = f"✅ v{langchain.__version__}"
    except ImportError:
        checks["LangChain"] = "❌ Not installed"

    try:
        import langgraph
        checks["LangGraph"] = f"✅ v{langgraph.__version__}"
    except ImportError:
        checks["LangGraph"] = "❌ Not installed"

    try:
        import transformers
        checks["Transformers"] = f"✅ v{transformers.__version__}"
    except ImportError:
        checks["Transformers"] = "❌ Not installed"

    try:
        import langchain_huggingface
        checks["LangChain-HF"] = "✅ Installed"
    except ImportError:
        checks["LangChain-HF"] = "❌ Not installed"

    try:
        import chromadb
        checks["ChromaDB"] = f"✅ v{chromadb.__version__}"
    except ImportError:
        checks["ChromaDB"] = "❌ Not installed"

    try:
        import streamlit
        checks["Streamlit"] = f"✅ v{streamlit.__version__}"
    except ImportError:
        checks["Streamlit"] = "❌ Not installed"

    try:
        import sqlalchemy
        checks["SQLAlchemy"] = f"✅ v{sqlalchemy.__version__}"
    except ImportError:
        checks["SQLAlchemy"] = "❌ Not installed"

    try:
        import torch
        checks["PyTorch"] = f"✅ v{torch.__version__}"
    except ImportError:
        checks["PyTorch"] = "❌ Not installed"

    try:
        import sentence_transformers
        checks["SentenceTransformers"] = "✅ Installed"
    except ImportError:
        checks["SentenceTransformers"] = "❌ Not installed"

    try:
        import accelerate
        checks["Accelerate"] = f"✅ v{accelerate.__version__}"
    except ImportError:
        checks["Accelerate"] = "❌ Not installed"

    from rich.console import Console
    from rich.table import Table

    console = Console()
    table = Table(title="📦 Dependency Status")
    table.add_column("Package", style="cyan")
    table.add_column("Status", style="green")
    for pkg, status in checks.items():
        table.add_row(pkg, status)
    console.print(table)

    logger.info(f"LLM Model: {settings.llm.model_name} (HuggingFace Direct)")
    logger.info("🏦 Setup Verification Complete!")


# ─── DATABASE ─────────────────────────────────────────────

def init_database():
    """Initialize database with seed data."""
    from database.seed_data import seed_database
    seed_database()


def test_database():
    """Quick test to verify database operations."""
    from database.db_manager import db_manager
    from rich.console import Console
    from rich.table import Table

    console = Console()
    logger.info("🧪 Testing database operations...")

    # Test: Get all customers
    customers = db_manager.get_all_customers()
    if not customers:
        logger.error("❌ No customers found! Run 'python main.py seed' first.")
        return

    logger.info(f"Found {len(customers)} customers")

    # Test: Get first customer details
    customer = customers[0]
    logger.info(f"Testing with: {customer.full_name} ({customer.customer_id})")

    # Test: Get accounts
    accounts = db_manager.get_customer_accounts(customer.customer_id)
    logger.info(f"  Accounts: {len(accounts)}")

    # Test: Get transactions
    if accounts:
        txns = db_manager.get_transactions(accounts[0].account_number, limit=5)
        logger.info(f"  Transactions (first account): {len(txns)}")

    # Test: Get loans
    loans = db_manager.get_customer_loans(customer.customer_id)
    logger.info(f"  Loans: {len(loans)}")

    # Test: Get complaints
    complaints = db_manager.get_customer_complaints(customer.customer_id)
    logger.info(f"  Complaints: {len(complaints)}")

    # Test: Get KYC documents
    kyc_docs = db_manager.get_customer_kyc(customer.customer_id)
    logger.info(f"  KYC Documents: {len(kyc_docs)}")

    # Test: Get fraud alerts
    if accounts:
        alerts = db_manager.get_fraud_alerts(accounts[0].account_number)
        logger.info(f"  Fraud Alerts: {len(alerts)}")

    # Test: Account summary
    summary = db_manager.get_account_summary(customer.customer_id)

    table = Table(title=f"📊 Account Summary - {customer.full_name}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green", justify="right")
    for key, value in summary.items():
        if isinstance(value, float):
            table.add_row(key, f"${value:,.2f}")
        else:
            table.add_row(key, str(value))
    console.print(table)

    # Show sample customers
    cust_table = Table(title="👥 Sample Customers")
    cust_table.add_column("ID", style="cyan")
    cust_table.add_column("Name", style="green")
    cust_table.add_column("Email", style="yellow")
    cust_table.add_column("Credit Score", justify="right")
    cust_table.add_column("Risk", style="red")

    for c in customers[:5]:
        cust_table.add_row(
            c.customer_id,
            c.full_name,
            c.email,
            str(c.credit_score),
            c.risk_level.value if c.risk_level else "N/A"
        )
    console.print(cust_table)

    # Show sample accounts
    if accounts:
        acc_table = Table(title="🏦 Sample Accounts")
        acc_table.add_column("Account #", style="cyan")
        acc_table.add_column("Type", style="green")
        acc_table.add_column("Balance", style="yellow", justify="right")
        acc_table.add_column("Status", style="white")

        for a in accounts:
            acc_table.add_row(
                a.account_number,
                a.account_type.value,
                f"${a.balance:,.2f}",
                a.status.value
            )
        console.print(acc_table)

    logger.info("✅ Database tests passed!")


# ─── RAG ──────────────────────────────────────────────────

def init_rag():
    """Build RAG knowledge base index."""
    from rag.vector_store import vector_store
    from rag.document_loader import document_loader
    from rich.console import Console

    console = Console()

    # Show document stats
    stats = document_loader.get_document_stats()
    console.print(f"[cyan]Knowledge base files: {stats.get('total_files', 0)}[/cyan]")

    if stats.get("files"):
        for f in stats["files"]:
            console.print(f"  📄 {f['name']} ({f['size_kb']} KB)")

    # Build index
    result = vector_store.build_index(force_rebuild=True)

    if result.get("status") == "built":
        console.print(f"[green]✅ RAG Index built: {result.get('total_chunks', 0)} chunks indexed[/green]")
        console.print(f"[green]   Sources: {result.get('sources', [])}[/green]")
    else:
        console.print(f"[yellow]RAG Index: {result}[/yellow]")


# ─── TEST FUNCTIONS ───────────────────────────────────────

def test_models():
    """Test LLM and HuggingFace models."""
    from tests.test_models import run_all_tests
    run_all_tests()


def test_tools():
    """Test all banking tools."""
    from tests.test_tools import run_all_tests
    run_all_tests()


def test_rag():
    """Test RAG knowledge base system."""
    from tests.test_rag import run_all_tests
    run_all_tests()


def test_agents():
    """Test LangGraph agents and routing."""
    from tests.test_agents import run_all_tests
    run_all_tests()


# ─── INTERACTIVE MODES ───────────────────────────────────

def run_chat():
    """Run interactive chat with the banking agent system in terminal."""
    from tests.test_agents import test_interactive
    test_interactive()


def run_ui():
    """Launch Streamlit web interface."""
    import subprocess

    ui_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "ui",
        "streamlit_app.py"
    )

    if not os.path.exists(ui_path):
        logger.error(f"❌ UI file not found: {ui_path}")
        return

    logger.info("🌐 Launching Streamlit UI...")
    logger.info("   Open browser at: http://localhost:8501")

    subprocess.run([
        sys.executable, "-m", "streamlit", "run", ui_path,
        "--server.port", "8501",
        "--browser.gatherUsageStats", "false",
    ])


# ─── HELP ─────────────────────────────────────────────────

def show_help():
    """Show detailed help information."""
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel

    console = Console()

    console.print(Panel(
        "[bold white]AgentBanker — Multi-Agent AI Banking System[/bold white]\n\n"
        "A complex agentic AI project using LangGraph, TinyLlama,\n"
        "HuggingFace models, ChromaDB RAG, and SQLite.\n\n"
        "[bold]5 Specialized Agents:[/bold]\n"
        "  👤 Customer Service  — Account queries, complaints\n"
        "  🔍 Fraud Detection   — Suspicious activity, alerts\n"
        "  🏦 Loan Officer      — Loans, EMI, eligibility\n"
        "  💰 Financial Advisor — Spending analysis, tips\n"
        "  📄 KYC Verification  — Document status\n\n"
        "[bold]Features:[/bold]\n"
        "  📚 RAG Knowledge Base with 6 policy documents\n"
        "  🎨 Streamlit Web UI with dashboards\n"
        "  🧠 Sentiment Analysis & Named Entity Recognition\n"
        "  🔀 LangGraph multi-agent state machine\n"
        "  💾 SQLite database with realistic seed data\n\n"
        "[dim]No Ollama | No API Keys | 100% Local | 6GB RAM[/dim]",
        title="🏦 AgentBanker",
        border_style="blue",
    ))

    table = Table(title="📋 Available Commands")
    table.add_column("Command", style="cyan", min_width=15)
    table.add_column("Description", style="white")

    table.add_row("verify", "Check all dependencies and configuration")
    table.add_row("seed", "Create database and populate with test data")
    table.add_row("build-rag", "Build RAG knowledge base index (ChromaDB)")
    table.add_row("test-db", "Test database CRUD operations")
    table.add_row("test-tools", "Test all banking tools (account, txn, loan, fraud, kyc)")
    table.add_row("test-models", "Test TinyLlama + Sentiment + NER + Embeddings")
    table.add_row("test-rag", "Test RAG document loading and semantic search")
    table.add_row("test-agents", "Test LangGraph routing and agent pipeline")
    table.add_row("chat", "💬 Interactive terminal chat with banking agents")
    table.add_row("ui", "🌐 Launch Streamlit web interface")
    table.add_row("all", "Run all setup and tests in sequence")
    table.add_row("help", "Show this help message")

    console.print(table)

    console.print("\n[bold]Quick Start:[/bold]")
    console.print("  1. [cyan]pip install -r requirements.txt[/cyan]")
    console.print("  2. [cyan]python main.py seed[/cyan]       — Create database")
    console.print("  3. [cyan]python main.py build-rag[/cyan]  — Index knowledge base")
    console.print("  4. [cyan]python main.py chat[/cyan]       — Terminal chat")
    console.print("  5. [cyan]python main.py ui[/cyan]         — Web UI")
    console.print()

    console.print("[bold]Test Commands:[/bold]")
    console.print("  [cyan]python main.py test-db[/cyan]       — Verify database")
    console.print("  [cyan]python main.py test-tools[/cyan]    — Verify tools")
    console.print("  [cyan]python main.py test-rag[/cyan]      — Verify RAG")
    console.print("  [cyan]python main.py test-models[/cyan]   — Verify AI models")
    console.print("  [cyan]python main.py test-agents[/cyan]   — Verify agents")
    console.print("  [cyan]python main.py all[/cyan]           — Run everything")
    console.print()


# ─── MAIN ENTRY POINT ────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="🏦 AgentBanker — Multi-Agent AI Banking System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py verify         Check dependencies
  python main.py seed           Populate database
  python main.py build-rag      Build knowledge base index
  python main.py test-db        Test database
  python main.py test-tools     Test banking tools
  python main.py test-models    Test AI models (downloads ~2GB first time)
  python main.py test-rag       Test RAG system
  python main.py test-agents    Test LangGraph agents
  python main.py chat           Interactive terminal chat
  python main.py ui             Launch Streamlit web UI
  python main.py all            Run all setup and tests
  python main.py help           Show detailed help

Quick Start:
  python main.py seed && python main.py build-rag && python main.py ui
        """
    )

    parser.add_argument(
        "command",
        nargs="?",
        default="help",
        choices=[
            "verify", "seed", "build-rag",
            "test-db", "test-models", "test-tools", "test-rag", "test-agents",
            "chat", "ui",
            "all", "help"
        ],
        help="Command to run"
    )

    args = parser.parse_args()

    if args.command == "verify":
        verify_setup()

    elif args.command == "seed":
        init_database()

    elif args.command == "build-rag":
        init_rag()

    elif args.command == "test-db":
        test_database()

    elif args.command == "test-models":
        test_models()

    elif args.command == "test-tools":
        test_tools()

    elif args.command == "test-rag":
        test_rag()

    elif args.command == "test-agents":
        test_agents()

    elif args.command == "chat":
        run_chat()

    elif args.command == "ui":
        run_ui()

    elif args.command == "all":
        verify_setup()
        print("\n" + "=" * 60 + "\n")

        init_database()
        print("\n" + "=" * 60 + "\n")

        init_rag()
        print("\n" + "=" * 60 + "\n")

        test_database()
        print("\n" + "=" * 60 + "\n")

        test_tools()
        print("\n" + "=" * 60 + "\n")

        test_rag()
        print("\n" + "=" * 60 + "\n")

        test_agents()

        print("\n" + "=" * 60)
        print("🏦 All tests complete! Run 'python main.py ui' to launch web UI.")
        print("=" * 60 + "\n")

    elif args.command == "help":
        show_help()