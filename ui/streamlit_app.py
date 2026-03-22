"""
AgentBanker Streamlit Application — Main UI.
Run: streamlit run ui/streamlit_app.py

Fixed:
- Model caching with @st.cache_resource (no reload on rerun)
- use_container_width deprecation fix
- Windows Unicode logging fix
"""

import sys
import os
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Fix Windows Unicode BEFORE any other imports
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import streamlit as st

# Must be first Streamlit command
st.set_page_config(
    page_title="AgentBanker - AI Banking System",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

from ui.components import (
    render_header, render_customer_selector,
    render_chat_message, render_account_card,
    render_sidebar_stats, render_agent_info,
    render_risk_badge
)


# ─── CACHED RESOURCE LOADERS ─────────────────────────────
# These run ONCE and persist across reruns

@st.cache_resource(show_spinner="Loading AI Banking System...")
def load_banking_system():
    """Load banking system ONCE, cache across all reruns."""
    from agents.graph import BankingAgentSystem
    system = BankingAgentSystem()

    # Initialize RAG
    from rag.vector_store import vector_store
    stats = vector_store.get_stats()
    if stats.get("total_documents", 0) == 0:
        system.initialize_rag()

    return system


@st.cache_resource(show_spinner="Loading database...")
def load_db_manager():
    """Load database manager ONCE."""
    from database.db_manager import db_manager
    return db_manager


# ─── SESSION STATE INITIALIZATION ────────────────────────

def init_session_state():
    """Initialize all session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "customer_id" not in st.session_state:
        st.session_state.customer_id = None

    if "processing" not in st.session_state:
        st.session_state.processing = False


# ─── PAGE: CHAT ──────────────────────────────────────────

def render_chat_page():
    """Render the main chat interface."""
    st.markdown("### 💬 Chat with Banking Agent")

    # Display chat history
    chat_container = st.container()

    with chat_container:
        if not st.session_state.messages:
            st.info(
                "👋 Welcome! I'm your AI banking assistant. "
                "Ask me about your accounts, transactions, loans, or any banking query!"
            )

        for msg in st.session_state.messages:
            render_chat_message(
                role=msg["role"],
                content=msg["content"],
                agent_name=msg.get("agent", ""),
                metadata=msg.get("metadata", {}),
            )

    # Chat input using st.chat_input (better than text_input for chat)
    user_input = st.chat_input(
        placeholder="Ask about balance, loans, spending, fraud, KYC...",
        key="chat_input",
    )

    # Process message
    if user_input and user_input.strip():
        process_chat_message(user_input.strip())


def process_chat_message(user_query: str):
    """Process a user message through the agent system."""
    customer_id = st.session_state.customer_id

    if not customer_id:
        st.warning("Please select a customer from the sidebar first.")
        return

    # Add user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_query,
    })

    start_time = time.time()

    # Check if fast mode
    if st.session_state.get("fast_mode", True):
        # FAST MODE — tools only, no LLM, instant response
        response_text = generate_fallback_response(user_query, customer_id, {})

        # Detect route for display
        route = detect_simple_route(user_query)
        agent_name = {
            "customer_service": "Customer Service Agent",
            "fraud_detection": "Fraud Detection Agent",
            "loan_officer": "Loan Officer Agent",
            "financial_advisor": "Financial Advisor Agent",
            "kyc": "KYC Verification Agent",
        }.get(route, "Assistant")

        elapsed = time.time() - start_time

        st.session_state.messages.append({
            "role": "assistant",
            "content": response_text,
            "agent": agent_name,
            "metadata": {
                "route": route,
                "confidence": 1.0,
                "time": elapsed,
                "mode": "fast",
            },
        })

    else:
        # LLM MODE — full agent pipeline (slow on CPU)
        progress_placeholder = st.empty()
        progress_placeholder.info(
            "Agent is thinking... This may take 1-3 minutes on CPU."
        )

        banking_system = load_banking_system()
        banking_system.set_customer(customer_id)

        try:
            result = banking_system.chat(user_query)
            elapsed = time.time() - start_time
            progress_placeholder.empty()

            response_text = result.get("response", "")

            if not response_text or len(response_text.strip()) < 10:
                response_text = generate_fallback_response(
                    user_query, customer_id, result
                )

            st.session_state.messages.append({
                "role": "assistant",
                "content": response_text,
                "agent": result.get("agent", "Assistant"),
                "metadata": {
                    "route": result.get("route", ""),
                    "confidence": result.get("confidence", 0),
                    "time": elapsed,
                    "mode": "llm",
                },
            })

        except Exception as e:
            elapsed = time.time() - start_time
            progress_placeholder.empty()

            fallback_text = generate_fallback_response(
                user_query, customer_id, {}
            )
            st.session_state.messages.append({
                "role": "assistant",
                "content": fallback_text,
                "agent": "System (Fallback)",
                "metadata": {"route": "fallback", "time": elapsed},
            })

    st.rerun()


def detect_simple_route(query: str) -> str:
    """Simple keyword-based routing for fast mode."""
    q = query.lower()

    if any(kw in q for kw in ["fraud", "suspicious", "stolen", "unauthorized", "security", "hack"]):
        return "fraud_detection"
    elif any(kw in q for kw in ["loan", "emi", "borrow", "mortgage", "eligib"]):
        return "loan_officer"
    elif any(kw in q for kw in ["spend", "budget", "save", "advice", "tip", "invest", "expense"]):
        return "financial_advisor"
    elif any(kw in q for kw in ["kyc", "document", "verification", "verify", "passport", "license"]):
        return "kyc"
    else:
        return "customer_service"

def generate_fallback_response(query: str, customer_id: str, result: dict) -> str:
    """
    Generate a response using ONLY tool data (no LLM).
    Used when LLM fails or returns empty response.
    This is instant — no model needed.
    """
    query_lower = query.lower()
    route = result.get("route", "customer_service")

    try:
        from tools.account_tools import get_customer_profile, get_all_accounts, get_account_summary
        from tools.transaction_tools import get_transaction_history
        from tools.loan_tools import get_loan_status, calculate_loan_emi
        from tools.fraud_tools import analyze_account_fraud_risk
        from tools.kyc_tools import get_kyc_status

        profile = get_customer_profile(customer_id)
        name = profile.get("name", "Customer")

        # Balance query
        if any(kw in query_lower for kw in ["balance", "how much", "money", "account"]):
            accounts = get_all_accounts(customer_id)
            if "accounts" in accounts:
                lines = [f"Hello {name}! Here are your account balances:\n"]
                for acc in accounts["accounts"]:
                    lines.append(
                        f"- {acc['type'].replace('_',' ').title()} "
                        f"({acc['account_number']}): {acc['balance_formatted']} "
                        f"[{acc['status'].upper()}]"
                    )
                lines.append(f"\nTotal Balance: {accounts['total_balance_formatted']}")
                return "\n".join(lines)

        # Transaction query
        elif any(kw in query_lower for kw in ["transaction", "history", "recent", "payment"]):
            from database.db_manager import db_manager
            accs = db_manager.get_customer_accounts(customer_id)
            if accs:
                txns = get_transaction_history(accs[0].account_number, limit=5)
                if txns.get("transactions"):
                    lines = [f"Hello {name}! Here are your recent transactions:\n"]
                    for t in txns["transactions"]:
                        sign = "+" if t["type"] == "credit" else "-"
                        lines.append(
                            f"- {sign}{t['amount_formatted']} | {t['description']} "
                            f"| {t['date']} | {t['category']}"
                        )
                    return "\n".join(lines)

        # Loan query
        elif any(kw in query_lower for kw in ["loan", "emi", "borrow", "eligible"]):
            loan_data = get_loan_status(customer_id)
            lines = [f"Hello {name}! Here is your loan information:\n"]
            lines.append(f"Credit Score: {profile.get('credit_score', 'N/A')}")

            if loan_data.get("loans"):
                for l in loan_data["loans"]:
                    lines.append(
                        f"- {l['type'].title()} Loan: {l['principal']} | "
                        f"EMI: {l['emi']} | Remaining: {l['remaining']} | "
                        f"Status: {l['status'].upper()}"
                    )
            else:
                lines.append("You have no existing loans.")

            lines.append(f"\nFor a new personal loan of $25,000:")
            emi = calculate_loan_emi(25000, 12.0, 36)
            lines.append(f"- Monthly EMI: {emi.get('monthly_emi', 'N/A')}")
            lines.append(f"- Total Payment: {emi.get('total_payment', 'N/A')}")
            return "\n".join(lines)

        # Fraud query
        elif any(kw in query_lower for kw in ["fraud", "suspicious", "stolen", "unauthorized", "security"]):
            from database.db_manager import db_manager
            accs = db_manager.get_customer_accounts(customer_id)
            lines = [f"Hello {name}! Security analysis for your accounts:\n"]

            for acc in accs[:2]:
                risk = analyze_account_fraud_risk(acc.account_number)
                lines.append(
                    f"- Account {acc.account_number}: "
                    f"Risk Level: {risk.get('risk_level', 'LOW')} | "
                    f"Score: {risk.get('risk_score', 0)}"
                )

            lines.append("\nIf you suspect fraud, call 1-800-BANK-SAFE immediately.")
            lines.append("You can also lock your card through the mobile app.")
            return "\n".join(lines)

        # KYC query
        elif any(kw in query_lower for kw in ["kyc", "document", "verification", "verify"]):
            kyc = get_kyc_status(customer_id)
            lines = [f"Hello {name}! Your KYC Status:\n"]
            lines.append(f"Overall: {kyc.get('overall_status', 'UNKNOWN')}")
            lines.append(f"Verified: {kyc.get('verified_count', 0)}")
            lines.append(f"Pending: {kyc.get('pending_count', 0)}")

            missing = kyc.get("missing_documents", [])
            if missing:
                lines.append(f"Missing: {', '.join(missing)}")

            next_steps = kyc.get("next_steps", [])
            for s in next_steps:
                lines.append(f"- {s}")
            return "\n".join(lines)

        # Summary query
        elif any(kw in query_lower for kw in ["summary", "overview", "total"]):
            summary = get_account_summary(customer_id)
            lines = [f"Hello {name}! Your financial summary:\n"]
            for k, v in summary.items():
                if k != "customer_id":
                    lines.append(f"- {k.replace('_', ' ').title()}: {v}")
            return "\n".join(lines)

        # Default
        else:
            summary = get_account_summary(customer_id)
            return (
                f"Hello {name}! Welcome to AgentBanker.\n\n"
                f"Your Balance: {summary.get('total_balance', 'N/A')}\n"
                f"Active Loans: {summary.get('active_loans', 0)}\n"
                f"Credit Score: {profile.get('credit_score', 'N/A')}\n\n"
                f"You can ask me about:\n"
                f"- Account balance and transactions\n"
                f"- Loan eligibility and EMI\n"
                f"- Fraud and security concerns\n"
                f"- KYC verification status\n"
                f"- Spending analysis and tips"
            )

    except Exception as e:
        return (
            f"Hello! I can help you with banking queries. "
            f"Please try asking about your balance, loans, transactions, or security. "
            f"(Error: {str(e)[:100]})"
        )

# ─── PAGE: DASHBOARD ─────────────────────────────────────

def render_dashboard_page():
    """Render the customer dashboard."""
    customer_id = st.session_state.customer_id

    if not customer_id:
        st.info("Select a customer from the sidebar to view the dashboard.")
        return

    st.markdown("### 📊 Customer Dashboard")

    from tools.account_tools import get_customer_profile, get_account_summary, get_all_accounts
    from tools.transaction_tools import get_spending_analysis

    db_manager = load_db_manager()

    # Customer Profile
    profile = get_customer_profile(customer_id)
    summary = get_account_summary(customer_id)

    if "error" in profile:
        st.error(f"Error loading customer: {profile['error']}")
        return

    # Top metrics
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric("Total Balance", summary.get("total_balance", "N/A"))
    with col2:
        st.metric("Accounts", summary.get("total_accounts", 0))
    with col3:
        st.metric("Active Loans", summary.get("active_loans", 0))
    with col4:
        st.metric("Credit Score", profile.get("credit_score", "N/A"))
    with col5:
        st.metric("Net Worth", summary.get("net_worth", "N/A"))

    st.markdown("---")

    # Two column layout
    left_col, right_col = st.columns([1, 1])

    # LEFT: Accounts
    with left_col:
        st.markdown("#### Accounts")
        accounts_data = get_all_accounts(customer_id)

        if "accounts" in accounts_data:
            for acc in accounts_data["accounts"]:
                render_account_card(acc)
        else:
            st.info("No accounts found.")

    # RIGHT: Recent Transactions
    with right_col:
        st.markdown("#### Recent Transactions")
        accounts = db_manager.get_customer_accounts(customer_id)

        if accounts:
            from tools.transaction_tools import get_transaction_history
            txns = get_transaction_history(accounts[0].account_number, limit=8)

            if txns.get("transactions"):
                for txn in txns["transactions"]:
                    txn_type = txn.get("type", "unknown")
                    emoji = "+" if txn_type == "credit" else "-"
                    flagged = " [FLAGGED]" if txn.get("is_flagged") else ""

                    st.markdown(
                        f"**{emoji} {txn.get('amount_formatted', 'N/A')}** -- "
                        f"{txn.get('description', 'N/A')}{flagged}  \n"
                        f"_{txn.get('date', '')} | {txn.get('category', '')}_"
                    )
            else:
                st.info("No transactions found.")

    st.markdown("---")

    # Bottom: Spending Analysis + Loans
    bottom_left, bottom_right = st.columns([1, 1])

    with bottom_left:
        st.markdown("#### Spending Analysis (Last 30 Days)")
        if accounts:
            for acc in accounts[:1]:
                if acc.account_type.value in ("savings", "checking"):
                    spending = get_spending_analysis(acc.account_number, "last 30 days")

                    if spending.get("category_breakdown"):
                        import pandas as pd

                        df = pd.DataFrame(spending["category_breakdown"])

                        if not df.empty and "category" in df.columns and "amount" in df.columns:
                            st.bar_chart(
                                df.set_index("category")["amount"],
                            )
                            st.markdown(f"**Total Spent:** {spending.get('total_spent_formatted', 'N/A')}")
                            st.markdown(f"**Daily Average:** {spending.get('daily_average', 'N/A')}")
                    else:
                        st.info("No spending data available.")

    with bottom_right:
        st.markdown("#### Loans")
        from tools.loan_tools import get_loan_status

        loan_data = get_loan_status(customer_id)

        if loan_data.get("loans"):
            for loan in loan_data["loans"]:
                status_map = {
                    "disbursed": "Active", "approved": "Approved",
                    "pending": "Pending", "rejected": "Rejected",
                    "closed": "Closed", "defaulted": "Defaulted"
                }
                status_text = status_map.get(loan["status"], loan["status"])

                st.markdown(
                    f"**{loan['type'].title()} Loan** -- {loan['principal']}  \n"
                    f"EMI: {loan['emi']} | Remaining: {loan['remaining']}  \n"
                    f"Progress: {loan['progress']} | Status: {status_text}"
                )

                progress_val = float(loan["progress"].rstrip("%")) / 100
                st.progress(min(progress_val, 1.0))
        else:
            st.info("No loans found.")


# ─── PAGE: FRAUD ─────────────────────────────────────────

def render_fraud_page():
    """Render the fraud analysis page."""
    customer_id = st.session_state.customer_id

    if not customer_id:
        st.info("Select a customer from the sidebar.")
        return

    st.markdown("### Fraud & Security Analysis")

    db_manager = load_db_manager()
    from tools.fraud_tools import (
        analyze_account_fraud_risk, get_fraud_alerts,
        get_flagged_transactions
    )

    accounts = db_manager.get_customer_accounts(customer_id)

    if not accounts:
        st.info("No accounts found.")
        return

    for acc in accounts:
        st.markdown(f"#### Account: {acc.account_number} ({acc.account_type.value})")

        # Risk Analysis
        risk = analyze_account_fraud_risk(acc.account_number)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Risk Score", f"{risk.get('risk_score', 0):.2f}")
        with col2:
            risk_level = risk.get("risk_level", "LOW")
            st.metric("Risk Level", risk_level)
        with col3:
            st.metric("Alerts", risk.get("unresolved_alerts", 0))

        # Risk Factors
        factors = risk.get("risk_factors", [])
        if factors and factors != ["No significant risk factors"]:
            st.warning("Risk Factors:")
            for f in factors:
                st.markdown(f"  - {f}")

        # Flagged Transactions
        flagged = get_flagged_transactions(acc.account_number)
        if flagged.get("flagged_transactions"):
            st.markdown("##### Flagged Transactions")
            for txn in flagged["flagged_transactions"][:5]:
                st.markdown(
                    f"- **{txn.get('transaction_id')}**: {txn.get('amount')} -- "
                    f"{txn.get('flag_reason', 'N/A')} ({txn.get('date', '')})"
                )

        # Fraud Alerts
        alerts = get_fraud_alerts(acc.account_number)
        if alerts.get("alerts"):
            st.markdown("##### Fraud Alerts")
            for alert in alerts["alerts"][:5]:
                resolved = "Resolved" if alert.get("is_resolved") else "Pending"
                st.markdown(
                    f"- **{alert.get('alert_id')}**: {alert.get('type')} -- "
                    f"{alert.get('description', 'N/A')} [{resolved}]"
                )

        st.markdown("---")


# ─── PAGE: KYC ───────────────────────────────────────────

def render_kyc_page():
    """Render the KYC verification page."""
    customer_id = st.session_state.customer_id

    if not customer_id:
        st.info("Select a customer from the sidebar.")
        return

    st.markdown("### KYC Verification Status")

    from tools.kyc_tools import get_kyc_status, get_kyc_requirements

    kyc_status = get_kyc_status(customer_id)
    requirements = get_kyc_requirements(customer_id)

    if "error" in kyc_status:
        st.error(f"Error: {kyc_status['error']}")
        return

    # Overall status
    overall = kyc_status.get("overall_status", "UNKNOWN")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Overall Status", overall)
    with col2:
        st.metric("Verified", kyc_status.get("verified_count", 0))
    with col3:
        st.metric("Pending", kyc_status.get("pending_count", 0))
    with col4:
        st.metric("Expired", kyc_status.get("expired_count", 0))

    st.markdown("---")

    # Documents
    st.markdown("#### Documents")
    docs = kyc_status.get("documents", [])
    if docs:
        for doc in docs:
            doc_status = doc.get("status", "unknown")
            expired = doc.get("is_expired", False)

            if doc_status == "verified" and not expired:
                icon = "[VERIFIED]"
            elif doc_status == "pending":
                icon = "[PENDING]"
            elif expired:
                icon = "[EXPIRED]"
            else:
                icon = "[REJECTED]"

            st.markdown(
                f"{icon} **{doc.get('type', 'Unknown').replace('_', ' ').title()}** "
                f"({doc.get('document_number', '****')})  \n"
                f"Status: {doc_status.upper()} | "
                f"Expires: {doc.get('expiry_date', 'N/A')} | "
                f"Verified by: {doc.get('verified_by', 'N/A')}"
            )

    # Missing documents
    missing = kyc_status.get("missing_documents", [])
    if missing:
        st.warning(f"Missing Documents: {', '.join(missing)}")

    # Requirements checklist
    st.markdown("#### Requirements Checklist")
    if requirements.get("checklist"):
        for item in requirements["checklist"]:
            st.markdown(
                f"- {item['status']} {item['document']} "
                f"({'Required' if item['required'] else 'Optional'})"
            )

    # Next steps
    next_steps = kyc_status.get("next_steps", [])
    if next_steps:
        st.info("**Next Steps:**\n" + "\n".join(f"- {s}" for s in next_steps))


# ─── PAGE: TOOLS ─────────────────────────────────────────

def render_tools_page():
    """Render standalone tools page."""
    st.markdown("### Banking Tools")

    tab1, tab2, tab3 = st.tabs(["EMI Calculator", "Loan Comparison", "Quick Search"])

    with tab1:
        st.markdown("#### EMI Calculator")
        from tools.loan_tools import calculate_loan_emi

        col1, col2, col3 = st.columns(3)
        with col1:
            principal = st.number_input(
                "Loan Amount ($)", min_value=1000, max_value=500000,
                value=50000, step=5000
            )
        with col2:
            rate = st.number_input(
                "Interest Rate (%)", min_value=1.0, max_value=25.0,
                value=10.0, step=0.5
            )
        with col3:
            tenure = st.number_input(
                "Tenure (months)", min_value=6, max_value=360,
                value=36, step=6
            )

        if st.button("Calculate EMI", type="primary"):
            result = calculate_loan_emi(principal, rate, tenure)

            if "error" not in result:
                r1, r2, r3 = st.columns(3)
                with r1:
                    st.metric("Monthly EMI", result.get("monthly_emi", "N/A"))
                with r2:
                    st.metric("Total Payment", result.get("total_payment", "N/A"))
                with r3:
                    st.metric("Total Interest", result.get("total_interest", "N/A"))
            else:
                st.error(result["error"])

    with tab2:
        st.markdown("#### Loan Comparison")
        from tools.loan_tools import compare_loan_options

        col1, col2 = st.columns(2)
        with col1:
            comp_amount = st.number_input(
                "Amount ($)", min_value=1000, value=30000,
                step=5000, key="comp_amt"
            )
        with col2:
            comp_type = st.selectbox(
                "Loan Type",
                ["personal", "home", "auto", "education", "business"]
            )

        if st.button("Compare Options", type="primary"):
            result = compare_loan_options(comp_amount, comp_type)

            if result.get("options"):
                import pandas as pd
                df = pd.DataFrame(result["options"])
                st.dataframe(df)

    with tab3:
        st.markdown("#### Quick Customer Search")
        from tools.account_tools import search_customer

        search_term = st.text_input("Search by name, email, or customer ID")

        if search_term and st.button("Search", type="primary"):
            result = search_customer(search_term)

            if result.get("found"):
                for cust in result.get("customers", []):
                    st.json(cust)
            else:
                st.warning(result.get("message", "Not found"))


# ─── PAGE: SYSTEM ────────────────────────────────────────

def render_system_page():
    """Render system information page."""
    st.markdown("### System Information")

    from config.settings import settings
    from rag.vector_store import vector_store
    from rag.document_loader import document_loader

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### AI Models")
        st.markdown(f"""
        - **LLM:** {settings.llm.model_name}
        - **Temperature:** {settings.llm.temperature}
        - **Max Tokens:** {settings.llm.max_tokens}
        - **Sentiment:** {settings.huggingface.sentiment_model}
        - **NER:** {settings.huggingface.ner_model}
        - **Embeddings:** {settings.huggingface.embedding_model}
        """)

    with col2:
        st.markdown("#### Knowledge Base")
        doc_stats = document_loader.get_document_stats()
        rag_stats = vector_store.get_stats()

        st.markdown(f"""
        - **Documents:** {doc_stats.get('total_files', 0)} files
        - **Total Size:** {doc_stats.get('total_size_kb', 0)} KB
        - **Vector Store:** {rag_stats.get('total_documents', 0)} chunks
        - **Collection:** {rag_stats.get('collection_name', 'N/A')}
        """)

    st.markdown("---")
    st.markdown("#### Maintenance")

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("Rebuild RAG Index"):
            with st.spinner("Rebuilding..."):
                result = vector_store.build_index(force_rebuild=True)
                st.success(f"RAG rebuilt: {result.get('total_chunks', 0)} chunks")

    with col2:
        if st.button("Clear Chat History"):
            st.session_state.messages = []
            st.success("Chat history cleared!")
            st.rerun()

    with col3:
        if st.button("Free Model Memory"):
            from models.hf_models import hf_models
            hf_models.free_memory(keep_embeddings=True)
            st.success("Memory freed!")

    st.markdown("---")
    st.markdown("#### Architecture")
    st.code("""
    User Input
        |
    [Preprocess] -- Sentiment + NER
        |
    [Router]     -- Keyword classification
        |
    [RAG]        -- ChromaDB policy search
        |
    [Agent]      -- Tool calls + LLM response
        |
    [Response]   -- Format + escalation
    """, language="text")


# ─── MAIN APP ────────────────────────────────────────────

def main():
    """Main Streamlit application."""
    init_session_state()

    # Render header
    render_header()

    # Sidebar
    with st.sidebar:
        customer_id = render_customer_selector()
        st.session_state.customer_id = customer_id

        if customer_id:
            render_sidebar_stats(customer_id)

        render_agent_info()

                # Fast mode toggle
        st.sidebar.markdown("---")
        st.sidebar.markdown("### Settings")
        st.session_state.setdefault("fast_mode", True)
        fast_mode = st.sidebar.toggle(
            "Fast Mode (No LLM)",
            value=st.session_state.get("fast_mode", True),
            help="Fast mode uses tool data directly without waiting for LLM. Much faster on CPU."
        )
        st.session_state.fast_mode = fast_mode

        if fast_mode:
            st.sidebar.success("Fast Mode ON - Instant responses")
        else:
            st.sidebar.warning("LLM Mode - Responses may take 1-3 min")
        
    # Main content tabs
    tab_chat, tab_dashboard, tab_fraud, tab_kyc, tab_tools, tab_system = st.tabs([
        "Chat", "Dashboard", "Fraud", "KYC", "Tools", "System"
    ])

    with tab_chat:
        render_chat_page()

    with tab_dashboard:
        render_dashboard_page()

    with tab_fraud:
        render_fraud_page()

    with tab_kyc:
        render_kyc_page()

    with tab_tools:
        render_tools_page()

    with tab_system:
        render_system_page()


if __name__ == "__main__":
    main()