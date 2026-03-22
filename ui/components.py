"""
Reusable Streamlit UI components for AgentBanker.
Fixed: removed deprecated use_container_width, removed problematic emojis in HTML.
"""

import streamlit as st
from typing import Optional


def render_header():
    """Render the application header."""
    st.markdown("""
    <style>
        .main-header {
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
            padding: 1.5rem 2rem;
            border-radius: 10px;
            margin-bottom: 1rem;
            color: white;
        }
        .main-header h1 { margin: 0; font-size: 2rem; }
        .main-header p { margin: 0.3rem 0 0 0; opacity: 0.8; font-size: 0.95rem; }
        .agent-badge {
            display: inline-block; padding: 3px 10px; border-radius: 15px;
            font-size: 0.8rem; font-weight: bold; margin: 2px;
        }
        .badge-cs { background-color: #3498db; color: white; }
        .badge-fraud { background-color: #e74c3c; color: white; }
        .badge-loan { background-color: #2ecc71; color: white; }
        .badge-finance { background-color: #f39c12; color: white; }
        .badge-kyc { background-color: #9b59b6; color: white; }
        .metric-card {
            background: #f8f9fa; padding: 1rem; border-radius: 8px;
            border-left: 4px solid #3498db; margin-bottom: 0.5rem;
        }
        .chat-user {
            background: #e3f2fd; padding: 10px 15px;
            border-radius: 15px 15px 5px 15px; margin: 5px 0; text-align: right;
        }
        .chat-agent {
            background: #f5f5f5; padding: 10px 15px;
            border-radius: 15px 15px 15px 5px; margin: 5px 0;
            border-left: 3px solid #3498db;
        }
        .sidebar-info {
            background: #f0f2f6; padding: 10px; border-radius: 8px;
            margin: 5px 0; font-size: 0.85rem;
        }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="main-header">
        <h1>AgentBanker</h1>
        <p>Multi-Agent AI Banking System - Powered by LangGraph + TinyLlama</p>
        <div style="margin-top: 8px;">
            <span class="agent-badge badge-cs">Customer Service</span>
            <span class="agent-badge badge-fraud">Fraud Detection</span>
            <span class="agent-badge badge-loan">Loan Officer</span>
            <span class="agent-badge badge-finance">Financial Advisor</span>
            <span class="agent-badge badge-kyc">KYC Verification</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_customer_selector():
    """Render customer selection in sidebar."""
    from database.db_manager import db_manager

    st.sidebar.markdown("### Select Customer")

    customers = db_manager.get_all_customers()
    if not customers:
        st.sidebar.error("No customers found. Run 'python main.py seed' first.")
        return None

    customer_options = {
        f"{c.customer_id} - {c.full_name}": c.customer_id
        for c in customers
    }

    selected = st.sidebar.selectbox(
        "Customer",
        options=list(customer_options.keys()),
        key="customer_select",
    )

    customer_id = customer_options[selected]
    customer = db_manager.get_customer(customer_id)

    if customer:
        st.sidebar.markdown(f"""
        <div class="sidebar-info">
            <strong>{customer.full_name}</strong><br>
            Email: {customer.email}<br>
            Phone: {customer.phone}<br>
            City: {customer.city}, {customer.state}<br>
            Credit Score: <strong>{customer.credit_score}</strong><br>
            Risk: <strong>{customer.risk_level.value if customer.risk_level else 'N/A'}</strong>
        </div>
        """, unsafe_allow_html=True)

    return customer_id


def render_chat_message(role: str, content: str, agent_name: str = "", metadata: dict = None):
    """Render a single chat message."""
    if role == "user":
        st.markdown(f"""
        <div class="chat-user">
            <strong>You</strong><br>{content}
        </div>
        """, unsafe_allow_html=True)
    else:
        agent_display = agent_name or "Assistant"

        meta_str = ""
        if metadata:
            route = metadata.get("route", "")
            confidence = metadata.get("confidence", 0)
            elapsed = metadata.get("time", 0)
            if route:
                meta_str = f"<br><small style='opacity:0.6'>Route: {route} | Confidence: {confidence:.0%} | Time: {elapsed:.1f}s</small>"

        st.markdown(f"""
        <div class="chat-agent">
            <strong>{agent_display}</strong>{meta_str}<br><br>{content}
        </div>
        """, unsafe_allow_html=True)


def render_account_card(account: dict):
    """Render a single account card."""
    acc_type = account.get("type", account.get("account_type", "unknown"))
    balance = account.get("balance_formatted", account.get("balance", "N/A"))
    status = account.get("status", "active")
    acc_num = account.get("account_number", "****")
    interest = account.get("interest_rate", "N/A")

    st.markdown(f"""
    <div class="metric-card">
        <strong>{acc_type.replace('_', ' ').title()}</strong>
        <span style="float:right; font-weight:bold">{status.upper()}</span><br>
        <small>Account: {acc_num}</small><br>
        <span style="font-size:1.3rem; font-weight:bold">{balance}</span><br>
        <small>Interest: {interest}</small>
    </div>
    """, unsafe_allow_html=True)


def render_risk_badge(risk_level: str):
    """Render a risk level badge."""
    colors = {
        "low": "#2ecc71", "medium": "#f39c12",
        "high": "#e74c3c", "critical": "#c0392b"
    }
    color = colors.get(risk_level.lower(), "#95a5a6")
    st.markdown(
        f'<span style="color:{color}; font-weight:bold">Risk: {risk_level.upper()}</span>',
        unsafe_allow_html=True
    )


def render_sidebar_stats(customer_id: str):
    """Render quick stats in sidebar."""
    from database.db_manager import db_manager

    summary = db_manager.get_account_summary(customer_id)

    st.sidebar.markdown("### Quick Stats")
    st.sidebar.metric("Total Balance", f"${summary.get('total_balance', 0):,.2f}")
    st.sidebar.metric("Active Loans", summary.get("active_loans", 0))
    st.sidebar.metric("Net Worth", f"${summary.get('net_worth', 0):,.2f}")


def render_agent_info():
    """Render agent information in sidebar."""
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Available Agents")
    st.sidebar.markdown("""
    - **Customer Service** - Account queries, complaints
    - **Fraud Detection** - Security, suspicious activity
    - **Loan Officer** - Loans, EMI, eligibility
    - **Financial Advisor** - Spending tips, budgeting
    - **KYC** - Document verification
    """)

    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    <div class="sidebar-info">
        <strong>Try asking:</strong><br>
        - What is my account balance?<br>
        - I see a suspicious transaction<br>
        - Am I eligible for a home loan?<br>
        - How can I reduce spending?<br>
        - What is my KYC status?
    </div>
    """, unsafe_allow_html=True)