"""
Test script for the LangGraph multi-agent system.
Run: python -m tests.test_agents
"""

import time
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.markdown import Markdown

console = Console()


def test_graph_build():
    """Test that the LangGraph compiles successfully."""
    console.print("\n[bold cyan]═══ TEST 1: Graph Build ═══[/bold cyan]")

    from agents.graph import build_graph

    try:
        graph = build_graph()
        console.print("[green]✅ LangGraph compiled successfully![/green]")

        # Print graph structure
        console.print(f"[yellow]Graph nodes: {graph.get_graph().nodes}[/yellow]")
        return True
    except Exception as e:
        console.print(f"[red]❌ Graph build failed: {e}[/red]")
        return False


def test_routing():
    """Test query routing to correct agents."""
    console.print("\n[bold cyan]═══ TEST 2: Query Routing ═══[/bold cyan]")

    from agents.router_agent import router_agent
    from agents.state import create_initial_state

    test_cases = [
        ("What is my account balance?", "customer_service"),
        ("I see a suspicious transaction on my account", "fraud_detection"),
        ("I want to apply for a home loan", "loan_officer"),
        ("How can I reduce my spending?", "financial_advisor"),
        ("What is my KYC verification status?", "kyc"),
        ("Someone stole my card!", "fraud_detection"),
        ("Calculate EMI for $50000 loan", "loan_officer"),
        ("Show my recent transactions", "customer_service"),
        ("I need help with budgeting", "financial_advisor"),
        ("Upload my passport for verification", "kyc"),
    ]

    table = Table(title="🔀 Routing Test Results")
    table.add_column("Query", style="white", max_width=45)
    table.add_column("Expected", style="cyan")
    table.add_column("Actual", style="yellow")
    table.add_column("Match", style="green", justify="center")

    correct = 0
    for query, expected_route in test_cases:
        state = create_initial_state(query, "CUST00001")
        state["sanitized_query"] = query

        # Add basic sentiment for routing
        state["sentiment"] = {"sentiment": "neutral", "needs_escalation": False, "has_urgency_keywords": False}
        state["entities"] = {}

        result = router_agent.route(state)
        actual = result["route"]
        match = actual == expected_route

        if match:
            correct += 1

        table.add_row(
            query[:45],
            expected_route,
            actual,
            "✅" if match else "❌"
        )

    console.print(table)
    console.print(f"\n[bold]Routing Accuracy: {correct}/{len(test_cases)} ({correct/len(test_cases)*100:.0f}%)[/bold]")

    return correct >= len(test_cases) * 0.7  # 70% pass threshold


def test_full_pipeline():
    """Test complete agent pipeline with real queries."""
    console.print("\n[bold cyan]═══ TEST 3: Full Agent Pipeline ═══[/bold cyan]")
    console.print("[yellow]⚠️ This test uses TinyLlama. First run downloads the model (~2GB).[/yellow]")
    console.print("[yellow]   Each query may take 15-60 seconds on CPU.[/yellow]\n")

    from agents.graph import banking_system
    from database.db_manager import db_manager

    # Get a real customer
    customers = db_manager.get_all_customers()
    if not customers:
        console.print("[red]No customers found. Run 'python main.py seed' first.[/red]")
        return False

    customer = customers[0]
    cid = customer.customer_id
    banking_system.set_customer(cid)

    console.print(f"[green]Testing with customer: {customer.full_name} ({cid})[/green]\n")

    test_queries = [
        "What is my account balance?",
        "Show me my recent transactions",
        "Am I eligible for a personal loan of $20000?",
        "How can I reduce my spending?",
        "What is my KYC status?",
    ]

    results = []

    for i, query in enumerate(test_queries, 1):
        console.print(f"\n[bold white]─── Query {i}/{len(test_queries)} ───[/bold white]")
        console.print(f"[cyan]User:[/cyan] {query}")

        start = time.time()
        result = banking_system.chat(query)
        elapsed = time.time() - start

        response = result.get("response", "No response")
        agent = result.get("agent", "Unknown")
        route = result.get("route", "unknown")
        error = result.get("error", "")

        # Display result
        console.print(Panel(
            response[:500],
            title=f"🤖 {agent} ({elapsed:.1f}s) | Route: {route}",
            border_style="green" if not error else "red",
        ))

        if error:
            console.print(f"[red]Error: {error}[/red]")

        results.append({
            "query": query,
            "agent": agent,
            "route": route,
            "time": elapsed,
            "has_response": len(response) > 20,
            "error": error,
        })

    # Summary
    console.print("\n")
    table = Table(title="📋 Pipeline Test Summary")
    table.add_column("Query", style="white", max_width=35)
    table.add_column("Agent", style="cyan")
    table.add_column("Time", style="yellow", justify="right")
    table.add_column("Status", style="green", justify="center")

    for r in results:
        table.add_row(
            r["query"][:35],
            r["agent"],
            f"{r['time']:.1f}s",
            "✅" if r["has_response"] and not r["error"] else "⚠️",
        )

    console.print(table)

    passed = sum(1 for r in results if r["has_response"])
    console.print(f"\n[bold]Passed: {passed}/{len(results)}[/bold]")

    return passed >= len(results) * 0.6


def test_interactive():
    """Interactive chat test."""
    console.print("\n[bold cyan]═══ Interactive Chat Mode ═══[/bold cyan]")

    from agents.graph import banking_system
    from database.db_manager import db_manager

    customers = db_manager.get_all_customers()
    if not customers:
        console.print("[red]No customers. Run 'python main.py seed' first.[/red]")
        return

    # Show available customers
    table = Table(title="👥 Available Customers")
    table.add_column("ID", style="cyan")
    table.add_column("Name", style="green")
    table.add_column("Credit Score", justify="right")

    for c in customers[:5]:
        table.add_row(c.customer_id, c.full_name, str(c.credit_score))
    console.print(table)

    # Select customer
    console.print(f"\n[yellow]Using customer: {customers[0].customer_id} ({customers[0].full_name})[/yellow]")
    banking_system.set_customer(customers[0].customer_id)

    console.print("[dim]Type 'quit' to exit, 'clear' to reset history[/dim]\n")

    while True:
        try:
            query = console.input("[bold cyan]You:[/bold cyan] ")

            if query.lower() in ("quit", "exit", "q"):
                console.print("[yellow]👋 Goodbye![/yellow]")
                break

            if query.lower() == "clear":
                banking_system.clear_history()
                console.print("[yellow]History cleared.[/yellow]")
                continue

            if not query.strip():
                continue

            start = time.time()
            result = banking_system.chat(query)
            elapsed = time.time() - start

            agent = result.get("agent", "Assistant")
            response = result.get("response", "No response")
            route = result.get("route", "")

            console.print(f"\n[bold green]🤖 {agent}[/bold green] [dim]({route}, {elapsed:.1f}s)[/dim]")
            console.print(f"{response}\n")

        except KeyboardInterrupt:
            console.print("\n[yellow]👋 Goodbye![/yellow]")
            break


def run_all_tests():
    """Run all agent tests."""
    console.print(Panel(
        "[bold]AgentBanker — Agent & LangGraph Tests[/bold]\n"
        "Testing routing, pipeline, and multi-agent orchestration",
        title="🧪 Agent Test Suite",
        border_style="blue",
    ))

    results = {}

    # Test 1: Graph Build
    try:
        results["Graph Build"] = test_graph_build()
    except Exception as e:
        console.print(f"[red]Graph build test failed: {e}[/red]")
        results["Graph Build"] = False

    # Test 2: Routing
    try:
        results["Query Routing"] = test_routing()
    except Exception as e:
        console.print(f"[red]Routing test failed: {e}[/red]")
        results["Query Routing"] = False

    # Test 3: Full Pipeline
    try:
        results["Full Pipeline"] = test_full_pipeline()
    except Exception as e:
        console.print(f"[red]Pipeline test failed: {e}[/red]")
        results["Full Pipeline"] = False

    # Summary
    console.print("\n")
    table = Table(title="📋 Agent Test Results")
    table.add_column("Test", style="cyan")
    table.add_column("Status", style="green")

    for name, passed in results.items():
        table.add_row(name, "✅ PASSED" if passed else "❌ FAILED")

    console.print(table)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "chat":
        test_interactive()
    else:
        run_all_tests()