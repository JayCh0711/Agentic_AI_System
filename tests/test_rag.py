"""
Test script for RAG knowledge base system.
Run: python -m tests.test_rag
"""

import time
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

console = Console()


def test_document_loader():
    """Test document loading and chunking."""
    console.print("\n[bold cyan]═══ TEST 1: Document Loader ═══[/bold cyan]")

    from rag.document_loader import document_loader

    # Check stats
    stats = document_loader.get_document_stats()
    console.print(f"[yellow]Knowledge base directory:[/yellow] {stats.get('directory')}")
    console.print(f"[yellow]Total files:[/yellow] {stats.get('total_files')}")

    if stats.get("files"):
        table = Table(title="📄 Knowledge Base Files")
        table.add_column("File", style="cyan")
        table.add_column("Size (KB)", style="green", justify="right")

        for f in stats["files"]:
            table.add_row(f["name"], str(f["size_kb"]))

        table.add_row("[bold]Total[/bold]", f"[bold]{stats['total_size_kb']}[/bold]")
        console.print(table)

    # Load and chunk
    chunks = document_loader.load_all_documents()
    console.print(f"\n[green]Total chunks generated:[/green] {len(chunks)}")

    if chunks:
        # Show sample chunks
        table = Table(title="📑 Sample Chunks (first 5)")
        table.add_column("#", style="cyan", justify="center")
        table.add_column("Source", style="yellow")
        table.add_column("Section", style="green")
        table.add_column("Text Preview", style="white", max_width=60)
        table.add_column("Length", justify="right")

        for i, chunk in enumerate(chunks[:5]):
            table.add_row(
                str(i + 1),
                chunk.metadata.get("source", "?"),
                chunk.metadata.get("section", "?"),
                chunk.text[:60] + "...",
                str(len(chunk.text)),
            )

        console.print(table)

    return len(chunks) > 0


def test_vector_store_build():
    """Test building the vector store index."""
    console.print("\n[bold cyan]═══ TEST 2: Vector Store Build ═══[/bold cyan]")

    from rag.vector_store import vector_store

    start = time.time()
    result = vector_store.build_index(force_rebuild=True)
    elapsed = time.time() - start

    console.print(Panel(
        f"Status: {result.get('status')}\n"
        f"Total chunks: {result.get('total_chunks', 'N/A')}\n"
        f"Sources: {result.get('sources', [])}\n"
        f"Time: {elapsed:.1f}s",
        title="🏗️ Index Build Result",
        border_style="green",
    ))

    # Show stats
    stats = vector_store.get_stats()
    console.print(f"[green]Documents in store:[/green] {stats['total_documents']}")

    return result.get("status") == "built"


def test_vector_search():
    """Test semantic search."""
    console.print("\n[bold cyan]═══ TEST 3: Semantic Search ═══[/bold cyan]")

    from rag.vector_store import vector_store

    test_queries = [
        "What is the minimum balance for savings account?",
        "How do I report a stolen credit card?",
        "What are the interest rates for home loans?",
        "What documents do I need for KYC verification?",
        "What are the ATM withdrawal limits?",
        "How can I avoid monthly maintenance fees?",
        "What happens if I miss an EMI payment?",
        "Is my money insured by FDIC?",
    ]

    for query in test_queries:
        console.print(f"\n[yellow]Query:[/yellow] {query}")

        results = vector_store.search(query, top_k=2)

        if results:
            for i, r in enumerate(results, 1):
                console.print(
                    f"  [cyan]Result {i}[/cyan] "
                    f"(Similarity: {r['similarity']:.2%} | "
                    f"Source: {r['source']} | "
                    f"Section: {r['section']})"
                )
                # Show first 120 chars of text
                console.print(f"  [dim]{r['text'][:120]}...[/dim]")
        else:
            console.print("  [red]No results found[/red]")

    return True


def test_agent_rag_search():
    """Test agent-specific RAG search."""
    console.print("\n[bold cyan]═══ TEST 4: Agent-Specific RAG Search ═══[/bold cyan]")

    from rag.vector_store import vector_store

    test_cases = [
        ("What is the overdraft fee?", "customer_service"),
        ("My card was stolen, what should I do?", "fraud_detection"),
        ("What credit score do I need for a home loan?", "loan_officer"),
        ("How can I reduce my monthly fees?", "financial_advisor"),
        ("What documents are needed for KYC?", "kyc"),
    ]

    for query, agent_type in test_cases:
        console.print(f"\n[yellow]Query:[/yellow] {query}")
        console.print(f"[yellow]Agent:[/yellow] {agent_type}")

        context = vector_store.search_for_agent(query, agent_type, top_k=2)

        console.print(Panel(
            context[:300] + "..." if len(context) > 300 else context,
            title=f"📚 RAG Context for {agent_type}",
            border_style="green",
        ))

    return True


def test_edge_cases():
    """Test edge cases and error handling."""
    console.print("\n[bold cyan]═══ TEST 5: Edge Cases ═══[/bold cyan]")

    from rag.vector_store import vector_store

    # Test 1: Empty query
    results = vector_store.search("", top_k=2)
    console.print(f"Empty query results: {len(results)} (expected: some results)")

    # Test 2: Very specific query
    results = vector_store.search("FDIC insurance limit $250,000", top_k=1)
    console.print(f"Specific query results: {len(results)}")

    # Test 3: Unrelated query
    results = vector_store.search("best pizza recipe in new york", top_k=1)
    console.print(f"Unrelated query results: {len(results)}")
    if results:
        console.print(f"  Similarity: {results[0]['similarity']:.2%} (should be low)")

    # Test 4: Category filter
    results = vector_store.search("interest rate", top_k=2, category_filter="Loan Policies")
    console.print(f"Filtered search (Loan Policies): {len(results)} results")

    return True


def run_all_tests():
    """Run all RAG tests."""
    console.print(Panel(
        "[bold]AgentBanker — RAG Knowledge Base Tests[/bold]\n"
        "Testing document loading, indexing, and semantic search",
        title="🧪 RAG Test Suite",
        border_style="blue",
    ))

    results = {}

    try:
        results["Document Loader"] = test_document_loader()
    except Exception as e:
        console.print(f"[red]Document loader test failed: {e}[/red]")
        results["Document Loader"] = False

    try:
        results["Vector Store Build"] = test_vector_store_build()
    except Exception as e:
        console.print(f"[red]Vector store build failed: {e}[/red]")
        results["Vector Store Build"] = False

    try:
        results["Semantic Search"] = test_vector_search()
    except Exception as e:
        console.print(f"[red]Semantic search test failed: {e}[/red]")
        results["Semantic Search"] = False

    try:
        results["Agent RAG Search"] = test_agent_rag_search()
    except Exception as e:
        console.print(f"[red]Agent RAG search failed: {e}[/red]")
        results["Agent RAG Search"] = False

    try:
        results["Edge Cases"] = test_edge_cases()
    except Exception as e:
        console.print(f"[red]Edge cases test failed: {e}[/red]")
        results["Edge Cases"] = False

    # Summary
    console.print("\n")
    table = Table(title="📋 RAG Test Results")
    table.add_column("Test", style="cyan")
    table.add_column("Status", style="green")

    for name, passed in results.items():
        table.add_row(name, "✅ PASSED" if passed else "❌ FAILED")

    console.print(table)


if __name__ == "__main__":
    run_all_tests()