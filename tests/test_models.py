"""
Test script for LLM provider and HuggingFace models.
Run: python -m tests.test_models
"""

import time
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

console = Console()


def test_llm_connection():
    """Test TinyLlama via HuggingFace Transformers."""
    console.print("\n[bold cyan]═══ TEST 1: TinyLlama (HuggingFace Direct) ═══[/bold cyan]")
    console.print("[yellow]First load downloads ~2GB model. Subsequent loads use cache.[/yellow]\n")

    from models.llm_provider import llm_provider

    # Test connection
    connected = llm_provider.test_connection()
    if not connected:
        console.print("[red]❌ LLM failed to load![/red]")
        return False

    # Test basic invoke
    console.print("\n[yellow]Testing basic invoke...[/yellow]")
    start = time.time()
    response = llm_provider.invoke("What is a savings account? Answer in 2 sentences.")
    elapsed = time.time() - start
    console.print(Panel(response, title=f"LLM Response ({elapsed:.1f}s)", border_style="green"))

    # Test prompt template
    console.print("\n[yellow]Testing prompt template...[/yellow]")
    start = time.time()
    response = llm_provider.invoke_with_prompt_template(
        template="Customer {name} wants to know about {topic}. Give a brief 2-sentence answer.",
        variables={"name": "John", "topic": "fixed deposits"},
    )
    elapsed = time.time() - start
    console.print(Panel(response, title=f"Template Response ({elapsed:.1f}s)", border_style="green"))

    # Model info
    info = llm_provider.get_model_info()
    table = Table(title="🤖 LLM Configuration")
    table.add_column("Setting", style="cyan")
    table.add_column("Value", style="green")
    for k, v in info.items():
        table.add_row(k, str(v))
    console.print(table)

    return True


def test_sentiment():
    """Test sentiment analysis."""
    console.print("\n[bold cyan]═══ TEST 2: Sentiment Analysis ═══[/bold cyan]")

    from models.hf_models import hf_models

    test_cases = [
        "I love the new mobile banking app, it's so easy to use!",
        "This is the worst bank ever, they lost my money and nobody helps!",
        "I need to check my account balance please.",
        "URGENT: Someone stole my card and made unauthorized transactions!",
        "The interest rates are okay, nothing special.",
    ]

    table = Table(title="💭 Sentiment Analysis Results")
    table.add_column("Text", style="white", max_width=50)
    table.add_column("Sentiment", style="cyan")
    table.add_column("Score", justify="right")
    table.add_column("Priority", style="yellow")
    table.add_column("Escalate?", style="red")

    for text in test_cases:
        result = hf_models.sentiment.analyze_banking_context(text)
        table.add_row(
            text[:50] + "..." if len(text) > 50 else text,
            result["sentiment"],
            f"{result['score']:.3f}",
            result["priority"],
            "🚨 YES" if result["needs_escalation"] else "No",
        )

    console.print(table)
    hf_models.sentiment.unload()
    return True


def test_ner():
    """Test Named Entity Recognition."""
    console.print("\n[bold cyan]═══ TEST 3: Named Entity Recognition ═══[/bold cyan]")

    from models.hf_models import hf_models

    test_texts = [
        "My name is John Smith and I live in New York. I work at Google.",
        "Transfer $5000 from ACC1234567890 to ACC9876543210 for Amazon purchase.",
        "I filed complaint CMP00012 about transaction TXN00000045 on 12/15/2024.",
        "Please contact me at john.smith@email.com or +1 (555) 123-4567.",
    ]

    for text in test_texts:
        console.print(f"\n[yellow]Input:[/yellow] {text}")
        entities = hf_models.ner.extract_banking_entities(text)

        table = Table(title="🏷️ Extracted Entities", show_lines=True)
        table.add_column("Entity Type", style="cyan")
        table.add_column("Values", style="green")

        for key, values in entities.items():
            if key == "raw_entities" or not values:
                continue
            table.add_row(key, str(values))

        console.print(table)

    hf_models.ner.unload()
    return True


def test_embeddings():
    """Test embedding model."""
    console.print("\n[bold cyan]═══ TEST 4: Embeddings & Similarity ═══[/bold cyan]")

    from models.hf_models import hf_models

    # Test single embedding
    text = "How do I check my account balance?"
    embedding = hf_models.embeddings.embed_text(text)
    console.print(f"[yellow]Text:[/yellow] {text}")
    console.print(f"[green]Embedding dimensions:[/green] {len(embedding)}")
    console.print(f"[green]First 5 values:[/green] {[round(v, 4) for v in embedding[:5]]}")

    # Test similarity
    console.print("\n[yellow]Testing similarity search...[/yellow]")

    query = "I want to know my balance"
    candidates = [
        "How to check account balance",
        "Apply for a home loan",
        "Report a fraudulent transaction",
        "What is my current balance",
        "How to open a new savings account",
        "Transfer money to another account",
    ]

    results = hf_models.embeddings.find_most_similar(query, candidates, top_k=4)

    table = Table(title=f"🔍 Most Similar to: '{query}'")
    table.add_column("Rank", style="cyan", justify="center")
    table.add_column("Candidate", style="white")
    table.add_column("Score", style="green", justify="right")

    for i, r in enumerate(results, 1):
        table.add_row(str(i), r["text"], f"{r['score']:.4f}")

    console.print(table)
    return True


def test_memory_status():
    """Check memory status of all models."""
    console.print("\n[bold cyan]═══ Model Memory Status ═══[/bold cyan]")

    from models.hf_models import hf_models

    status = hf_models.get_status()

    table = Table(title="🧠 HuggingFace Model Status")
    table.add_column("Model", style="cyan")
    table.add_column("Loaded", style="green")
    table.add_column("Size", style="yellow", justify="right")

    for name, info in status.items():
        loaded_str = "✅ Yes" if info["loaded"] else "💤 No (lazy)"
        table.add_row(name, loaded_str, info["size"])

    console.print(table)


def run_all_tests():
    """Run all model tests."""
    console.print(Panel(
        "[bold]AgentBanker — Model Tests[/bold]\n"
        "Testing TinyLlama (HuggingFace) + Sentiment + NER + Embeddings\n"
        "[yellow]⚠️ First run downloads models (~2GB). Cached after that.[/yellow]",
        title="🧪 Test Suite",
        border_style="blue",
    ))

    results = {}

    # Test 1: LLM
    try:
        results["TinyLlama LLM"] = test_llm_connection()
    except Exception as e:
        console.print(f"[red]LLM test failed: {e}[/red]")
        results["TinyLlama LLM"] = False

    # Test 2: Sentiment
    try:
        results["Sentiment Analysis"] = test_sentiment()
    except Exception as e:
        console.print(f"[red]Sentiment test failed: {e}[/red]")
        results["Sentiment Analysis"] = False

    # Test 3: NER
    try:
        results["NER Extraction"] = test_ner()
    except Exception as e:
        console.print(f"[red]NER test failed: {e}[/red]")
        results["NER Extraction"] = False

    # Test 4: Embeddings
    try:
        results["Embeddings"] = test_embeddings()
    except Exception as e:
        console.print(f"[red]Embeddings test failed: {e}[/red]")
        results["Embeddings"] = False

    # Memory status
    test_memory_status()

    # Summary
    console.print("\n")
    table = Table(title="📋 Test Results Summary")
    table.add_column("Test", style="cyan")
    table.add_column("Status", style="green")

    for test_name, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        table.add_row(test_name, status)

    console.print(table)

    # Cleanup
    from models.hf_models import hf_models
    from models.llm_provider import llm_provider
    hf_models.free_memory(keep_embeddings=False)
    llm_provider.unload()
    console.print("\n[green]🧹 All models unloaded. Memory freed.[/green]")


if __name__ == "__main__":
    run_all_tests()