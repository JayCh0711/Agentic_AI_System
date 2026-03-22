"""
Vector Store — ChromaDB wrapper for storing and retrieving document embeddings.
"""

import os
from typing import Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from config.settings import settings
from models.hf_models import hf_models
from rag.document_loader import document_loader, TextChunk
from utils.logger import get_logger

logger = get_logger("vector_store")


class VectorStore:
    """
    ChromaDB-based vector store for banking knowledge base.
    Stores document chunks with embeddings for similarity search.
    """

    def __init__(self):
        self._client = None
        self._collection = None
        self._is_initialized = False
        logger.info("VectorStore initialized (lazy load)")

    def _init_client(self):
        """Initialize ChromaDB client and collection."""
        if self._is_initialized:
            return

        persist_dir = settings.vector_store.persist_directory
        os.makedirs(persist_dir, exist_ok=True)

        logger.info(f"Initializing ChromaDB at: {persist_dir}")

        self._client = chromadb.PersistentClient(
            path=persist_dir,
            settings=ChromaSettings(
                anonymized_telemetry=False,
            )
        )

        self._collection = self._client.get_or_create_collection(
            name=settings.vector_store.collection_name,
            metadata={"description": "AgentBanker Banking Knowledge Base"},
        )

        self._is_initialized = True
        count = self._collection.count()
        logger.info(f"✅ ChromaDB ready. Collection '{settings.vector_store.collection_name}' has {count} documents")

    @property
    def collection(self):
        """Get ChromaDB collection (lazy init)."""
        self._init_client()
        return self._collection

    def build_index(self, force_rebuild: bool = False) -> dict:
        """
        Load documents from knowledge base, embed them, and store in ChromaDB.

        Args:
            force_rebuild: If True, delete existing data and rebuild

        Returns:
            Dict with indexing stats
        """
        self._init_client()

        existing_count = self._collection.count()

        if existing_count > 0 and not force_rebuild:
            logger.info(f"Index already exists with {existing_count} documents. Use force_rebuild=True to rebuild.")
            return {
                "status": "exists",
                "existing_documents": existing_count,
                "message": "Index already built. Use force_rebuild=True to rebuild.",
            }

        # Clear existing data if rebuilding
        if force_rebuild and existing_count > 0:
            logger.info(f"Deleting existing {existing_count} documents...")
            # Delete collection and recreate
            self._client.delete_collection(settings.vector_store.collection_name)
            self._collection = self._client.get_or_create_collection(
                name=settings.vector_store.collection_name,
                metadata={"description": "AgentBanker Banking Knowledge Base"},
            )

        # Load documents
        chunks = document_loader.load_all_documents()

        if not chunks:
            logger.warning("No documents found to index!")
            return {"status": "error", "message": "No documents found in knowledge base"}

        # Embed and store in batches
        batch_size = 20
        total_stored = 0

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]

            texts = [chunk.text for chunk in batch]
            metadatas = [chunk.metadata for chunk in batch]
            ids = [f"doc_{i + j}" for j in range(len(batch))]

            # Generate embeddings
            embeddings = hf_models.embeddings.embed_batch(texts)

            if not embeddings:
                logger.error(f"Failed to generate embeddings for batch {i}")
                continue

            # Store in ChromaDB
            self._collection.add(
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas,
                ids=ids,
            )

            total_stored += len(batch)
            logger.info(f"  Indexed batch {i // batch_size + 1}: {total_stored}/{len(chunks)} chunks")

        logger.info(f"✅ Index built: {total_stored} chunks stored")

        return {
            "status": "built",
            "total_chunks": total_stored,
            "sources": list(set(c.metadata["source"] for c in chunks)),
            "categories": list(set(c.metadata["category"] for c in chunks)),
        }

    def search(
        self,
        query: str,
        top_k: int = 3,
        category_filter: Optional[str] = None,
    ) -> list[dict]:
        """
        Search for relevant documents using semantic similarity.

        Args:
            query: User query string
            top_k: Number of results to return
            category_filter: Optional filter by document category

        Returns:
            List of dicts with text, metadata, and similarity score
        """
        self._init_client()

        if self._collection.count() == 0:
            logger.warning("Vector store is empty. Run build_index() first.")
            return []

        try:
            # Generate query embedding
            query_embedding = hf_models.embeddings.embed_text(query)

            if not query_embedding:
                logger.error("Failed to embed query")
                return []

            # Build filter
            where_filter = None
            if category_filter:
                where_filter = {"category": category_filter}

            # Search
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )

            # Format results
            formatted = []
            if results and results["documents"]:
                for i in range(len(results["documents"][0])):
                    doc = results["documents"][0][i]
                    metadata = results["metadatas"][0][i] if results["metadatas"] else {}
                    distance = results["distances"][0][i] if results["distances"] else 0

                    # ChromaDB returns L2 distance; convert to similarity
                    # Lower distance = more similar
                    similarity = max(0, 1 - (distance / 2))

                    formatted.append({
                        "text": doc,
                        "metadata": metadata,
                        "similarity": round(similarity, 4),
                        "source": metadata.get("source", "unknown"),
                        "section": metadata.get("section", "unknown"),
                        "category": metadata.get("category", "unknown"),
                    })

            logger.info(f"Search for '{query[:50]}...': {len(formatted)} results found")
            return formatted

        except Exception as e:
            logger.error(f"Search error: {e}")
            return []

    def search_for_agent(
        self,
        query: str,
        agent_type: str,
        top_k: int = 3,
    ) -> str:
        """
        Search and return formatted context string for an agent.
        Maps agent types to relevant document categories.

        Args:
            query: User query
            agent_type: Agent type (customer_service, fraud_detection, etc.)
            top_k: Number of results

        Returns:
            Formatted string with relevant policy information
        """
        # Map agent types to relevant document categories
        agent_category_map = {
            "customer_service": [None],  # Search all
            "fraud_detection": ["Fraud Security"],
            "loan_officer": ["Loan Policies"],
            "financial_advisor": ["Fees Charges", "Faq"],
            "kyc": ["Kyc Policies"],
        }

        categories = agent_category_map.get(agent_type, [None])
        all_results = []

        for category in categories:
            results = self.search(query, top_k=top_k, category_filter=category)
            all_results.extend(results)

        if not all_results:
            return "No relevant policy information found."

        # Sort by similarity and take top results
        all_results.sort(key=lambda x: x["similarity"], reverse=True)
        top_results = all_results[:top_k]

        # Format as context string
        context_parts = ["Relevant Bank Policies:"]
        for i, result in enumerate(top_results, 1):
            context_parts.append(
                f"\n[Policy {i}] (Source: {result['source']}, "
                f"Section: {result['section']}, "
                f"Relevance: {result['similarity']:.0%})"
            )
            context_parts.append(result["text"])

        return "\n".join(context_parts)

    def get_stats(self) -> dict:
        """Get vector store statistics."""
        self._init_client()

        count = self._collection.count()

        return {
            "collection_name": settings.vector_store.collection_name,
            "total_documents": count,
            "persist_directory": settings.vector_store.persist_directory,
            "is_initialized": self._is_initialized,
        }

    def clear(self):
        """Clear all data from the vector store."""
        self._init_client()
        self._client.delete_collection(settings.vector_store.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=settings.vector_store.collection_name,
        )
        logger.info("🗑️ Vector store cleared")


# Singleton
vector_store = VectorStore()