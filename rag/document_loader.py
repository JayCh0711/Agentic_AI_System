"""
Document Loader — Loads, chunks, and processes banking knowledge base documents.
"""

import os
from pathlib import Path
from typing import Optional

from config.settings import settings
from utils.logger import get_logger

logger = get_logger("document_loader")


class TextChunk:
    """Represents a chunk of text with metadata."""

    def __init__(self, text: str, metadata: dict):
        self.text = text
        self.metadata = metadata

    def __repr__(self):
        return f"<TextChunk source={self.metadata.get('source', '?')} len={len(self.text)}>"


class DocumentLoader:
    """
    Loads text documents from knowledge_base directory,
    splits them into chunks for vector storage.
    """

    def __init__(
        self,
        knowledge_dir: Optional[str] = None,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
    ):
        self.knowledge_dir = Path(knowledge_dir or
            os.path.join(settings.project_root, "rag", "knowledge_base"))
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        logger.info(f"DocumentLoader initialized: {self.knowledge_dir}")

    def load_all_documents(self) -> list[TextChunk]:
        """
        Load all .txt files from the knowledge base directory.

        Returns:
            List of TextChunk objects
        """
        all_chunks = []

        if not self.knowledge_dir.exists():
            logger.warning(f"Knowledge base directory not found: {self.knowledge_dir}")
            return all_chunks

        txt_files = list(self.knowledge_dir.glob("*.txt"))
        logger.info(f"Found {len(txt_files)} documents in knowledge base")

        for file_path in txt_files:
            try:
                chunks = self._load_and_chunk_file(file_path)
                all_chunks.extend(chunks)
                logger.info(f"  Loaded {file_path.name}: {len(chunks)} chunks")
            except Exception as e:
                logger.error(f"  Error loading {file_path.name}: {e}")

        logger.info(f"Total chunks loaded: {len(all_chunks)}")
        return all_chunks

    def _load_and_chunk_file(self, file_path: Path) -> list[TextChunk]:
        """Load a single file and split into chunks."""
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Get document category from filename
        category = file_path.stem.replace("_", " ").title()
        source = file_path.name

        # Split by sections first (## headers)
        sections = self._split_by_sections(content)

        chunks = []
        for section_title, section_text in sections:
            # Further chunk if section is too large
            section_chunks = self._chunk_text(section_text)

            for i, chunk_text in enumerate(section_chunks):
                chunk_text = chunk_text.strip()
                if len(chunk_text) < 30:  # Skip tiny chunks
                    continue

                metadata = {
                    "source": source,
                    "category": category,
                    "section": section_title,
                    "chunk_index": i,
                    "total_chunks_in_section": len(section_chunks),
                }

                chunks.append(TextChunk(text=chunk_text, metadata=metadata))

        return chunks

    def _split_by_sections(self, content: str) -> list[tuple[str, str]]:
        """
        Split document by markdown-style headers (## or ###).

        Returns:
            List of (section_title, section_text) tuples
        """
        lines = content.split("\n")
        sections = []
        current_title = "General"
        current_lines = []

        for line in lines:
            if line.startswith("## ") or line.startswith("### "):
                # Save previous section
                if current_lines:
                    text = "\n".join(current_lines).strip()
                    if text:
                        sections.append((current_title, text))

                # Start new section
                current_title = line.lstrip("#").strip()
                current_lines = []
            else:
                current_lines.append(line)

        # Save last section
        if current_lines:
            text = "\n".join(current_lines).strip()
            if text:
                sections.append((current_title, text))

        # If no sections found, return entire content
        if not sections:
            sections = [("General", content)]

        return sections

    def _chunk_text(self, text: str) -> list[str]:
        """
        Split text into chunks of approximately chunk_size characters.
        Tries to split at sentence boundaries.
        """
        if len(text) <= self.chunk_size:
            return [text]

        chunks = []
        current_chunk = ""

        # Split by sentences (period, question mark, newline)
        sentences = []
        current_sentence = ""

        for char in text:
            current_sentence += char
            if char in ".!?\n" and len(current_sentence.strip()) > 10:
                sentences.append(current_sentence.strip())
                current_sentence = ""

        if current_sentence.strip():
            sentences.append(current_sentence.strip())

        # Build chunks from sentences
        for sentence in sentences:
            if len(current_chunk) + len(sentence) <= self.chunk_size:
                current_chunk += " " + sentence if current_chunk else sentence
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())

                # Handle overlap
                if self.chunk_overlap > 0 and current_chunk:
                    overlap = current_chunk[-self.chunk_overlap:]
                    current_chunk = overlap + " " + sentence
                else:
                    current_chunk = sentence

        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        return chunks

    def get_document_stats(self) -> dict:
        """Get statistics about the knowledge base."""
        if not self.knowledge_dir.exists():
            return {"error": "Knowledge base directory not found"}

        txt_files = list(self.knowledge_dir.glob("*.txt"))

        stats = {
            "directory": str(self.knowledge_dir),
            "total_files": len(txt_files),
            "files": [],
            "total_size_kb": 0,
        }

        for f in txt_files:
            size_kb = f.stat().st_size / 1024
            stats["files"].append({
                "name": f.name,
                "size_kb": round(size_kb, 1),
            })
            stats["total_size_kb"] += size_kb

        stats["total_size_kb"] = round(stats["total_size_kb"], 1)
        return stats


# Singleton
document_loader = DocumentLoader()