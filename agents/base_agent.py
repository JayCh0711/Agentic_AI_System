"""
Base Agent — Common functionality shared by all specialized agents.
"""

from typing import Optional
from utils.logger import get_agent_logger


class BaseAgent:
    """Base class for all banking agents."""

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
        self.logger = get_agent_logger(name)

    def _build_context_string(self, tool_results: dict) -> str:
        """Convert tool results dict to a readable string for LLM."""
        if not tool_results:
            return "No additional context available."

        parts = []
        for key, value in tool_results.items():
            if key == "rag_context":
                continue  # Handle RAG separately

            if isinstance(value, dict):
                items = []
                for k, v in value.items():
                    if k == "error":
                        continue
                    if isinstance(v, list):
                        items.append(f"  {k}: {len(v)} items")
                    else:
                        items.append(f"  {k}: {v}")
                parts.append(f"{key}:\n" + "\n".join(items))
            elif isinstance(value, list):
                parts.append(f"{key}: {len(value)} items")
            else:
                parts.append(f"{key}: {value}")

        return "\n".join(parts)

    def _get_rag_context(self, tool_results: dict) -> str:
        """Extract RAG context from tool results."""
        return tool_results.get("rag_context", "No policy information available.")

    def _build_full_context(self, tool_results: dict) -> str:
        """Build combined context: tool data + RAG policies."""
        data_context = self._build_context_string(tool_results)
        rag_context = self._get_rag_context(tool_results)

        return f"Customer Data:\n{data_context}\n\n{rag_context}"

    def _build_history_string(self, history: list) -> str:
        """Convert conversation history to string."""
        if not history:
            return "No previous conversation."

        parts = []
        for msg in history[-4:]:  # Last 4 messages only
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            parts.append(f"{role}: {content}")

        return "\n".join(parts)

    def _truncate(self, text: str, max_length: int = 300) -> str:
        """Truncate text to max length for LLM prompt."""
        if len(text) <= max_length:
            return text
        return text[:max_length] + "..."