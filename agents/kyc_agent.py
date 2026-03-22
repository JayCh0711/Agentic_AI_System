"""
KYC Agent — Document verification, identity checks, KYC status.
Uses tools for KYC data and RAG for KYC policy context.
"""

from agents.base_agent import BaseAgent
from agents.state import AgentState
from tools.kyc_tools import get_kyc_status, get_kyc_requirements, verify_document
from tools.account_tools import get_customer_profile
from models.llm_provider import llm_provider, banking_prompts
from utils.logger import get_agent_logger

logger = get_agent_logger("kyc")


class KYCAgent(BaseAgent):
    """Handles KYC verification, document status, identity checks."""

    def __init__(self):
        super().__init__(
            name="kyc",
            description="Handles KYC verification, document status, identity requirements"
        )

    def process(self, state: AgentState) -> AgentState:
        """
        Process KYC-related query.
        LangGraph NODE function.
        """
        query = state.get("sanitized_query", "") or state.get("user_query", "")
        customer_id = state.get("customer_id", "")
        query_lower = query.lower()

        self.logger.info(f"KYC query for {customer_id}: {query[:80]}")
        state["agent_name"] = "KYC Verification Agent"

        try:
            # Step 1: Get customer profile
            profile = get_customer_profile(customer_id)
            if "error" in profile:
                state["response"] = f"Customer {customer_id} not found."
                state["error"] = profile["error"]
                return state

            # Step 2: Get existing tool results (includes RAG context)
            tool_results = state.get("tool_results", {})
            tool_results["customer_profile"] = profile

            # Step 3: Get KYC status
            kyc_status = get_kyc_status(customer_id)
            tool_results["kyc_status"] = kyc_status

            # Step 4: Get requirements
            requirements = get_kyc_requirements(customer_id)
            tool_results["kyc_requirements"] = requirements

            # Step 5: Check specific document if mentioned in query or entities
            entities = state.get("entities", {})

            # Look for KYC document IDs in entities
            for key in ["complaint_ids", "transaction_ids"]:
                for doc_id in entities.get(key, []):
                    if doc_id.upper().startswith("KYC"):
                        doc_details = verify_document(doc_id)
                        tool_results[f"document_{doc_id}"] = doc_details

            # Check for document type mentions in query
            doc_type_found = self._detect_document_type(query_lower)
            if doc_type_found:
                tool_results["queried_document_type"] = doc_type_found

            state["tool_results"] = tool_results

            # Step 6: Build document summary
            doc_summary = self._build_doc_summary(kyc_status)
            verification_status = kyc_status.get("overall_status", "UNKNOWN")

            # Step 7: Get RAG context (KYC policies)
            rag_context = self._get_rag_context(tool_results)

            # Step 8: Build combined context
            combined_docs = doc_summary
            if rag_context and rag_context != "No policy information available.":
                combined_docs += f"\n\nKYC Policies:\n{self._truncate(rag_context, 300)}"

            # Step 9: Generate response using LLM
            response = llm_provider.invoke_with_prompt_template(
                template=banking_prompts.KYC_VERIFICATION.template,
                variables={
                    "customer_name": profile.get("name", "Customer"),
                    "documents": self._truncate(combined_docs, 500),
                    "verification_status": verification_status,
                    "query": query,
                },
                system_message=(
                    "You are a KYC verification agent at a bank. "
                    "Help the customer understand their document verification status. "
                    "Be clear about what documents are verified, pending, or missing. "
                    "Reference specific KYC policies when relevant. "
                    "Provide specific next steps for the customer. "
                    "Keep under 120 words."
                )
            )

            state["response"] = response
            state["response_metadata"] = {
                "agent": self.name,
                "kyc_status": verification_status,
                "documents_count": kyc_status.get("total_documents", 0),
                "verified_count": kyc_status.get("verified_count", 0),
                "pending_count": kyc_status.get("pending_count", 0),
                "missing_docs": kyc_status.get("missing_documents", []),
                "has_rag_context": rag_context != "No policy information available.",
            }

        except Exception as e:
            self.logger.error(f"KYC processing error: {e}")
            state["response"] = (
                "I can help with your KYC verification. "
                "Please visit your nearest branch with valid ID documents, "
                "or upload them through our mobile app. "
                "Required documents: Passport/Driver's License, SSN, and Proof of Address."
            )
            state["error"] = str(e)

        return state

    # ─── HELPERS ─────────────────────────────────────────

    def _build_doc_summary(self, kyc_status: dict) -> str:
        """Build document summary string."""
        if not kyc_status or "documents" not in kyc_status:
            return "No documents on file."

        parts = []
        parts.append(f"Overall Status: {kyc_status.get('overall_status', 'Unknown')}")
        parts.append(f"Verified: {kyc_status.get('verified_count', 0)}")
        parts.append(f"Pending: {kyc_status.get('pending_count', 0)}")
        parts.append(f"Expired: {kyc_status.get('expired_count', 0)}")

        parts.append("\nDocuments:")
        for doc in kyc_status.get("documents", []):
            expired_tag = " [EXPIRED]" if doc.get("is_expired") else ""
            parts.append(
                f"  - {doc['type']}: {doc['status']}{expired_tag} "
                f"(expires: {doc.get('expiry_date', 'N/A')})"
            )

        missing = kyc_status.get("missing_documents", [])
        if missing:
            parts.append(f"\nMissing Documents: {', '.join(missing)}")

        next_steps = kyc_status.get("next_steps", [])
        if next_steps:
            parts.append("\nNext Steps:")
            for step in next_steps:
                parts.append(f"  → {step}")

        return "\n".join(parts)

    def _detect_document_type(self, query_lower: str) -> str:
        """Detect specific document type mentioned in query."""
        doc_keywords = {
            "passport": ["passport"],
            "drivers_license": ["driver", "driving", "license", "dl"],
            "ssn": ["ssn", "social security"],
            "utility_bill": ["utility", "bill", "address proof", "electric", "water"],
        }

        for doc_type, keywords in doc_keywords.items():
            if any(kw in query_lower for kw in keywords):
                return doc_type

        return ""


# Singleton
kyc_agent = KYCAgent()