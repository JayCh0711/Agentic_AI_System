"""
KYC (Know Your Customer) Tools — Document verification, status checks.
Used by: KYC Agent.
"""

from typing import Optional
from datetime import date, datetime

from database.db_manager import db_manager
from database.models import KYCStatus
from utils.logger import get_tool_logger

logger = get_tool_logger("kyc")


def get_kyc_status(customer_id: str) -> dict:
    """
    Get KYC verification status for a customer.

    Args:
        customer_id: Customer ID

    Returns:
        Dict with KYC status and document details
    """
    try:
        customer = db_manager.get_customer(customer_id)
        if not customer:
            return {"error": f"Customer {customer_id} not found"}

        kyc_docs = db_manager.get_customer_kyc(customer_id)

        if not kyc_docs:
            return {
                "customer_id": customer_id,
                "customer_name": customer.full_name,
                "overall_status": "NOT_STARTED",
                "documents": [],
                "message": "No KYC documents on file. Please submit required documents.",
                "required_documents": _get_required_documents(),
            }

        doc_list = []
        all_verified = True
        has_pending = False

        for doc in kyc_docs:
            is_expired = False
            if doc.expiry_date and doc.expiry_date < date.today():
                is_expired = True

            status = doc.status.value
            if is_expired and status == "verified":
                status = "expired"
                all_verified = False

            if doc.status != KYCStatus.VERIFIED:
                all_verified = False
            if doc.status == KYCStatus.PENDING:
                has_pending = True

            doc_list.append({
                "document_id": doc.document_id,
                "type": doc.document_type,
                "document_number": _mask_document_number(doc.document_number),
                "status": status,
                "issued_date": str(doc.issued_date) if doc.issued_date else "N/A",
                "expiry_date": str(doc.expiry_date) if doc.expiry_date else "N/A",
                "is_expired": is_expired,
                "verified_by": doc.verified_by or "N/A",
                "verified_at": doc.verified_at.strftime("%Y-%m-%d") if doc.verified_at else "N/A",
                "notes": doc.verification_notes or "",
            })

        # Determine overall status
        if all_verified:
            overall_status = "FULLY_VERIFIED"
        elif has_pending:
            overall_status = "PENDING_REVIEW"
        else:
            overall_status = "INCOMPLETE"

        # Check what's missing
        submitted_types = {doc.document_type for doc in kyc_docs}
        required = {"passport", "drivers_license", "ssn"}
        missing = required - submitted_types

        return {
            "customer_id": customer_id,
            "customer_name": customer.full_name,
            "overall_status": overall_status,
            "total_documents": len(doc_list),
            "verified_count": sum(1 for d in doc_list if d["status"] == "verified"),
            "pending_count": sum(1 for d in doc_list if d["status"] == "pending"),
            "expired_count": sum(1 for d in doc_list if d["is_expired"]),
            "documents": doc_list,
            "missing_documents": list(missing) if missing else [],
            "next_steps": _get_next_steps(overall_status, missing),
        }
    except Exception as e:
        logger.error(f"Error fetching KYC status: {e}")
        return {"error": str(e)}


def verify_document(document_id: str) -> dict:
    """
    Check verification details for a specific document.

    Args:
        document_id: KYC Document ID (e.g., 'KYC00001')

    Returns:
        Dict with document details
    """
    try:
        # Search through all customers' KYC docs
        all_customers = db_manager.get_all_customers()

        for customer in all_customers:
            docs = db_manager.get_customer_kyc(customer.customer_id)
            for doc in docs:
                if doc.document_id == document_id:
                    is_expired = False
                    if doc.expiry_date and doc.expiry_date < date.today():
                        is_expired = True

                    return {
                        "document_id": doc.document_id,
                        "customer_id": customer.customer_id,
                        "customer_name": customer.full_name,
                        "document_type": doc.document_type,
                        "document_number": _mask_document_number(doc.document_number),
                        "status": doc.status.value,
                        "is_expired": is_expired,
                        "issued_date": str(doc.issued_date) if doc.issued_date else "N/A",
                        "expiry_date": str(doc.expiry_date) if doc.expiry_date else "N/A",
                        "verified_by": doc.verified_by or "Not yet verified",
                        "verified_at": doc.verified_at.strftime("%Y-%m-%d") if doc.verified_at else "N/A",
                        "notes": doc.verification_notes or "No notes",
                    }

        return {"error": f"Document {document_id} not found"}

    except Exception as e:
        logger.error(f"Error verifying document: {e}")
        return {"error": str(e)}


def get_kyc_requirements(customer_id: str) -> dict:
    """
    Get what KYC documents are still needed.

    Args:
        customer_id: Customer ID

    Returns:
        Dict with requirements checklist
    """
    try:
        customer = db_manager.get_customer(customer_id)
        if not customer:
            return {"error": f"Customer {customer_id} not found"}

        kyc_docs = db_manager.get_customer_kyc(customer_id)
        submitted_types = set()
        verified_types = set()

        for doc in kyc_docs:
            submitted_types.add(doc.document_type)
            if doc.status == KYCStatus.VERIFIED:
                # Check not expired
                if not doc.expiry_date or doc.expiry_date >= date.today():
                    verified_types.add(doc.document_type)

        required_docs = _get_required_documents()

        checklist = []
        for doc in required_docs:
            doc_type = doc["type"]
            if doc_type in verified_types:
                status = "✅ Verified"
            elif doc_type in submitted_types:
                status = "⏳ Submitted (Pending Review)"
            else:
                status = "❌ Not Submitted"

            checklist.append({
                "document": doc["name"],
                "type": doc_type,
                "required": doc["required"],
                "status": status,
            })

        all_required_verified = all(
            doc_type in verified_types
            for doc_type in ["passport", "ssn"]  # Minimum required
        )

        return {
            "customer_id": customer_id,
            "customer_name": customer.full_name,
            "kyc_complete": all_required_verified,
            "checklist": checklist,
            "message": "KYC verification is complete!" if all_required_verified
                       else "Please submit missing documents to complete KYC.",
        }
    except Exception as e:
        logger.error(f"Error fetching KYC requirements: {e}")
        return {"error": str(e)}


def _mask_document_number(doc_number: str) -> str:
    """Mask document number for security."""
    if not doc_number or len(doc_number) <= 4:
        return "****"
    return "*" * (len(doc_number) - 4) + doc_number[-4:]


def _get_required_documents() -> list[dict]:
    """Return list of required KYC documents."""
    return [
        {"type": "passport", "name": "Passport", "required": True},
        {"type": "drivers_license", "name": "Driver's License", "required": True},
        {"type": "ssn", "name": "Social Security Number", "required": True},
        {"type": "utility_bill", "name": "Utility Bill (Address Proof)", "required": False},
    ]


def _get_next_steps(status: str, missing_docs: set) -> list[str]:
    """Get next steps based on KYC status."""
    steps = []

    if status == "FULLY_VERIFIED":
        steps.append("Your KYC is complete. No action needed.")
    elif status == "PENDING_REVIEW":
        steps.append("Your documents are under review. Expected completion: 2-3 business days.")
        steps.append("You will receive an email notification once verified.")
    elif status == "INCOMPLETE":
        if missing_docs:
            steps.append(f"Please submit: {', '.join(missing_docs)}")
        steps.append("Visit your nearest branch or upload documents via mobile app.")
        steps.append("Ensure all documents are clear, valid, and not expired.")

    return steps