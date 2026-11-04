"""Turning a classified document into a row, or into evidence for one."""

import secrets
from datetime import date

from .recipients import RecipientBook
from .schema import (
    DocStatus,
    DocumentType,
    ExpenseRecord,
    ExtractedExpense,
    ReviewStatus,
    doc_status_for,
    new_expense_id,
    round_up_to_k_idr,
)


def build_expense(
    incoming: ExtractedExpense,
    document_type: DocumentType,
    recipients: RecipientBook,
    message_url: str | None,
    review_status: ReviewStatus = ReviewStatus.AUTO_CONFIRMED,
    today: date | None = None,
) -> ExpenseRecord:
    """A new row. The k IDR figure is computed here, never by the classifier."""
    exact = incoming.amount_idr
    if exact is None:
        raise ValueError(
            f"{incoming.currency.value} cannot be written to an IDR sheet without a rate"
        )
    doc_status = doc_status_for(document_type)
    return ExpenseRecord(
        expense_id=new_expense_id(
            incoming.parsed_date or today or date.today(), secrets.token_hex(3)
        ),
        expense_date=incoming.parsed_date,
        category_1=incoming.category_1,
        category_2=incoming.category_2,
        description=incoming.description,
        recipient=recipients.canonical(incoming.recipient),
        amount_k_idr=round_up_to_k_idr(exact),
        amount_idr_exact=exact,
        currency=incoming.currency,
        original_amount=None,
        payment_method=incoming.payment_method,
        doc_status=doc_status,
        # A bill has no reference number, so one read off a bill is a misreading
        # and must not be stored: it is the key the duplicate check trusts most.
        transfer_txn_id=incoming.transfer_txn_id if doc_status.has_transfer_evidence else None,
        bill_photo_url=message_url if doc_status.has_bill_evidence else None,
        transfer_photo_url=message_url if doc_status.has_transfer_evidence else None,
        review_status=review_status,
    )


def merge_evidence(
    existing: ExpenseRecord,
    incoming: ExtractedExpense,
    document_type: DocumentType,
    message_url: str | None,
) -> ExpenseRecord:
    """Add a second document to an expense we already hold.

    Only the missing evidence is filled in. The figures on the first document
    stand, because overwriting a bill's total with a transfer amount would
    silently rewrite history when the two legitimately differ.
    """
    updates: dict[str, object] = {}
    arriving = doc_status_for(document_type)

    if arriving.has_bill_evidence and not existing.has_bill:
        updates["bill_photo_url"] = message_url or existing.bill_photo_url
    if arriving.has_transfer_evidence and not existing.has_transfer:
        updates["transfer_photo_url"] = message_url or existing.transfer_photo_url
        if incoming.transfer_txn_id and not existing.transfer_txn_id:
            updates["transfer_txn_id"] = incoming.transfer_txn_id

    has_bill = existing.has_bill or arriving.has_bill_evidence
    has_transfer = existing.has_transfer or arriving.has_transfer_evidence
    if has_bill and has_transfer:
        updates["doc_status"] = DocStatus.BILL_AND_TRANSFER
    elif has_bill:
        updates["doc_status"] = DocStatus.BILL_ONLY
    else:
        updates["doc_status"] = DocStatus.TRANSFER_ONLY

    # An expense with both documents has been corroborated from two sides, so a
    # row that was only ever auto-confirmed is now better evidenced than before.
    if existing.expense_date is None and incoming.parsed_date is not None:
        updates["expense_date"] = incoming.parsed_date

    return existing.model_copy(update=updates)
