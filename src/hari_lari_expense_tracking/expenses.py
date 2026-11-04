"""Turning a classified document into a row, or into evidence for one."""

import secrets
from datetime import date

from .recipients import UNKNOWN, RecipientBook
from .schema import (
    DocStatus,
    DocumentType,
    ExpenseRecord,
    ExtractedExpense,
    PaymentMethod,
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
    received_on: date,
    review_status: ReviewStatus = ReviewStatus.AUTO_CONFIRMED,
) -> ExpenseRecord:
    """A new row. The k IDR figure is computed here, never by the classifier."""
    exact = incoming.amount_idr
    if exact is None:
        raise ValueError(
            f"{incoming.currency.value} cannot be written to an IDR sheet without a rate"
        )
    doc_status = doc_status_for(document_type)
    # The expense date is the day the money left the bank account, so only a
    # transfer receipt can establish it. A bill on its own is dated by the day
    # it reached the group, and a transfer arriving later corrects that.
    paid_on = incoming.parsed_date if doc_status.has_transfer_evidence else None
    expense_date = paid_on or received_on
    return ExpenseRecord(
        expense_id=new_expense_id(expense_date, secrets.token_hex(3)),
        expense_date=expense_date,
        category_1=incoming.category_1,
        category_2=incoming.category_2,
        description=incoming.description,
        # Whoever this document names. Only a second document can reveal that
        # the payment was a reimbursement rather than a purchase.
        vendor=recipients.canonical(incoming.recipient),
        reimbursed_to="",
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
    recipients: RecipientBook,
) -> ExpenseRecord:
    """Add a second document to an expense we already hold.

    Each document fills its own half of the row: the bill says what was bought
    and from whom, the transfer says when the money left and who received it.
    The totals are not touched, because overwriting a bill's amount with a
    transfer amount would silently rewrite history when the two legitimately
    differ, as they do when one transfer settles two bills.
    """
    updates: dict[str, object] = {}
    arriving = doc_status_for(document_type)
    named = recipients.canonical(incoming.recipient)
    # A name that matches neither party on the row is the other side of the
    # transaction rather than a correction of what is already there.
    is_new_party = named != UNKNOWN and not any(
        recipients.same(named, party) for party in existing.parties
    )

    if arriving.has_bill_evidence and not existing.has_bill:
        updates["bill_photo_url"] = message_url or existing.bill_photo_url
        # The row was created from a transfer, so its vendor is really whoever
        # received the money. A bill naming someone else makes that a
        # reimbursement, and the bill is the better authority on the vendor.
        if is_new_party:
            updates["vendor"] = named
            if not existing.reimbursed_to and existing.vendor != UNKNOWN:
                updates["reimbursed_to"] = existing.vendor

    if arriving.has_transfer_evidence and not existing.has_transfer:
        updates["transfer_photo_url"] = message_url or existing.transfer_photo_url
        if incoming.transfer_txn_id and not existing.transfer_txn_id:
            updates["transfer_txn_id"] = incoming.transfer_txn_id
        # Paying someone other than the vendor is a reimbursement.
        if is_new_party:
            updates["reimbursed_to"] = named
        # Until now the date was the day the bill was sent. This is the outflow.
        if incoming.parsed_date is not None:
            updates["expense_date"] = incoming.parsed_date
        if existing.payment_method is PaymentMethod.UNKNOWN:
            updates["payment_method"] = incoming.payment_method

    has_bill = existing.has_bill or arriving.has_bill_evidence
    has_transfer = existing.has_transfer or arriving.has_transfer_evidence
    if has_bill and has_transfer:
        updates["doc_status"] = DocStatus.BILL_AND_TRANSFER
    elif has_bill:
        updates["doc_status"] = DocStatus.BILL_ONLY
    else:
        updates["doc_status"] = DocStatus.TRANSFER_ONLY

    return existing.model_copy(update=updates)
