"""Turning a classified document into a row, or into evidence for one."""

import secrets
from datetime import date

from .recipients import UNKNOWN, RecipientBook
from .schema import (
    DocumentType,
    ExpenseRecord,
    ExtractedExpense,
    evidence_for,
    new_expense_id,
    round_up_to_k_idr,
)


def build_expense(
    incoming: ExtractedExpense,
    document_type: DocumentType,
    recipients: RecipientBook,
    message_url: str | None,
    received_on: date,
    comment: str = "",
) -> ExpenseRecord:
    """A new row. The k IDR figure is computed here, never by the classifier."""
    exact = incoming.amount_idr
    if exact is None:
        raise ValueError(
            f"{incoming.currency.value} cannot be written to an IDR sheet without a rate"
        )
    evidence = evidence_for(document_type)
    # The expense date is the day the money left the bank account, so only a
    # transfer receipt can establish it. A bill on its own is dated by the day
    # it reached the group, and a transfer arriving later corrects that.
    paid_on = incoming.parsed_date if evidence.transfer else None
    expense_date = paid_on or received_on
    return ExpenseRecord(
        expense_id=new_expense_id(expense_date, secrets.token_hex(3)),
        expense_date=expense_date,
        category_1=incoming.category_1,
        category_2=incoming.category_2,
        category_3=incoming.category_3,
        description=incoming.description,
        # Whoever this document names. Only a second document can reveal that
        # the payment was a reimbursement rather than a purchase.
        vendor=recipients.canonical(incoming.recipient),
        reimbursed_to="",
        bill_sent=evidence.bill,
        transfer_sent=evidence.transfer,
        amount_k_idr=round_up_to_k_idr(exact),
        comment=comment,
        # A bill has no reference number, so one read off a bill is a misreading
        # and must not be stored: it is the key the duplicate check trusts most.
        transfer_txn_id=incoming.transfer_txn_id if evidence.transfer else None,
        bill_photo_url=message_url if evidence.bill else None,
        transfer_photo_url=message_url if evidence.transfer else None,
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
    arriving = evidence_for(document_type)
    named = recipients.canonical(incoming.recipient)
    # A name that matches neither party on the row is the other side of the
    # transaction rather than a correction of what is already there.
    is_new_party = named != UNKNOWN and not any(
        recipients.same(named, party) for party in existing.parties
    )

    if arriving.bill and not existing.bill_sent:
        updates["bill_sent"] = True
        updates["bill_photo_url"] = message_url or existing.bill_photo_url
        # The bill is the better authority on what was bought, so a detail it
        # supplies fills a gap the transfer could not.
        if existing.category_3 is None and incoming.category_3 is not None:
            updates["category_3"] = incoming.category_3
        # The row was created from a transfer, so its vendor is really whoever
        # received the money. A bill naming someone else makes that a
        # reimbursement, and the bill is the better authority on the vendor.
        if is_new_party:
            updates["vendor"] = named
            if not existing.reimbursed_to and existing.vendor != UNKNOWN:
                updates["reimbursed_to"] = existing.vendor

    if arriving.transfer and not existing.transfer_sent:
        updates["transfer_sent"] = True
        updates["transfer_photo_url"] = message_url or existing.transfer_photo_url
        if incoming.transfer_txn_id and not existing.transfer_txn_id:
            updates["transfer_txn_id"] = incoming.transfer_txn_id
        # Paying someone other than the vendor is a reimbursement.
        if is_new_party:
            updates["reimbursed_to"] = named
        # Until now the date was the day the bill was sent. This is the outflow.
        if incoming.parsed_date is not None:
            updates["expense_date"] = incoming.parsed_date

    return existing.model_copy(update=updates)


def settle_with_transfer(
    existing: ExpenseRecord,
    incoming: ExtractedExpense,
    message_url: str | None,
    recipients: RecipientBook,
) -> ExpenseRecord:
    """One of several bills paid off by a single transfer.

    The transfer's amount is the total of them all, so unlike an ordinary merge
    the amount on each row must be left exactly as its own bill stated it.
    """
    merged = merge_evidence(
        existing, incoming, DocumentType.TRANSFER_RECEIPT, message_url, recipients
    )
    return merged.model_copy(
        update={"comment": _note(merged.comment, "settled together with other bills")}
    )


def _note(comment: str, addition: str) -> str:
    """Append to the comment without repeating or clobbering what is there."""
    if addition in comment:
        return comment
    return f"{comment}; {addition}" if comment else addition
