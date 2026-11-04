"""Deciding whether a document belongs to an expense we already have.

This is the problem the service exists for, and it is a matching problem rather
than a duplicate check. A bill and the transfer receipt that settles it are two
documents describing one expense; they arrive as separate messages, sometimes
days apart, and their amounts need not agree, because one transfer can settle
two bills and one bill can be paid in instalments.

So there are four answers, not two: this is new, this completes something we
have, this is something we already have, or this needs a person. The last one
is not a failure. Being asked about a genuinely ambiguous photo is cheap; a
wrong expense in the books is not.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import StrEnum

from .recipients import RecipientBook
from .schema import DocumentType, ExpenseRecord, ExtractedExpense, round_up_to_k_idr

DATE_WINDOW = timedelta(days=7)

# A bill total and the transfer that settles it can differ by rounding or a
# small fee. Close but unequal is a question, never an automatic match.
TOLERANCE_K_IDR = 2

_TXN_NOISE = re.compile(r"[^A-Za-z0-9]+")


class MatchKind(StrEnum):
    NEW = "new"
    ENRICH = "enrich"
    DUPLICATE = "duplicate"
    ASK = "ask"


@dataclass(frozen=True)
class Match:
    kind: MatchKind
    reason: str
    expense: ExpenseRecord | None = None
    candidates: list[ExpenseRecord] = field(default_factory=list)


def normalise_txn(txn_id: str | None) -> str:
    """Punctuation and spacing vary between screenshots of the same reference."""
    if not txn_id:
        return ""
    return _TXN_NOISE.sub("", txn_id).upper()


def _amount_k(incoming: ExtractedExpense) -> int | None:
    exact = incoming.amount_idr
    return None if exact is None else round_up_to_k_idr(exact)


def _within_window(left: date | None, right: date | None) -> bool:
    """An undated document cannot be ruled in or out on its date."""
    if left is None or right is None:
        return True
    return abs(left - right) <= DATE_WINDOW


def find_match(
    incoming: ExtractedExpense,
    document_type: DocumentType,
    existing: Sequence[ExpenseRecord],
    recipients: RecipientBook,
) -> Match:
    incoming_k = _amount_k(incoming)
    incoming_date = incoming.parsed_date

    # The transaction id on a transfer receipt identifies the payment itself, so
    # it settles the question outright. This is the case the spreadsheet's
    # Uncertainties sheet already records being resolved by hand: "same
    # screenshot, exactly the same transaction-id, I only put it once".
    #
    # Restricted to documents that actually evidence a payment. Bills carry no
    # reference, so a reference read off one is a misreading, and this rule
    # overrides amount, date and recipient: acting on a bad id would merge two
    # unrelated expenses.
    documents_a_payment = document_type in (
        DocumentType.TRANSFER_RECEIPT,
        DocumentType.BILL_AND_RECEIPT,
    )
    incoming_txn = normalise_txn(incoming.transfer_txn_id) if documents_a_payment else ""
    if incoming_txn:
        for candidate in existing:
            if normalise_txn(candidate.transfer_txn_id) == incoming_txn:
                return Match(
                    MatchKind.DUPLICATE,
                    f"transaction {incoming.transfer_txn_id} is already recorded "
                    f"as {candidate.expense_id}",
                    expense=candidate,
                )

    if incoming_k is None:
        return Match(
            MatchKind.ASK,
            f"the amount is in {incoming.currency.value}, which the sheet does not total",
            candidates=list(existing),
        )

    same_party = [
        candidate
        for candidate in existing
        if recipients.same(candidate.recipient, incoming.recipient)
        and _within_window(candidate.expense_date, incoming_date)
    ]
    equal = [c for c in same_party if c.amount_k_idr == incoming_k]
    close = [
        c
        for c in same_party
        if c.amount_k_idr != incoming_k and abs(c.amount_k_idr - incoming_k) <= TOLERANCE_K_IDR
    ]

    if document_type is DocumentType.TRANSFER_RECEIPT:
        decision = _match_transfer(incoming_k, equal)
    elif document_type is DocumentType.BILL:
        decision = _match_bill(equal)
    else:
        decision = None

    if decision is not None:
        return decision

    if close:
        nearest = min(close, key=lambda c: abs(c.amount_k_idr - incoming_k))
        return Match(
            MatchKind.ASK,
            f"{incoming_k} k IDR is within {TOLERANCE_K_IDR} of {nearest.expense_id} "
            f"({nearest.amount_k_idr} k IDR, same recipient) but not equal to it",
            candidates=close,
        )

    return Match(MatchKind.NEW, "nothing on file matches this recipient, amount and date")


def _match_transfer(incoming_k: int, equal: list[ExpenseRecord]) -> Match | None:
    """A receipt completes a bill we are holding, or raises a question."""
    awaiting = [c for c in equal if not c.has_transfer]
    if len(awaiting) == 1:
        return Match(
            MatchKind.ENRICH,
            f"settles {awaiting[0].expense_id}, which had a bill but no transfer",
            expense=awaiting[0],
        )
    if len(awaiting) > 1:
        return Match(
            MatchKind.ASK,
            f"{len(awaiting)} unpaid expenses have this recipient and amount, "
            "so which one this receipt settles is not clear",
            candidates=awaiting,
        )

    settled = [c for c in equal if c.has_transfer]
    if settled:
        return Match(
            MatchKind.ASK,
            f"{settled[0].expense_id} has the same recipient and amount and already has a "
            "transfer receipt with a different reference, so this is either a second "
            "instalment or the same payment documented twice",
            candidates=settled,
        )
    return None


def _match_bill(equal: list[ExpenseRecord]) -> Match | None:
    """A bill completes a transfer we have, or may be the same bill again."""
    awaiting = [c for c in equal if not c.has_bill]
    if len(awaiting) == 1:
        return Match(
            MatchKind.ENRICH,
            f"documents {awaiting[0].expense_id}, which had a transfer but no bill",
            expense=awaiting[0],
        )
    if len(awaiting) > 1:
        return Match(
            MatchKind.ASK,
            f"{len(awaiting)} expenses have this recipient and amount and no bill yet",
            candidates=awaiting,
        )

    documented = [c for c in equal if c.has_bill]
    if documented:
        # Bills carry no reference number, so an identical second bill cannot be
        # told apart from two identical purchases on one day, which does happen
        # with construction materials.
        return Match(
            MatchKind.ASK,
            f"{documented[0].expense_id} already has a bill for the same recipient, amount "
            "and date, so this is either that bill again or a second identical purchase",
            candidates=documented,
        )
    return None
