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
from itertools import combinations

from .recipients import RecipientBook
from .schema import DocumentType, ExpenseRecord, ExtractedExpense, round_up_to_k_idr

DATE_WINDOW = timedelta(days=7)

# A bill and the transfer reimbursing it name different parties by design: the
# shop sold the fruit, a staff member was paid back for buying it. So the names
# cannot be required to agree, and the amount and date carry the match alone.
# That is weaker evidence, so it is given a tighter window; reimbursements here
# happen within a day or two, while a supplier's invoice may be paid later.
REIMBURSEMENT_WINDOW = timedelta(days=3)

# A bill total and the transfer that settles it can differ by rounding or a
# small fee. Close but unequal is a question, never an automatic match.
TOLERANCE_K_IDR = 2

_TXN_NOISE = re.compile(r"[^A-Za-z0-9]+")


# One transfer often reimburses several bills at once. Combinations are checked
# only up to this size, and only this many unpaid bills are considered, because
# the number of subsets grows fast and a coincidental sum becomes likelier the
# more of them there are to choose from.
MAX_BILLS_PER_TRANSFER = 6
MAX_UNPAID_CONSIDERED = 16

# When no combination of unpaid bills adds up to a transfer, the unpaid bills
# nearby may still be most of what it paid for, with one bill unreadable or not
# yet sent. Filing the transfer as its own expense then double-counts the whole
# batch, so it is worth a question instead. Only when the bills account for at
# least this much of the transfer: a transfer ten times the size of one stray
# unpaid bill is simply unrelated, and asking about it is noise.
BATCH_SHARE = 0.5


class MatchKind(StrEnum):
    NEW = "new"
    ENRICH = "enrich"
    SETTLE_MANY = "settle many"
    DUPLICATE = "duplicate"
    ASK = "ask"


@dataclass(frozen=True)
class Match:
    kind: MatchKind
    reason: str
    expense: ExpenseRecord | None = None
    candidates: list[ExpenseRecord] = field(default_factory=list)

    # Set only when a transfer overshoots every unpaid bill near it, and it is
    # what the question should actually ask for: the total of the bill nobody
    # could read. Carried as a number rather than left in the reason text so
    # that asking for it does not depend on matching a sentence.
    missing_k: int | None = None


def normalise_txn(txn_id: str | None) -> str:
    """Punctuation and spacing vary between screenshots of the same reference."""
    if not txn_id:
        return ""
    return _TXN_NOISE.sub("", txn_id).upper()


def _sums_to(total: int, transfer_k: int, bills: int) -> bool:
    """Whether a combination of bills accounts for a transfer.

    Every amount is rounded up to the next thousand before it is stored, so a
    combination of n bills carries up to n thousand of rounding that the single
    transfer does not, always upwards. The real batch of five came to 982 k
    against a transfer of 980 k with every figure read correctly, so a fixed
    tolerance of 2 admitted it only by luck and a sixth bill would have missed.
    """
    gap = total - transfer_k
    return -TOLERANCE_K_IDR <= gap <= bills + TOLERANCE_K_IDR


def _amount_k(incoming: ExtractedExpense) -> int | None:
    exact = incoming.amount_idr
    return None if exact is None else round_up_to_k_idr(exact)


def _within_window(left: date | None, right: date | None, window: timedelta) -> bool:
    """An undated document cannot be ruled in or out on its date."""
    if left is None or right is None:
        return True
    return abs(left - right) <= window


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

    # Agreeing on a name is corroboration, not a requirement, so it decides how
    # far apart the dates may be rather than whether to look at all.
    agreeing = {
        candidate.expense_id
        for candidate in existing
        if any(recipients.same(party, incoming.recipient) for party in candidate.parties)
    }
    nearby = [
        candidate
        for candidate in existing
        if _within_window(
            candidate.expense_date,
            incoming_date,
            DATE_WINDOW if candidate.expense_id in agreeing else REIMBURSEMENT_WINDOW,
        )
    ]
    equal = [c for c in nearby if c.amount_k_idr == incoming_k]

    if document_type is DocumentType.TRANSFER_RECEIPT:
        decision = (
            _match_transfer(equal, agreeing)
            or _match_several_bills(incoming_k, nearby)
            or _transfer_overshoots_the_bills(incoming_k, nearby)
        )
    elif document_type is DocumentType.BILL:
        decision = _match_bill(equal, agreeing)
    else:
        decision = None

    if decision is not None:
        return decision

    # Only worth raising for a party we recognise. Two unrelated expenses a few
    # thousand rupiah apart are not a question anyone wants to be asked.
    close = [
        c
        for c in nearby
        if c.expense_id in agreeing
        and c.amount_k_idr != incoming_k
        and abs(c.amount_k_idr - incoming_k) <= TOLERANCE_K_IDR
    ]
    if close:
        nearest = min(close, key=lambda c: abs(c.amount_k_idr - incoming_k))
        return Match(
            MatchKind.ASK,
            f"{incoming_k} k IDR is within {TOLERANCE_K_IDR} of {nearest.expense_id} "
            f"({nearest.amount_k_idr} k IDR, same recipient) but not equal to it",
            candidates=close,
        )

    return Match(MatchKind.NEW, "nothing on file matches this amount and date")


def _match_several_bills(incoming_k: int, nearby: Sequence[ExpenseRecord]) -> Match | None:
    """One transfer reimbursing a batch of bills at once.

    Five bills photographed separately become five rows, and the transfer that
    settles them matches none of them on its own. Left alone that files a sixth
    row for the full total, which is the one mistake that overstates a month.

    So a combination is looked for. Coincidental sums are likelier than
    coincidental single amounts, which is why nothing is settled unless exactly
    one combination fits.
    """
    unpaid = _unpaid(nearby)
    if len(unpaid) < 2:
        return None

    fits: list[tuple[ExpenseRecord, ...]] = []
    for size in range(2, min(MAX_BILLS_PER_TRANSFER, len(unpaid)) + 1):
        for combination in combinations(unpaid, size):
            total = sum(c.amount_k_idr for c in combination)
            if _sums_to(total, incoming_k, size):
                fits.append(combination)
        if fits:
            # Smaller combinations are the likelier reading, so once a size
            # fits there is no point considering larger ones: adding a bill
            # worth nothing is not a different answer.
            break

    if not fits:
        return None
    if len(fits) > 1:
        return Match(
            MatchKind.ASK,
            f"{incoming_k} k IDR is the total of {len(fits)} different sets of unpaid "
            "bills, so which ones it settles is not clear",
            candidates=sorted(
                {c.expense_id: c for fit in fits for c in fit}.values(),
                key=lambda c: c.expense_id,
            ),
        )

    chosen = list(fits[0])
    return Match(
        MatchKind.SETTLE_MANY,
        f"settles {len(chosen)} unpaid bills totalling {incoming_k} k IDR: "
        + ", ".join(c.expense_id for c in chosen),
        candidates=chosen,
    )


def _unpaid(nearby: Sequence[ExpenseRecord]) -> list[ExpenseRecord]:
    return sorted(
        (c for c in nearby if c.has_bill and not c.has_transfer),
        key=lambda c: c.expense_date or date.min,
        reverse=True,
    )[:MAX_UNPAID_CONSIDERED]


def _transfer_overshoots_the_bills(
    incoming_k: int, nearby: Sequence[ExpenseRecord]
) -> Match | None:
    """A transfer worth more than every unpaid bill near it put together.

    This is the shape a batch takes when one of its bills is missing, which is
    what a creased invoice the classifier gave up on leaves behind. Four legible
    bills came to 722 k against a transfer of 980 k, and with no combination
    fitting, the transfer would have been filed as a 980 k expense of its own on
    top of the four, overstating the month by the whole reimbursement.
    """
    unpaid = _unpaid(nearby)
    if not unpaid:
        return None
    total = sum(c.amount_k_idr for c in unpaid)
    if total >= incoming_k or total < incoming_k * BATCH_SHARE:
        return None
    return Match(
        MatchKind.ASK,
        f"this transfer of {incoming_k} k IDR is more than the {total} k IDR of all "
        f"{len(unpaid)} unpaid bills near it, so {incoming_k - total} k IDR is "
        "unaccounted for and one bill is probably missing or unreadable",
        candidates=unpaid,
        missing_k=incoming_k - total,
    )


def _how_matched(candidate: ExpenseRecord, agreeing: set[str]) -> str:
    """Why a candidate was believed, which is worth saying in the log."""
    if candidate.expense_id in agreeing:
        return "same recipient and amount"
    return "same amount and date, paid to someone else, so a reimbursement"


def _match_transfer(equal: list[ExpenseRecord], agreeing: set[str]) -> Match | None:
    """A receipt completes a bill we are holding, or raises a question."""
    awaiting = [c for c in equal if not c.has_transfer]
    if len(awaiting) == 1:
        one = awaiting[0]
        return Match(
            MatchKind.ENRICH,
            f"settles {one.expense_id}, which had a bill but no transfer "
            f"({_how_matched(one, agreeing)})",
            expense=one,
        )
    if len(awaiting) > 1:
        return Match(
            MatchKind.ASK,
            f"{len(awaiting)} unpaid expenses have this amount and date, "
            "so which one this receipt settles is not clear",
            candidates=awaiting,
        )

    # Restricted to a party we recognise. A transfer that merely costs the same
    # as an unrelated settled expense is not worth a question.
    settled = [c for c in equal if c.has_transfer and c.expense_id in agreeing]
    if settled:
        return Match(
            MatchKind.ASK,
            f"{settled[0].expense_id} has the same recipient and amount and already has a "
            "transfer receipt with a different reference, so this is either a second "
            "instalment or the same payment documented twice",
            candidates=settled,
        )
    return None


def _match_bill(equal: list[ExpenseRecord], agreeing: set[str]) -> Match | None:
    """A bill completes a transfer we have, or may be the same bill again."""
    awaiting = [c for c in equal if not c.has_bill]
    if len(awaiting) == 1:
        one = awaiting[0]
        return Match(
            MatchKind.ENRICH,
            f"documents {one.expense_id}, which had a transfer but no bill "
            f"({_how_matched(one, agreeing)})",
            expense=one,
        )
    if len(awaiting) > 1:
        return Match(
            MatchKind.ASK,
            f"{len(awaiting)} expenses have this amount and date and no bill yet",
            candidates=awaiting,
        )

    documented = [c for c in equal if c.has_bill and c.expense_id in agreeing]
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
