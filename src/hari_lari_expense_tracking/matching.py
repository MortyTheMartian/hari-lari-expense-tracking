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
from itertools import combinations, pairwise

from .categories import _SHARED, Category2
from .recipients import RecipientBook
from .schema import (
    DocumentType,
    ExpenseRecord,
    ExtractedExpense,
    is_a_share,
    is_dated_by_hand,
    is_ours,
    round_up_to_k_idr,
)

# How far apart in time two documents of one expense may be. Every limit on a
# date is one of these five, so the whole policy reads in one place and each
# limit has exactly one name.
#
#   DATE_WINDOW             same recipient on both: the name already corroborates
#                           the match, so the dates may drift.
#   REIMBURSEMENT_WINDOW    a different name: a bill and the transfer reimbursing
#                           it name different parties by design (the shop sold
#                           the fruit, a staff member was paid back for buying
#                           it), so amount and date carry the match alone. That
#                           is weaker evidence and gets a tighter window.
#   BATCH_WINDOW            bills in a batch: bought over several days and
#                           reimbursed whenever someone gets round to it, and a
#                           marketplace page dates its bill by a ship-by day or
#                           by the day the screenshot was sent.
#   SETTLEMENT_REACH        the furthest an exact amount is still worth a
#                           question. A nota is written when the plants are
#                           delivered and settled when someone gets round to
#                           paying: a gardener's bill for 830,000 was paid 23
#                           days later. Beyond a month the same round figure
#                           twice is likelier two purchases than one.
#   STATED_DATE_TOLERANCE   when a person typed the day a bill's transfer
#                           happened, a transfer dated further from it than this
#                           is a different payment.
DATE_WINDOW = timedelta(days=7)
REIMBURSEMENT_WINDOW = timedelta(days=3)
BATCH_WINDOW = timedelta(days=14)
SETTLEMENT_REACH = timedelta(days=30)
STATED_DATE_TOLERANCE = timedelta(days=1)

# A bill total and the transfer that settles it can differ by rounding or a
# small fee. Close but unequal is a question, never an automatic match.
TOLERANCE_K_IDR = 2

_TXN_NOISE = re.compile(r"[^A-Za-z0-9]+")


# One transfer often reimburses several bills at once. Combinations are checked
# only up to this size, and only this many unpaid bills are considered, because
# the number of subsets grows fast and a coincidental sum becomes likelier the
# more of them there are to choose from.
MAX_BILLS_PER_TRANSFER = 10

# Extra leniency for a bulk reimbursement, in thousandths of the transfer. 0.4%
# is about 4 k on a transfer of a million: enough for a fee or voucher drift,
# too little to make unrelated bills add up by chance.
BULK_SLACK_PER_MILLE = 4

MAX_UNPAID_CONSIDERED = 16

# When no combination of unpaid bills adds up to a transfer, the unpaid bills
# nearby may still be most of what it paid for, with one bill unreadable or not
# yet sent. Filing the transfer as its own expense then double-counts the whole
# batch, so it is worth a question instead. Only when the bills account for at
# least this much of the transfer: a transfer ten times the size of one stray
# unpaid bill is simply unrelated, and asking about it is noise.
BATCH_SHARE = 0.5

# A combination of this many bills or fewer gets no bulk slack at all, only the
# rounding that n bills genuinely carry. The slack exists for batches of five
# or six marketplace orders; for two bills a gap of 3 k is a coincidence, not a
# fee. 180 k + 297 k = 477 k once passed for a 474 k transfer.
SMALL_COMBINATION = 2

# Words that say nothing about what was bought.
_FILLER = frozenset(
    {"bill", "transfer", "payment", "paid", "receipt", "reimbursement", "for", "and", "the"}
)
_WORD = re.compile(r"[a-z]{4,}")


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

    # Set on a question that proposes settling `candidates` together, so a yes
    # means exactly that rather than filing the transfer as a row of its own.
    settles_together: bool = False

    # Set when the pair was made because the two documents arrived one right
    # after the other, which outranks a date or name that disagrees.
    adjacent: bool = False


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

    A bulk reimbursement is also looser than one bill in the other direction.
    It is typed or rounded by a person, may carry a bank or virtual-account fee,
    and marketplace totals shift by a few rupiah with vouchers. So a small
    share of the transfer is allowed on top, on either side. This is safe only
    because a match still needs exactly one combination to fit.
    """
    if bills <= SMALL_COMBINATION:
        slack = bills
    else:
        slack = bills + TOLERANCE_K_IDR + -(-transfer_k * BULK_SLACK_PER_MILLE // 1000)
    return abs(total - transfer_k) <= slack


def _words(text: str) -> set[str]:
    return set(_WORD.findall(text.casefold())) - _FILLER


def _linked(
    bill: ExpenseRecord,
    *,
    payee: str,
    category_2: Category2,
    description: str,
    recipients: RecipientBook,
) -> bool:
    """Whether a transfer plausibly pays this bill, beyond the amounts adding up.

    Any one of: the payee is a name on the bill, the transfer is categorised the
    same as the bill (a category shared by every kind of spend says nothing), or
    their descriptions share a word. A dairy wholesaler's "Fresh milk" is not
    linked to building materials by any of them.
    """
    if any(recipients.same(payee, party) for party in bill.parties):
        return True
    if category_2 == bill.category_2 and category_2 not in _SHARED:
        return True
    return bool(_words(description) & _words(f"{bill.description} {bill.vendor}"))


def _sent_just_before(
    bills: Sequence[ExpenseRecord],
    unpaid: Sequence[ExpenseRecord],
    message_number: int | None,
) -> bool:
    """Whether these bills are the unbroken run of unpaid bills sent right before a transfer.

    The newest within adjacent reach of the transfer, each within adjacent reach
    of the next, and no unpaid bill in between left out: a run that skips one
    is a subset that happens to add up, not the batch that was sent.
    """
    if message_number is None:
        return False
    sent = sorted(latest_message(bill) for bill in bills)
    if not sent[0] or sent[-1] >= message_number:
        return False
    if any(
        later - earlier > ADJACENT_MESSAGES for earlier, later in pairwise([*sent, message_number])
    ):
        return False
    chosen = {bill.expense_id for bill in bills}
    return not any(
        bill.expense_id not in chosen and sent[0] <= latest_message(bill) < message_number
        for bill in unpaid
    )


def _has_exact_transfer(
    bill: ExpenseRecord, rows: Sequence[ExpenseRecord], besides: str | None = None
) -> bool:
    """A transfer-only row of exactly this bill's amount sits near it.

    That is the likelier payment for the bill, whether it came before or after,
    so the bill is not drawn into a combination.
    """
    return any(
        row.expense_id not in (bill.expense_id, besides)
        and row.has_transfer
        and not row.has_bill
        and row.amount_k_idr == bill.amount_k_idr
        and _within_window(row.expense_date, bill.expense_date, BATCH_WINDOW)
        for row in rows
    )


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
    received_on: date | None = None,
    stated_on: date | None = None,
    caption: str = "",
    message_number: int | None = None,
) -> Match:
    """What a document is to the books, decided in one fixed order.

    1. The same transaction id: the payment is already recorded.
    2. An amount in a currency the sheet does not total: a person decides.
    3. Amount and date proximity: the exact-amount rows inside the date windows,
       a transfer settling several bills, then an exact amount further off.
    4. The messages just before this one (`_recent_decision`): the document sent
       a moment ago is the likeliest pair, whatever the dates and names say. It
       is taken only where it is surer than step 3 (see `_prefer`).
    5. An amount a few thousand off from the same recipient's: a question.
    6. Otherwise a new expense.

    A wrong merge is worse than a question, so anything ambiguous stops at 3, 4
    or 5 as a question and never as a guess.
    """
    incoming_k = _amount_k(incoming)

    # A handwritten nota often gives no day, and the day it was photographed is
    # the one thing we do know about it. Without that it has no date at all and
    # so cannot be ruled out of anything, which would let an undated bill merge
    # silently with a transfer of the same amount from any month.
    #
    # A day typed beside the photo comes first, as it does on the row. A
    # receipt re-sent a fortnight late with its real date in the caption has
    # to be weighed against the transfers of that fortnight, not of today.
    #
    # A date years from the day it was sent is a misreading (2022 for 2026), so
    # it counts for nothing and the day it was sent applies.
    incoming_date = stated_on or incoming.date_near(received_on) or received_on

    duplicate = _already_recorded(incoming, document_type, existing)
    if duplicate is not None:
        return duplicate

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

    by_date = _decide_by_date(
        incoming, incoming_k, incoming_date, document_type, existing, nearby, agreeing, recipients
    )
    by_recent = _recent_decision(
        incoming,
        incoming_k,
        incoming_date,
        document_type,
        existing,
        recipients,
        caption,
        message_number,
    )
    decision = _prefer(by_recent, by_date)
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


def _already_recorded(
    incoming: ExtractedExpense, document_type: DocumentType, existing: Sequence[ExpenseRecord]
) -> Match | None:
    """The transaction id on a transfer receipt identifies the payment itself.

    That settles the question outright. This is the case the spreadsheet's
    Uncertainties sheet already records being resolved by hand: "same
    screenshot, exactly the same transaction-id, I only put it once".

    Restricted to documents that actually evidence a payment. Bills carry no
    reference, so a reference read off one is a misreading, and this rule
    overrides amount, date and recipient: acting on a bad id would merge two
    unrelated expenses.
    """
    documents_a_payment = document_type in (
        DocumentType.TRANSFER_RECEIPT,
        DocumentType.BILL_AND_RECEIPT,
    )
    incoming_txn = normalise_txn(incoming.transfer_txn_id) if documents_a_payment else ""
    if not incoming_txn:
        return None
    for candidate in existing:
        if normalise_txn(candidate.transfer_txn_id) == incoming_txn:
            return Match(
                MatchKind.DUPLICATE,
                f"transaction {incoming.transfer_txn_id} is already recorded "
                f"as {candidate.expense_id}",
                expense=candidate,
            )
    return None


def _decide_by_date(
    incoming: ExtractedExpense,
    incoming_k: int,
    incoming_date: date | None,
    document_type: DocumentType,
    existing: Sequence[ExpenseRecord],
    nearby: Sequence[ExpenseRecord],
    agreeing: set[str],
    recipients: RecipientBook,
) -> Match | None:
    """Amount and date proximity: the rows inside the windows, then an exact amount further off."""
    equal = [c for c in nearby if c.amount_k_idr == incoming_k]

    if document_type is DocumentType.TRANSFER_RECEIPT:
        decision = (
            _match_transfer(equal, agreeing)
            or _match_several_bills(
                incoming_k,
                _within_batch_window(existing, incoming_date),
                incoming,
                recipients,
                existing,
            )
            or _transfer_overshoots_the_bills(incoming_k, nearby)
        )
    elif document_type is DocumentType.BILL:
        decision = _match_bill(equal, agreeing)
    else:
        decision = None

    if decision is None:
        decision = _the_other_half_further_off(
            incoming_k, incoming_date, document_type, existing, nearby
        )
    return decision


def _prefer(recent: Match | None, by_date: Match | None) -> Match | None:
    """The messages just before outrank a date or name that may have been misread.

    Tried after the date windows and allowed to firm up their question, never
    to overturn a confident answer: it replaces nothing, an adjacent pairing
    replaces a question, and a question about the very row the recent decision
    names is replaced by that decision.
    """
    if recent is None:
        return by_date
    if (
        by_date is None
        or (recent.adjacent and by_date.kind is MatchKind.ASK)
        or (
            by_date.kind is MatchKind.ASK
            and recent.kind in (MatchKind.ENRICH, MatchKind.ASK)
            and by_date.expense is not None
            and by_date.expense is recent.expense
        )
    ):
        return recent
    return by_date


# The sending pattern is a bill and its transfer one after the other, so the
# counterpart of a new document is among the last few messages. A bulk
# reimbursement is up to MAX_BILLS_PER_TRANSFER bills and the transfer, and each
# bill may bring a bot reply and an answer, so six bills take about twenty
# message numbers. Telegram numbers every message in the group, chatter and
# the bot's own replies included, so this is "the last twenty messages" and
# needs no clock. Further back than that, dates and names have to carry it.
RECENT_MESSAGES = 20

# Forwarded one right after the other is how these documents actually arrive,
# and in practice the document sent just before this one, with the same amount
# and the opposite kind, is its pair in all but a percent or two of cases. So
# that is enough to pair them outright, with no name, caption or category to
# corroborate it. Six message numbers is "the last few": a bot reply or a bit of
# chatter may sit between the two, a bill or two more may not.
ADJACENT_MESSAGES = 6


def latest_message(row: ExpenseRecord) -> int:
    return max(_message_number(row.bill_photo_url), _message_number(row.transfer_photo_url))


def _is_recent(
    row: ExpenseRecord, message_number: int | None, within: int = RECENT_MESSAGES
) -> bool:
    latest = latest_message(row)
    if message_number is None or not latest or latest == message_number:
        return False
    return abs(message_number - latest) <= within


# How many neighbours the classifier is shown. Three is a bill, its transfer and
# one stray; more only spends tokens on rows that cannot be this photo's twin.
NEIGHBOURS_SHOWN = 3


def recent_neighbours(
    existing: Sequence[ExpenseRecord], message_number: int | None
) -> list[ExpenseRecord]:
    """The rows from the last few messages that are still waiting for their other half.

    What the classifier is shown before it reads a photo, so that the two halves
    of one expense come out categorised and described alike. Nothing is decided
    here: whether this photo really is the other half is `find_match`'s call, made
    afterwards on what the classifier read. Nearest first.
    """
    waiting = [
        row
        for row in existing
        if is_ours(row.expense_id)
        and _is_recent(row, message_number, ADJACENT_MESSAGES)
        and row.has_bill != row.has_transfer
        and not is_a_share(row.comment)
    ]
    waiting.sort(key=lambda row: abs((message_number or 0) - latest_message(row)))
    return waiting[:NEIGHBOURS_SHOWN]


def _caption_names(caption: str, party: str, recipients: RecipientBook) -> bool:
    """Whether a caption such as "Bill for I Wayan Test" names this party."""
    words = normalise_words(caption)
    for start in range(len(words)):
        for stop in range(start + 1, min(start + 6, len(words)) + 1):
            span = " ".join(words[start:stop])
            if len(span) >= 4 and recipients.same(span, party):
                return True
    return False


def normalise_words(text: str) -> list[str]:
    return re.sub(r"[^\w\s]+", " ", text).casefold().split()


def _reasons_related(
    row: ExpenseRecord,
    incoming: ExtractedExpense,
    caption: str,
    recipients: RecipientBook,
) -> list[str]:
    """What, beyond the amount, ties a recent row to the document in hand."""
    reasons: list[str] = []
    if any(_caption_names(caption, party, recipients) for party in row.parties):
        reasons.append("the caption names its payee")
    if any(recipients.same(incoming.recipient, party) for party in row.parties):
        reasons.append("same recipient")
    if incoming.category_2 == row.category_2 and incoming.category_2 not in _SHARED:
        reasons.append("same category")
    if _words(incoming.description) & _words(f"{row.description} {row.vendor}"):
        reasons.append("related description")
    return reasons


def _recent_decision(
    incoming: ExtractedExpense,
    incoming_k: int,
    incoming_date: date | None,
    document_type: DocumentType,
    existing: Sequence[ExpenseRecord],
    recipients: RecipientBook,
    caption: str,
    message_number: int | None,
) -> Match | None:
    """Reconcile against the unpaid counterparts of the last few messages.

    Both directions, since the order varies: a bill against recent
    transfer-only rows, a transfer against recent bill-only rows, and a
    transfer against several recent bills. A match here ignores how far apart
    the dates are, so it is paired outright only when the link is strong and
    the dates are not far apart; otherwise it is a question, never a new row.
    """
    if message_number is None or document_type not in (
        DocumentType.TRANSFER_RECEIPT,
        DocumentType.BILL,
    ):
        return None
    recent = [
        row for row in existing if is_ours(row.expense_id) and _is_recent(row, message_number)
    ]
    waiting = [
        (row, _reasons_related(row, incoming, caption, recipients))
        for row in recent
        if row.amount_k_idr == incoming_k and _lacks_the_other_half(row, document_type)
    ]
    missing = _missing_half(document_type)

    # The document sent just before is the pair. Judged before the weaker
    # evidence, because adjacency needs none of it: a bill and its reimbursement
    # usually share no name, category or word, and the date on one of them is
    # often only the day it was photographed. Two candidates this close are a
    # real ambiguity and fall through to a question.
    adjacent = [
        (row, reasons)
        for row, reasons in waiting
        if abs(message_number - latest_message(row)) <= ADJACENT_MESSAGES
    ]
    if adjacent:
        return _one_of_the_recent(adjacent, True, message_number, incoming_date, missing)

    # Further back, something besides the amount has to tie the row to this
    # document: its payee in the caption, the same recipient, category or words.
    related = [(row, reasons) for row, reasons in waiting if reasons]
    if related:
        return _one_of_the_recent(related, False, message_number, incoming_date, missing)

    if document_type is DocumentType.TRANSFER_RECEIPT:
        return _match_several_bills(
            incoming_k, recent, incoming, recipients, existing, message_number
        )
    return None


def _one_of_the_recent(
    candidates: list[tuple[ExpenseRecord, list[str]]],
    adjacent: bool,
    message_number: int,
    incoming_date: date | None,
    missing: str,
) -> Match:
    """Pair with the one recent row that fits, or ask which of several it is.

    Adjacent rows (`adjacent`) need no corroboration; rows merely among the last
    few messages are paired only when the caption names their payee. Either way
    a pair whose dates are far apart, or that nothing confirms, is a question.
    """
    if len(candidates) > 1:
        lead = (
            f"{len(candidates)} expenses from the last few messages"
            if adjacent
            else f"{len(candidates)} of the last few messages' expenses"
        )
        return Match(
            MatchKind.ASK,
            f"{lead} are for exactly this amount and still have no {missing}, "
            "so which one this belongs to is not clear",
            candidates=[row for row, _ in candidates],
        )

    row, reasons = candidates[0]
    how_far = abs(message_number - latest_message(row))
    if adjacent:
        found = (
            f"{row.expense_id} is for exactly this amount, still has no {missing}, and "
            f"came {how_far} message(s) before this one"
        )
        confirmed = True
    else:
        found = (
            f"{row.expense_id} is for exactly this amount and still has no {missing}, and "
            f"came {how_far} message(s) before this one ({', '.join(reasons)})"
        )
        confirmed = "the caption names its payee" in reasons
    in_reach = _within_window(row.expense_date, incoming_date, SETTLEMENT_REACH)
    if confirmed and in_reach:
        return Match(
            MatchKind.ENRICH,
            f"{found}, so they are taken as one expense",
            expense=row,
            adjacent=adjacent,
        )
    why = (
        "nothing in the caption confirms the link"
        if in_reach
        else f"it is dated {_written(row.expense_date)} and this one {_written(incoming_date)}"
    )
    return Match(
        MatchKind.ASK,
        f"{found}, but {why}, so whether they are two halves of one expense or "
        "two expenses needs a person",
        expense=row,
        candidates=[row],
    )


def resolve_by_answer(
    match: Match, answer: str, recipients: RecipientBook, incoming_party: str = ""
) -> Match:
    """Narrow a question about several rows to the one the answer names.

    A yes to "which of these two?" proposes nothing to merge into, and with no
    row to merge into the document was filed as a row of its own, which is the
    double count the question existed to prevent. If the answer names the payee
    of exactly one candidate ("123k matches I Wayan Test transfer") that is the
    row. Anything less definite leaves the match as it was.
    """
    if (
        match.kind is not MatchKind.ASK
        or match.expense is not None
        or match.settles_together
        or len(match.candidates) < 2
    ):
        return match
    named = [
        row
        for row in match.candidates
        if any(
            _caption_names(answer, party, recipients) and not recipients.same(party, incoming_party)
            for party in row.parties
        )
    ]
    if len(named) != 1:
        return match
    return Match(
        MatchKind.ENRICH,
        f"the answer names {named[0].expense_id}, which had been one of "
        f"{len(match.candidates)} candidates",
        expense=named[0],
    )


def _missing_half(document_type: DocumentType) -> str:
    """What a row is waiting for, given the document that has just arrived."""
    return "transfer" if document_type is DocumentType.TRANSFER_RECEIPT else "bill"


def _match_several_bills(
    incoming_k: int,
    nearby: Sequence[ExpenseRecord],
    incoming: ExtractedExpense,
    recipients: RecipientBook,
    everything: Sequence[ExpenseRecord],
    message_number: int | None = None,
) -> Match | None:
    """One transfer reimbursing a batch of bills at once.

    Five bills photographed separately become five rows, and the transfer that
    settles them matches none of them on its own. Left alone that files a sixth
    row for the full total, which is the one mistake that overstates a month.

    So a combination is looked for. Coincidental sums are likelier than
    coincidental single amounts, which is why nothing is settled unless exactly
    one combination fits, and it is either the run of bills sent just before
    the transfer or linked to it bill by bill.
    """
    unpaid = [bill for bill in _unpaid(nearby) if not _has_exact_transfer(bill, everything)]
    fits = _combinations_summing_to(incoming_k, unpaid)
    if not fits:
        return None

    # The batch-sized version of a bill and its transfer sent one after the
    # other: six marketplace orders and then the one payment for them share no
    # payee, category or word, and the run adding up is what links them.
    runs = [fit for fit in fits if _sent_just_before(fit, unpaid, message_number)]
    if len(runs) == 1:
        return Match(
            MatchKind.SETTLE_MANY,
            f"settles {len(runs[0])} unpaid bills totalling {incoming_k} k IDR, sent just "
            "before it: " + ", ".join(c.expense_id for c in runs[0]),
            candidates=list(runs[0]),
            adjacent=True,
        )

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
    unlinked = [
        bill
        for bill in chosen
        if not _linked(
            bill,
            payee=incoming.recipient,
            category_2=incoming.category_2,
            description=incoming.description,
            recipients=recipients,
        )
    ]
    # Not sent together, so every bill needs its own link. Unpaid bills linger
    # (paid in cash, or still awaiting their transfer), and among a dozen of
    # them some three add up to almost any transfer: a 465 k transfer for beer
    # once settled a crepe maker, first-aid supplies and a notebook, on the
    # strength of one shared category.
    if unlinked:
        # Amounts alone are a coincidence waiting to happen, and settling writes
        # the transfer's payee onto every bill.
        return Match(
            MatchKind.ASK,
            f"{incoming_k} k IDR is the total of {', '.join(c.expense_id for c in chosen)}, "
            "but nothing but the amounts links this transfer to "
            + ", ".join(c.expense_id for c in unlinked)
            + " (different payee, category and description), so it is not settled "
            "without a person confirming",
            candidates=chosen,
            settles_together=True,
        )
    return Match(
        MatchKind.SETTLE_MANY,
        f"settles {len(chosen)} unpaid bills totalling {incoming_k} k IDR: "
        + ", ".join(c.expense_id for c in chosen),
        candidates=chosen,
    )


@dataclass(frozen=True)
class StatedBills:
    """The unpaid bills a transfer's caption lists, as far as they are on file."""

    found: list[ExpenseRecord]
    # Positions in the caption's list of the figures no unpaid bill answers to.
    missing: list[int]


def _names(hint: str | None, row: ExpenseRecord, recipients: RecipientBook) -> bool:
    if not hint:
        return False
    words = {word for word in normalise_words(hint) if len(word) >= 3}
    return any(
        recipients.same(hint, party)
        or bool(words & {word for word in normalise_words(party) if len(word) >= 3})
        for party in row.parties
    )


def find_stated_bills(
    stated: Sequence[tuple[int, str | None]],
    incoming_date: date | None,
    existing: Sequence[ExpenseRecord],
    recipients: RecipientBook,
    message_number: int | None = None,
) -> StatedBills:
    """One unpaid bill for each figure a transfer's caption lists as a bill it pays.

    "260k Restoware, 99k toko 39, 136k dapur Prima, ..." says which bills the
    transfer settles, so they are found by their figures rather than by
    searching for sets that add up to the transfer: with sixteen unpaid bills
    about, six different sets added up to that 980 k, and the bot asked which.

    Each figure takes an unpaid bill near the transfer, in time or in the chat,
    whose amount is the figure to within the thousand it was rounded to. A
    bill whose payee the caption names beside the figure is preferred, then
    the most recent, and no bill is taken twice. A figure with no such bill
    is missing: its bill has not been sent yet, or was filed differently.
    """
    unpaid = sorted(
        (
            row
            for row in existing
            if is_ours(row.expense_id)
            and row.has_bill
            and not row.has_transfer
            and (
                _within_window(row.expense_date, incoming_date, BATCH_WINDOW)
                or _is_recent(row, message_number)
            )
        ),
        key=_recency,
        reverse=True,
    )
    taken: set[str] = set()
    found: list[ExpenseRecord] = []
    missing: list[int] = []
    for position, (amount_idr, vendor) in enumerate(stated):
        figure_k = round_up_to_k_idr(amount_idr)
        fits = [
            row
            for row in unpaid
            if row.expense_id not in taken and abs(row.amount_k_idr - figure_k) <= 1
        ]
        named = [row for row in fits if _names(vendor, row, recipients)]
        chosen = (named or fits or [None])[0]
        if chosen is None:
            missing.append(position)
            continue
        taken.add(chosen.expense_id)
        found.append(chosen)
    return StatedBills(found, missing)


def _within_batch_window(
    existing: Sequence[ExpenseRecord], around: date | None
) -> list[ExpenseRecord]:
    return [row for row in existing if _within_window(row.expense_date, around, BATCH_WINDOW)]


def _combinations_summing_to(
    target_k: int, unpaid: Sequence[ExpenseRecord]
) -> list[tuple[ExpenseRecord, ...]]:
    """The sets of bills that add up to a transfer, however many fit.

    Smaller combinations are the likelier reading, so a size that fits is kept
    over a larger one that fits no better: adding a bill worth nothing is not a
    different answer. But a larger set that fits *strictly closer* replaces it,
    because the slack is wide enough for a subset to pass on the edge while the
    whole batch is exact. Six bills of 81, 3, 6, 39, 187 and 225 k paid by 541 k
    were settled as four of them, 532 k, a gap of 9 k that the slack allowed,
    and the other two were left unpaid.
    """
    best: list[tuple[ExpenseRecord, ...]] = []
    best_gap: int | None = None
    for size in range(2, min(MAX_BILLS_PER_TRANSFER, len(unpaid)) + 1):
        fits: list[tuple[ExpenseRecord, ...]] = []
        for combination in combinations(unpaid, size):
            total = sum(c.amount_k_idr for c in combination)
            if _sums_to(total, target_k, size):
                fits.append(combination)
        if not fits:
            continue
        gap = min(abs(sum(c.amount_k_idr for c in fit) - target_k) for fit in fits)
        if best_gap is None or gap < best_gap:
            best, best_gap = fits, gap
        if best_gap == 0:
            break
    return best


@dataclass(frozen=True)
class EarlyTransfer:
    """A transfer filed on its own, which the bills now on file turn out to pay."""

    transfer: ExpenseRecord
    bills: list[ExpenseRecord]


def find_early_transfer(
    arrived: Sequence[ExpenseRecord],
    existing: Sequence[ExpenseRecord],
    recipients: RecipientBook | None = None,
) -> EarlyTransfer | None:
    """The transfer that came first, recognised once its bills have all arrived.

    A transfer sent before its bills has nothing to settle, so it is filed as an
    expense of its own, and each bill then arrives and matches nothing, because
    none of them equals the transfer. The books end up holding the whole batch
    twice. So when bills are filed, a transfer-only row is looked for that they
    add up to, under the same rules as the other direction: one combination
    only, and it must include a bill that has just arrived, so that an old
    coincidence is not disturbed by an unrelated photo.

    Amounts adding up is not enough, because taking a transfer over writes its
    payee onto every bill and deletes its row. Each bill must also be linked to
    the transfer (see `_linked`), must have no exact-amount transfer of its own
    nearby, and where its date was typed by a person the transfer must be dated
    within a day of it. Failing any of these the transfer is left as it is: a
    standalone row is a visible gap, a wrong settlement is silent.
    """
    recipients = recipients or RecipientBook()
    new_ids = {row.expense_id for row in arrived}
    transfers = [
        row for row in existing if row.has_transfer and not row.has_bill and is_ours(row.expense_id)
    ]
    found: list[EarlyTransfer] = []
    for transfer in sorted(transfers, key=_recency, reverse=True):
        # Next to it in the chat counts as near, whatever the dates say: a bill
        # whose date was misread still arrived beside the transfer it belongs to.
        sent_with = _message_number(transfer.transfer_photo_url)
        nearby = [
            bill
            for bill in existing
            if (
                _within_window(bill.expense_date, transfer.expense_date, BATCH_WINDOW)
                or _is_recent(bill, sent_with)
            )
            and not _has_exact_transfer(bill, existing, besides=transfer.expense_id)
            and _agrees_with_stated_date(bill, transfer)
        ]
        fits = [
            fit
            for fit in _combinations_summing_to(transfer.amount_k_idr, _unpaid(nearby))
            if any(row.expense_id in new_ids for row in fit)
            and all(
                _linked(
                    bill,
                    payee=transfer.vendor,
                    category_2=transfer.category_2,
                    description=transfer.description,
                    recipients=recipients,
                )
                for bill in fit
            )
        ]
        found += [EarlyTransfer(transfer, list(fit)) for fit in fits]
    return found[0] if len(found) == 1 else None


def find_transfer_sent_just_before(
    amounts_k: Sequence[int], existing: Sequence[ExpenseRecord], message_number: int | None
) -> ExpenseRecord | None:
    """The transfer filed just before a photo of several bills, when they add up to it.

    A reimbursement recap is photographed after the money has gone: the
    transfer first, then one page listing every bill it repaid. Matched one
    bill at a time, the recap paired its 504,500 with an unrelated 505 k
    transfer from a month before and asked only about that, while its nine
    bills summed to the rupiah to the 4,867,950 transfer sent the message
    before. So the photo is held against the transfer next to it first, as a
    whole: adjacency and the sum are the link, as they are for a run of bills
    sent just before their transfer, and no name or category is needed.
    Exactly one transfer must fit.
    """
    if message_number is None or len(amounts_k) < 2:
        return None
    total = sum(amounts_k)
    fits = [
        row
        for row in existing
        if is_ours(row.expense_id)
        and row.has_transfer
        and not row.has_bill
        and not is_a_share(row.comment)
        and 0 < message_number - _message_number(row.transfer_photo_url) <= ADJACENT_MESSAGES
        and _sums_to(total, row.amount_k_idr, len(amounts_k))
    ]
    return fits[0] if len(fits) == 1 else None


def paid_by_named_transfer(amounts_k: Sequence[int], transfer: ExpenseRecord) -> str:
    """Why a transfer a person named cannot have paid these bills, or nothing when it can.

    A person's word replaces the adjacency and the links matching would want,
    but not the arithmetic: bills that do not add up to the transfer are not
    what it paid, whoever says so.
    """
    total = sum(amounts_k)
    if _sums_to(total, transfer.amount_k_idr, len(amounts_k)):
        return ""
    return (
        f"the {len(amounts_k)} bill(s) come to {total} k IDR, but {transfer.expense_id} "
        f"is {transfer.amount_k_idr} k IDR"
    )


def _agrees_with_stated_date(bill: ExpenseRecord, transfer: ExpenseRecord) -> bool:
    if not is_dated_by_hand(bill.comment):
        return True
    return _within_window(bill.expense_date, transfer.expense_date, STATED_DATE_TOLERANCE)


def _message_number(url: str | None) -> int:
    tail = (url or "").rstrip("/").rsplit("/", 1)[-1]
    return int(tail) if tail.isdigit() else 0


def _recency(row: ExpenseRecord) -> tuple[date, int]:
    """Newest first: the row's date, then the latest message that evidence it.

    Telegram message numbers only grow, so of two rows on one day the one whose
    photo came later is the more recent.
    """
    return (row.expense_date or date.min, latest_message(row))


def _unpaid(nearby: Sequence[ExpenseRecord]) -> list[ExpenseRecord]:
    """The unpaid bills, newest first, so the cap drops the oldest."""
    return sorted(
        (c for c in nearby if c.has_bill and not c.has_transfer),
        key=_recency,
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


def _lacks_the_other_half(candidate: ExpenseRecord, document_type: DocumentType) -> bool:
    """Whether this row is waiting for exactly the document now in hand."""
    if document_type is DocumentType.TRANSFER_RECEIPT:
        return candidate.has_bill and not candidate.has_transfer
    return candidate.has_transfer and not candidate.has_bill


def _the_other_half_further_off(
    incoming_k: int,
    incoming_date: date | None,
    document_type: DocumentType,
    existing: Sequence[ExpenseRecord],
    nearby: Sequence[ExpenseRecord],
) -> Match | None:
    """The missing half of an expense, too far off in time to merge on its own.

    A bill and the transfer settling it agree to the rupiah, and that is strong
    on its own: two unrelated expenses both landing on 533,775 is a coincidence
    worth a second look. Their dates often do not agree at all. A nota carries
    the day the goods were bought, not the day the money moved, and a
    handwritten one may give no day whatever, so it has to be filed under the
    day it was photographed, which is a date the document never claimed.

    Rejecting those on the date filed both halves as expenses of their own, and
    533,775 and 830,000 each went into the books twice. So an exact amount is
    followed up however far apart the dates are, and the gap decides who settles
    it: close together it merges by itself, further off a person is asked.
    """
    if document_type not in (DocumentType.TRANSFER_RECEIPT, DocumentType.BILL):
        return None

    already_weighed = {candidate.expense_id for candidate in nearby}
    waiting = [
        candidate
        for candidate in existing
        if candidate.expense_id not in already_weighed
        and candidate.amount_k_idr == incoming_k
        and _lacks_the_other_half(candidate, document_type)
        and _within_window(candidate.expense_date, incoming_date, SETTLEMENT_REACH)
    ]
    if not waiting:
        return None

    missing = _missing_half(document_type)
    if len(waiting) > 1:
        return Match(
            MatchKind.ASK,
            f"{len(waiting)} expenses are for exactly this amount and still have no "
            f"{missing}, but none of them is dated near this one",
            candidates=waiting,
        )

    one = waiting[0]
    return Match(
        MatchKind.ASK,
        f"{one.expense_id} is for exactly this amount and still has no {missing}, but it "
        f"is dated {_written(one.expense_date)} and this one {_written(incoming_date)}, "
        "so whether they are two halves of one expense or two expenses needs a person",
        expense=one,
        candidates=waiting,
    )


def _written(when: date | None) -> str:
    return when.strftime("%-d %B") if when else "no date anyone could read"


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
