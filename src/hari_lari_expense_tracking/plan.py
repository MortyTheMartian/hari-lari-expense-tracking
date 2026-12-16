"""What filing one reading will do to the books, decided before anything is written.

Filing used to be one long function in which each gate either asked a person or
fell through to the next, and a row was written the moment one was decided. An
answer to a question could only start that function again, and whatever the
books had become in the meantime could raise a different question in place of
the one just answered.

So filing is split in two. The planner here reads the documents of one photo
against the books and returns a Plan: the steps that would be taken and why,
or, when a person has to decide first, the question and the steps a yes would
take. Nothing is written. The executor (`executing.py`) carries a Plan out. The
Plan is kept on the message log beside the reading, so an "ok" to a question
carries out exactly the steps the question proposed, provided the rows they
name still stand as they did.

The steps:

- create: a new row from one document.
- merge: one document into a row already held, as its missing half.
- settle: a transfer written onto several unpaid bills at once.
- settle_early: freshly filed bills take over a transfer that was filed as a
  row of its own before they arrived, and that row goes.
- hold: a transfer kept off the books until the bills it pays are filed.
- divide: one payment filed as the shares its caption divides it into.

A hold is how a transfer sent before its bills is handled. While a bill it may
pay is still being asked about, or its caption lists bills that are not on file
yet, the transfer is logged with its plan and no row. Each later message
replays it (see `holding.py`): once its bills are filed it settles them, and a
transfer whose bills were settled without it is filed as its own expense. One
whose caption announced bills that have still not come after `HOLD_LIMIT` is
put to the group.
"""

import secrets
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .brief import Brief, Part, Relation, Role, SpeechAct
from .expenses import build_expense, gap_note
from .matching import (
    Match,
    MatchKind,
    find_early_transfer,
    find_match,
    find_stated_bills,
    find_transfer_sent_just_before,
    paid_by_named_transfer,
    resolve_by_answer,
)
from .recipients import RecipientBook
from .reconcile import Finding, Kind, Standing, figure, without_a_total
from .schema import (
    Classification,
    DocumentType,
    ExpenseRecord,
    ExtractedExpense,
    evidence_for,
    round_up_to_k_idr,
)

# How long a transfer waits for the bills its caption announced before the
# group is asked about it. A batch is photographed and sent within minutes; a
# bill that has not come in half an hour is not on its way.
HOLD_LIMIT = timedelta(minutes=30)


class StepKind(StrEnum):
    CREATE = "create"
    MERGE = "merge"
    SETTLE = "settle"
    SETTLE_EARLY = "settle_early"
    HOLD = "hold"
    DIVIDE = "divide"


class Status(StrEnum):
    # Carry it out.
    READY = "ready"
    # A person decides first. The steps are what a yes would do.
    ASK = "ask"
    # A replay that may not ask: nothing is done and nothing is said.
    WAIT = "wait"
    # The document is already in the books.
    DUPLICATE = "duplicate"


class Stated(BaseModel):
    """One bill a transfer's caption says it pays."""

    model_config = ConfigDict(extra="ignore")

    amount_idr: int
    vendor: str | None = None

    def __str__(self) -> str:
        return f"{figure(self.amount_idr)}{f' ({self.vendor})' if self.vendor else ''}"


class Step(BaseModel):
    model_config = ConfigDict(extra="ignore")

    kind: StepKind
    # Which of the reading's documents the step files.
    document: int = 0
    # The row created or merged into, or the earlier transfer's row the bills take over.
    expense_id: str | None = None
    # The bills a transfer settles together, or that take over an earlier transfer.
    rows: list[str] = Field(default_factory=list)
    # A hold: the bill receipts still being asked about, and the bills the
    # caption listed that are not on file.
    waits_for: list[int] = Field(default_factory=list)
    expects: list[Stated] = Field(default_factory=list)
    # A division: the shares the caption gives.
    parts: list[Part] = Field(default_factory=list)
    # What a settlement's figures differ by, written on each row it settles.
    note: str = ""


class Plan(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = Field(default_factory=lambda: f"plan_{secrets.token_hex(4)}")
    status: Status
    reason: str
    document_type: DocumentType
    steps: list[Step] = Field(default_factory=list)
    # Rows a person may name in an answer instead of the one proposed.
    candidates: list[str] = Field(default_factory=list)
    # The bills a transfer's caption listed, kept so a replay can use them.
    stated: list[Stated] = Field(default_factory=list)
    # For a duplicate, the row already holding the document.
    expense_id: str | None = None

    @property
    def hold(self) -> Step | None:
        return next((step for step in self.steps if step.kind is StepKind.HOLD), None)

    def ready(self) -> "Plan":
        return self.model_copy(update={"status": Status.READY})

    def for_trace(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "status": self.status.value,
            "reason": self.reason,
            "steps": [step.model_dump(mode="json", exclude_defaults=True) for step in self.steps],
        }

    def stale_in(self, existing: Sequence[ExpenseRecord]) -> str:
        """Why the rows this plan names no longer stand as it found them, or nothing.

        A plan proposed by a question may be carried out an hour later, and
        in between another photo may have completed the row it meant to merge
        into or paid the bills it meant to settle. Carrying it out then would
        write a second transfer over the first, so it is made afresh instead.
        """
        rows = {row.expense_id: row for row in existing}
        planned = {step.expense_id for step in self.steps if step.kind is StepKind.CREATE}
        arriving = evidence_for(self.document_type)
        for step in self.steps:
            if step.kind is StepKind.MERGE:
                row = rows.get(step.expense_id or "")
                if row is None:
                    return f"{step.expense_id} is no longer in the books"
                if (not arriving.bill or row.has_bill) and (
                    not arriving.transfer or row.has_transfer
                ):
                    return f"{row.expense_id} already has what this document would add"
            if step.kind is StepKind.SETTLE:
                for expense_id in step.rows:
                    row = rows.get(expense_id)
                    if row is None or row.has_transfer:
                        return f"{expense_id} is gone or already paid"
            if step.kind is StepKind.SETTLE_EARLY:
                transfer = rows.get(step.expense_id or "")
                if transfer is None or transfer.has_bill:
                    return f"the earlier transfer {step.expense_id} is no longer on its own"
                for expense_id in step.rows:
                    row = rows.get(expense_id)
                    if expense_id not in planned and (row is None or row.has_transfer):
                        return f"{expense_id} is gone or already paid"
        return ""

    def naming(
        self,
        answer: str,
        existing: Sequence[ExpenseRecord],
        recipients: RecipientBook,
        party: str = "",
    ) -> "Plan":
        """The plan an answer chooses, when it names one of several candidate rows.

        "Which of these two?" proposes a new row, because nothing says which
        one to merge with. An answer naming the payee of exactly one of them
        merges with that one instead (see `resolve_by_answer`).
        """
        if len(self.candidates) < 2 or not self.steps or self.steps[0].kind is not StepKind.CREATE:
            return self
        candidates = [row for row in existing if row.expense_id in self.candidates]
        match = resolve_by_answer(
            Match(MatchKind.ASK, self.reason, candidates=candidates), answer, recipients, party
        )
        if match.kind is not MatchKind.ENRICH or match.expense is None:
            return self
        return self.model_copy(
            update={
                "reason": match.reason,
                "steps": [Step(kind=StepKind.MERGE, expense_id=match.expense.expense_id)],
            }
        )


def stated_bills(brief: Brief | None, document_type: DocumentType) -> tuple[Stated, ...]:
    """The bills a transfer's caption lists as the ones it pays, or none.

    Only a caption that says so ("bulk reimbursement for the last five") and
    gives at least two figures, each for one bill. A figure for several bills
    at once or for "the rest" cannot be laid against one row, and a single
    figure is already what matching looks for on its own.
    """
    if brief is None or brief.speech_act is not SpeechAct.NEW_DOCUMENTS:
        return ()
    if document_type is not DocumentType.TRANSFER_RECEIPT:
        return ()
    if brief.relation not in (Relation.REIMBURSES_THESE, Relation.SETTLES_PREVIOUS):
        return ()
    bills = [item for item in brief.items if item.role is not Role.TRANSFER]
    if any(item.the_rest or item.count != 1 or item.amount_idr is None for item in bills):
        return ()
    bills = without_a_total(bills, None)
    if len(bills) < 2:
        return ()
    return tuple(Stated(amount_idr=item.amount_idr or 0, vendor=item.vendor_hint) for item in bills)


@dataclass(frozen=True)
class Waiting:
    """What a transfer may be held for."""

    # Bill receipts still being asked about, which it may be paying.
    bills: tuple[int, ...] = ()
    # It is a held transfer being replayed, not one just arrived.
    held: bool = False
    # It has been held for HOLD_LIMIT, so the bills its caption announced
    # are not coming by themselves.
    expired: bool = False


@dataclass(frozen=True)
class Situation:
    """Everything a plan is made against, besides the reading itself."""

    existing: Sequence[ExpenseRecord]
    recipients: RecipientBook
    message_id: int
    url: str | None
    received_on: date
    stated_on: date | None = None
    caption: str = ""
    # On a new row: the answer that confirmed it, or reconcile's note.
    comment: str = ""
    # A person agreed to what was proposed.
    confirmed: bool = False
    # A person said something about this receipt, agreeing or not, so the
    # question they answered is not raised again; `asked_why` is what it was.
    answered: bool = False
    asked_why: str = ""
    # False in a replay of a receipt already waiting: it may settle or merge,
    # but it never asks, and with `may_file_new` False never files a new row.
    may_ask: bool = True
    may_file_new: bool = True
    division: tuple[Part, ...] = ()
    stated: tuple[Stated, ...] = ()
    waiting: Waiting | None = None

    @property
    def fresh(self) -> bool:
        return not self.confirmed and not self.answered


@dataclass(frozen=True)
class Planned:
    plan: Plan
    # What raised a question, for its wording.
    match: Match | None = None
    findings: tuple[Finding, ...] = ()


def plan_filing(verdict: Classification, situation: Situation) -> Planned:
    """The plan for one reading against the books as they stand."""
    if verdict.more_expenses:
        return _plan_documents(verdict, situation)
    return _plan_one(verdict, situation)


def _match(incoming: ExtractedExpense, document_type: DocumentType, s: Situation) -> Match:
    return find_match(
        incoming,
        document_type,
        s.existing,
        s.recipients,
        s.received_on,
        s.stated_on,
        caption=s.caption,
        message_number=s.message_id,
    )


def _plan(s: Situation, document_type: DocumentType, status: Status, reason: str, **fields) -> Plan:
    return Plan(
        status=status,
        reason=reason,
        document_type=document_type,
        stated=list(s.stated),
        **fields,
    )


def _plan_one(verdict: Classification, s: Situation) -> Planned:
    """One document: a bill, a transfer, or both on one page."""
    incoming = verdict.expense
    assert incoming is not None  # guaranteed by the Classification validator
    document_type = verdict.document_type
    match = _match(incoming, document_type, s)

    if match.kind is MatchKind.DUPLICATE:
        expense_id = match.expense.expense_id if match.expense else None
        return Planned(
            _plan(s, document_type, Status.DUPLICATE, match.reason, expense_id=expense_id), match
        )

    # Only for a payment the books do not already hold: one that pays bills
    # on file settles them, since those bills already carry the categories.
    if s.division and match.kind is MatchKind.NEW:
        divide = Step(kind=StepKind.DIVIDE, parts=list(s.division))
        return Planned(_plan(s, document_type, Status.READY, match.reason, steps=[divide]), match)

    if document_type is DocumentType.TRANSFER_RECEIPT and s.fresh:
        decided = _what_the_transfer_waits_for(incoming, match, s)
        if decided is not None:
            return decided

    # The same reason as the question a person has just answered is the same
    # question, however the answer was worded, so it is settled rather than
    # raised again. A different reason is a new doubt and is asked.
    repeated = s.answered and match.kind is MatchKind.ASK and match.reason in s.asked_why
    if match.kind is MatchKind.ASK and not s.confirmed and not repeated:
        if not s.may_ask:
            return _wait(s, document_type, match.reason)
        steps = _steps_one(incoming, document_type, match, s)
        candidates = [row.expense_id for row in match.candidates]
        plan = _plan(s, document_type, Status.ASK, match.reason, steps=steps, candidates=candidates)
        return Planned(plan, match)

    if s.confirmed or repeated:
        match = resolve_by_answer(match, s.comment, s.recipients, incoming.recipient)
    if not s.may_file_new and match.kind is MatchKind.NEW:
        return _wait(s, document_type, "it matches nothing yet, and nobody has said yes to it")
    steps = _steps_one(incoming, document_type, match, s)
    return Planned(_plan(s, document_type, Status.READY, match.reason, steps=steps), match)


def _what_the_transfer_waits_for(
    incoming: ExtractedExpense, match: Match, s: Situation
) -> Planned | None:
    """A transfer's bills, as its caption lists them or as they are still being read.

    Bills the caption lists are found by their figures and settled outright,
    since the sender has said which they are. Any not on file yet hold the
    transfer back, and so does a bill still being asked about when nothing on
    file accounts for the transfer, because that bill is the likeliest thing
    it paid. None leaves the transfer to matching as usual.
    """
    document_type = DocumentType.TRANSFER_RECEIPT
    waiting = s.waiting or Waiting()
    missing: list[Stated] = []
    found: list[ExpenseRecord] = []
    if s.stated:
        bills = find_stated_bills(
            [(bill.amount_idr, bill.vendor) for bill in s.stated],
            s.stated_on or incoming.date_near(s.received_on) or s.received_on,
            s.existing,
            s.recipients,
            s.message_id,
        )
        found = bills.found
        missing = [s.stated[position] for position in bills.missing]
        if not missing:
            settle = Step(
                kind=StepKind.SETTLE,
                rows=[row.expense_id for row in found],
                note=gap_note(found, incoming.amount),
            )
            reason = f"settles the {len(found)} bills its caption lists: " + ", ".join(
                row.expense_id for row in found
            )
            return Planned(_plan(s, document_type, Status.READY, reason, steps=[settle]))

    unaccounted = match.kind is MatchKind.NEW or (
        match.kind is MatchKind.ASK and match.missing_k is not None
    )
    if not missing and not (waiting.bills and unaccounted):
        return None
    if not s.may_file_new:
        # A question already asked about this transfer, replayed because a
        # row changed: it settles above or not at all.
        return _wait(s, document_type, "the bills its caption lists are not all on file")

    if waiting.bills or (missing and not waiting.expired):
        if waiting.held:
            return _wait(s, document_type, "still held for its bills")
        hold = Step(kind=StepKind.HOLD, waits_for=list(waiting.bills), expects=missing)
        return Planned(_plan(s, document_type, Status.READY, _why_held(hold), steps=[hold]))

    said = (
        f"The caption says this transfer pays {len(s.stated)} bills, and "
        f"{len(missing)} of them {'is' if len(missing) == 1 else 'are'} still not on "
        f"file after {int(HOLD_LIMIT.total_seconds() // 60)} minutes: "
        + ", ".join(str(bill) for bill in missing)
    )
    finding = Finding(Kind.MISSING_BILLS, Standing.CONFLICT, said)
    if not s.may_ask:
        return _wait(s, document_type, said)
    proposal = _steps_one(incoming, document_type, Match(MatchKind.NEW, said), s)
    plan = _plan(
        s,
        document_type,
        Status.ASK,
        said,
        steps=proposal,
        candidates=[row.expense_id for row in found],
    )
    return Planned(plan, Match(MatchKind.ASK, said, candidates=found), (finding,))


def _bills(count: int) -> str:
    return "1 bill" if count == 1 else f"{count} bills"


def _why_held(hold: Step) -> str:
    if hold.expects:
        return "held until the bills its caption lists are filed; not on file yet: " + ", ".join(
            str(bill) for bill in hold.expects
        )
    asked = ", ".join(str(message_id) for message_id in hold.waits_for)
    return (
        f"held while the bill in message {asked} is asked about, since nothing on file "
        "accounts for this transfer and that bill may be what it paid"
        if len(hold.waits_for) == 1
        else f"held while the bills in messages {asked} are asked about, since nothing on "
        "file accounts for this transfer and one of them may be what it paid"
    )


def _wait(s: Situation, document_type: DocumentType, why: str) -> Planned:
    return Planned(_plan(s, document_type, Status.WAIT, why))


def _new_row(
    document: ExtractedExpense, document_type: DocumentType, s: Situation
) -> ExpenseRecord | None:
    """The row a document would become, or None for a currency the sheet cannot total."""
    if document.amount_idr is None:
        return None
    return build_expense(
        document,
        document_type,
        s.recipients,
        message_url=s.url,
        received_on=s.received_on,
        comment=s.comment,
        stated_on=s.stated_on,
    )


def _steps_one(
    incoming: ExtractedExpense, document_type: DocumentType, match: Match, s: Situation
) -> list[Step]:
    """What filing one document under this match comes to.

    A question that named one expense to merge with becomes that merge once
    someone says yes, which is what "ok" to it has to mean: filing a second
    row instead is the double count the question was raised about.
    """
    if match.kind is MatchKind.SETTLE_MANY or (
        match.kind is MatchKind.ASK and match.settles_together
    ):
        return [
            Step(
                kind=StepKind.SETTLE,
                rows=[row.expense_id for row in match.candidates],
                note=gap_note(match.candidates, incoming.amount),
            )
        ]
    target = match.expense if match.kind in (MatchKind.ENRICH, MatchKind.ASK) else None
    if target is not None:
        return [Step(kind=StepKind.MERGE, expense_id=target.expense_id)]
    row = _new_row(incoming, document_type, s)
    steps = [Step(kind=StepKind.CREATE, expense_id=row.expense_id if row else None)]
    if row is not None and document_type is DocumentType.BILL:
        steps += _settle_early([row], s)
    return steps


def _settle_early(
    created: list[ExpenseRecord], s: Situation, merging: frozenset[str] = frozenset()
) -> list[Step]:
    """Bills about to be filed that pay a transfer already filed on its own.

    That transfer arrived with nothing to settle, so it became a row; once its
    bills are in, the row is the batch counted a second time. A transfer held
    for its bills never becomes that row, so this is what is left for one
    sent with no caption while nothing was being asked about.

    `merging` are the rows another bill on the same photo is about to merge
    into. One of them is no longer a transfer on its own, and taking it over
    as well deletes the row that bill was just merged into.
    """
    if not created:
        return []
    existing = [row for row in s.existing if row.expense_id not in merging]
    early = find_early_transfer(created, [*existing, *created], s.recipients)
    if early is None:
        return []
    return [
        Step(
            kind=StepKind.SETTLE_EARLY,
            expense_id=early.transfer.expense_id,
            rows=[bill.expense_id for bill in early.bills],
        )
    ]


def _plan_documents(verdict: Classification, s: Situation) -> Planned:
    """One photo holding several bills, planned as one row per bill.

    Each is matched on its own, as a bill photographed alone would be. A
    question about one bill is a question about the photo, so it is asked
    before anything is planned to be written, and never leaves the others
    half filed.
    """
    documents = verdict.expenses
    recap = _recap_of_the_transfer_before(documents, s)
    if recap is not None:
        return recap
    matches = [_match(document, DocumentType.BILL, s) for document in documents]
    if not s.confirmed:
        for document, match in zip(documents, matches, strict=True):
            # Asked once already about this very thing, and a person has
            # answered: the answer stands rather than being asked for again.
            if match.kind is MatchKind.ASK and not (s.answered and match.reason in s.asked_why):
                if not s.may_ask:
                    return _wait(s, DocumentType.BILL, match.reason)
                plan = _plan(
                    s,
                    DocumentType.BILL,
                    Status.ASK,
                    f"{document.recipient or 'one bill'}: {match.reason}",
                    steps=_steps_many(documents, matches, s),
                    candidates=[row.expense_id for row in match.candidates],
                )
                return Planned(plan, match)
    steps = _steps_many(documents, matches, s)
    reason = f"{len(documents)} bills on one photo"
    return Planned(_plan(s, DocumentType.BILL, Status.READY, reason, steps=steps))


def _recap_of_the_transfer_before(
    documents: Sequence[ExtractedExpense], s: Situation
) -> Planned | None:
    """Every bill on the photo as a row of its own, taking over the transfer sent just before.

    None unless the bills add up to exactly one such transfer (see
    `find_transfer_sent_just_before`). The bills are then not matched one by
    one, because the transfer accounts for all of them, and a bill that happens
    to cost what some older transfer did is not that transfer's.
    """
    amounts = [document.amount_idr for document in documents]
    if any(amount is None for amount in amounts):
        return None
    transfer = find_transfer_sent_just_before(
        [round_up_to_k_idr(amount or 0) for amount in amounts], s.existing, s.message_id
    )
    if transfer is None:
        return None
    reason = (
        f"the {len(documents)} bills on this photo add up to {transfer.expense_id} "
        f"({transfer.amount_k_idr} k IDR), the transfer sent just before it"
    )
    return Planned(_paid_by(documents, transfer, reason, s))


def plan_paid_by(
    verdict: Classification, transfer: ExpenseRecord, s: Situation
) -> tuple[Plan | None, str]:
    """The plan for bills a person says this transfer paid, or why it cannot be.

    One bill completes the transfer's row, as its missing half. Several become
    a row each and take the transfer over, which removes its row.
    """
    documents = verdict.expenses
    amounts = [document.amount_idr for document in documents]
    if any(amount is None for amount in amounts):
        return None, "one of the bills is not in IDR"
    why_not = paid_by_named_transfer(
        [round_up_to_k_idr(amount or 0) for amount in amounts], transfer
    )
    if why_not:
        return None, why_not
    reason = f"a person said {transfer.expense_id} paid {_bills(len(documents))} on this photo"
    return _paid_by(documents, transfer, reason, s), ""


def _paid_by(
    documents: Sequence[ExtractedExpense], transfer: ExpenseRecord, reason: str, s: Situation
) -> Plan:
    if len(documents) == 1:
        merge = Step(kind=StepKind.MERGE, expense_id=transfer.expense_id)
        return _plan(s, DocumentType.BILL, Status.READY, reason, steps=[merge])
    rows = [_new_row(document, DocumentType.BILL, s) for document in documents]
    steps = [
        Step(kind=StepKind.CREATE, document=index, expense_id=row.expense_id if row else None)
        for index, row in enumerate(rows)
    ]
    steps.append(
        Step(
            kind=StepKind.SETTLE_EARLY,
            expense_id=transfer.expense_id,
            rows=[row.expense_id for row in rows if row is not None],
        )
    )
    return _plan(s, DocumentType.BILL, Status.READY, reason, steps=steps)


def _steps_many(
    documents: Sequence[ExtractedExpense], matches: Sequence[Match], s: Situation
) -> list[Step]:
    """One step per bill. No two bills on one page merge into the same row."""
    taken: set[str] = set()
    created: list[ExpenseRecord] = []
    steps: list[Step] = []
    for index, (document, match) in enumerate(zip(documents, matches, strict=True)):
        target = match.expense if match.kind in (MatchKind.ENRICH, MatchKind.ASK) else None
        if target is not None and target.expense_id not in taken:
            taken.add(target.expense_id)
            steps.append(Step(kind=StepKind.MERGE, document=index, expense_id=target.expense_id))
            continue
        row = _new_row(document, DocumentType.BILL, s)
        if row is not None:
            created.append(row)
        steps.append(
            Step(kind=StepKind.CREATE, document=index, expense_id=row.expense_id if row else None)
        )
    return steps + _settle_early(created, s, frozenset(taken))
