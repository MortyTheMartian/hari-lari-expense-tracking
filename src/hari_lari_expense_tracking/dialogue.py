"""What a question waits for, and whether an answer gives it.

A question used to be a sentence in the group and a reason on the log. What it
was waiting for had to be worked out again from the reading whenever an answer
came, so nothing could say that "ok" to "what is the total? I cannot read it"
agrees to nothing, or that a figure typed under a transfer asking for its
missing bill is not the transfer's own total. And the only record of how often
a receipt had been asked about was a count of log rows.

So each question now carries a `Question`, kept in the log's `question` column:

- the slot it needs filled: one total, a total per bill, yes or no, how to
  divide a payment, or the bills a transfer pays;
- the plan a yes carries out, by id (the plan itself is in the `plan` column);
- which attempt it is, so a receipt is put to the group at most twice;
- when it was asked, by the group's clock, so it can be chased;
- what the sender had already said that an answer is held against: the
  caption's figures and count, and the total of the transfer.

An answer is checked against its slot before anything is filed (`misfit`). One
that does not fit gets one follow-up naming what is wrong, and the receipt is
parked if the next answer does not fit either.

A question nobody answers is no longer forgotten after half an hour. It is
chased: one reminder after `REMIND_AFTER`, then at `OWNER_HOUR` the next
morning the owner is told and the receipt is parked. A parked receipt can
still be answered by replying to it or to its question.
"""

from collections.abc import Sequence
from datetime import datetime, time, timedelta
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .brief import Intent, Part
from .expenses import divide
from .reconcile import figure
from .schema import LOCAL_TZ, Classification
from .store import MessageRecord

# How long a question waits for an answer before the group is reminded of it.
REMIND_AFTER = timedelta(minutes=30)

# The hour, in Bali, of the morning after a question was asked at which the
# owner is told nobody answered it, and it is parked.
OWNER_HOUR = time(8, 0)

# A figure for a bill a transfer paid may exceed the transfer by this much, as
# matching allows, before it plainly cannot be one of the bills it paid.
_TRANSFER_SLACK_IDR = 1_000


class Slot(StrEnum):
    """What an answer has to supply."""

    # One total, for the document at `Question.document`.
    AMOUNT = "amount"
    # A total for each bill on a photo of several, or which one is wrong.
    AMOUNTS = "amounts"
    # Yes or no to what was proposed: these two rows are one expense, this pays those.
    CONFIRM = "confirm"
    # The total of a bill a transfer paid that is not on file.
    MISSING_BILL = "missing_bill"
    # How one payment divides into the kinds of expense it covered.
    DIVISION = "division"
    # The bills a transfer's caption listed, sent as photos, or 'alone'.
    BILLS = "bills"


class Question(BaseModel):
    """One question put to the group about one receipt."""

    model_config = ConfigDict(extra="ignore")

    slot: Slot
    document: int | None = None
    # What the bot asked for, in the words the group saw.
    expects: str = ""
    plan_id: str | None = None
    # 1 for the first question about the receipt, 2 for the follow-up.
    attempt: int = 1
    # By the group's clock: the date of the message that raised the question.
    asked_at: datetime
    # This record reminds the group of the question before it; it is not a new attempt.
    reminder: bool = False
    # Prior context an answer is held against.
    stated: list[int] = Field(default_factory=list)
    declared: int | None = None
    transfer_idr: int | None = None
    # Answers given to this receipt that did not fit, in the sender's words.
    answers: list[str] = Field(default_factory=list)

    def follow_up(self, asked_at: datetime, answer: str, attempt: int) -> "Question":
        """The same slot asked again, after `answer` did not fill it."""
        return self.model_copy(
            update={
                "attempt": attempt,
                "asked_at": asked_at,
                "reminder": False,
                "answers": [*self.answers, answer],
            }
        )

    def reminded(self) -> "Question":
        """Kept as it was asked, so the morning notice counts from the question."""
        return self.model_copy(update={"reminder": True})


def stored_question(record: MessageRecord) -> Question | None:
    """The question kept with a record, or None for one asked before questions were kept."""
    if not record.question:
        return None
    try:
        return Question.model_validate(record.question)
    except ValidationError:
        return None


def asked_at(record: MessageRecord) -> datetime:
    """When the question on a record was asked, by the group's clock where it is known."""
    question = stored_question(record)
    return question.asked_at if question is not None else record.received_at


def was_reminded(record: MessageRecord) -> bool:
    question = stored_question(record)
    return question is not None and question.reminder


def owner_due(asked: datetime) -> datetime:
    """`OWNER_HOUR` on the first morning after the day a question was asked."""
    day = asked.astimezone(LOCAL_TZ).date() + timedelta(days=1)
    return datetime.combine(day, OWNER_HOUR, tzinfo=LOCAL_TZ)


def misfit(
    question: Question,
    verdict: Classification,
    intent: Intent,
    amount: int | None,
    figures: Sequence[int] = (),
    parts: Sequence[Part] = (),
    needs_reading: bool = False,
) -> str:
    """Why an answer does not give what its question asked for, or nothing when it does.

    Checked against the slot and against what was already known: the
    reading the question was asked on, the figures and the count the caption
    gave, and the transfer's own total. Only what is plainly impossible is a
    misfit. A figure that differs from an earlier answer or from the caption is
    a correction, and the latest word stands.

    `amount` is the one total the answer gives, `figures` every figure in it,
    `parts` the shares of a division, and `needs_reading` whether it says more
    than figures, so that the photo has to be read again with it.
    """
    if intent is Intent.NOT_AN_EXPENSE:
        return ""
    documents = verdict.expenses
    if intent in (Intent.AGREES, Intent.ITS_OWN_EXPENSE) and question.slot is Slot.AMOUNT:
        index = question.document or 0
        document = documents[index] if index < len(documents) else None
        if document is None or document.amount <= 0:
            return (
                "I could not read a total on it, so there is nothing to file as it stands. "
                "Reply with the total in IDR, or 'no' if it is not an expense."
            )

    if intent is Intent.SPLITS_THE_EXPENSE:
        total = verdict.expense.amount_idr if verdict.expense is not None else None
        if total is None:
            return "I have no total in IDR to divide. Reply with the total in IDR first."
        _, complaint = divide(total, list(parts))
        if complaint:
            return (
                f"{complaint} Reply with the parts, for example '{figure(total // 2)} for "
                "the first, the rest for the other', or 'ok' to file it whole."
            )
        return ""

    if intent is not Intent.CORRECTS_THE_READING:
        return ""

    if question.slot is Slot.BILLS and (amount is not None or figures):
        return (
            "A figure cannot stand in for the missing bills: I need the bills themselves. "
            "Send their photos and I will settle them with this transfer, or reply 'alone' "
            "to file the transfer as its own expense."
        )
    if (
        question.slot is Slot.MISSING_BILL
        and amount is not None
        and question.transfer_idr is not None
        and amount > question.transfer_idr + _TRANSFER_SLACK_IDR
    ):
        return (
            f"The transfer sent {figure(question.transfer_idr)}, so a bill it paid cannot "
            f"come to {figure(amount)}. Reply with the total of the bill that is missing, "
            "or 'alone' to file the transfer as its own expense."
        )
    if amount is not None and len(documents) > 1 and not needs_reading:
        return (
            f"That photo holds {len(documents)} bills, so I cannot tell which one "
            f"{figure(amount)} is for. Say which bill and its total, for example "
            "'the Rosce one is 109k', or 'ok' to file them as read."
        )
    if question.slot is Slot.AMOUNTS and amount is None and len(figures) >= 2:
        counts = {len(documents)}
        if question.stated:
            counts.add(len(question.stated))
        if question.declared is not None:
            counts.add(question.declared)
        if len(figures) not in counts:
            caption = (
                f", and the caption said {question.declared}"
                if question.declared is not None and question.declared != len(documents)
                else ""
            )
            return (
                f"You gave {len(figures)} figures, but I read {len(documents)} bills{caption}. "
                "Reply with every bill's total in the order they appear, or 'ok' to file "
                "them as read."
            )
    return ""
