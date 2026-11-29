"""What a person said, in the shape everything after it needs.

Every message with words in it is read once into a Brief: a caption beside a
photo as much as an answer typed under a question. Until now the two were read
by different means, a caption by the classifier as a hint and an answer by its
own model call, and neither said what the sender had actually claimed. So a
caption reading "four bills: 286k, 30k and 56k, laundry 59.2k" could not be
held against the photo it came with, and an answer could not be held against
the caption it was correcting.

A Brief records the claims and nothing else: how many documents the sender
says there are, the figures they gave and what each was for, the date they
vouched for, how this message relates to earlier ones, and anything they told
the bot to do. Reading the photo is still the classifier's job; comparing the
two is reconcile's.

The model fills this in under a strict schema, so every field is present and
the ones that do not apply are null or empty. What comes back is then checked
against the text by the parsers in `replies.py` (see `understand.py`): a figure
or a date the sender did not write is dropped, because a claim nobody made is
worse than a claim left out.
"""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

# Below this the reading is put back to the person rather than acted on. An
# expense filed from a guess is worse than a second question, because nobody
# goes looking for a row that was never doubted.
SURE_ENOUGH = 0.75


class SpeechAct(StrEnum):
    """What the message is doing, which decides where it goes next."""

    NEW_DOCUMENTS = "new_documents"
    ANSWER = "answer"
    CORRECTION = "correction"
    INSTRUCTION = "instruction"
    CHATTER = "chatter"


class Intent(StrEnum):
    """What an answer or a correction wants done with the receipt it is about."""

    AGREES = "agrees"
    ITS_OWN_EXPENSE = "its_own_expense"
    NOT_AN_EXPENSE = "not_an_expense"
    CORRECTS_THE_READING = "corrects_the_reading"
    SPLITS_THE_EXPENSE = "splits_the_expense"
    UNCLEAR = "unclear"


class Role(StrEnum):
    """Which side of a payment a stated figure is: what was bought, or what was sent."""

    BILL = "bill"
    TRANSFER = "transfer"
    UNKNOWN = "unknown"


class Relation(StrEnum):
    """How the documents of this message stand to the ones before it."""

    REIMBURSES_THESE = "reimburses_these"
    SETTLES_PREVIOUS = "settles_previous"
    ITS_OWN = "its_own"
    UNSTATED = "unstated"


class DirectiveKind(StrEnum):
    FILE_SEPARATELY = "file_separately"
    KEEP_WHOLE = "keep_whole"
    SPLIT_AS_LISTED = "split_as_listed"
    OTHER = "other"


class Item(BaseModel):
    """One figure the sender stated, with what they said it was for."""

    model_config = ConfigDict(extra="forbid")

    amount_idr: int | None = Field(
        description=(
            "The figure in whole rupiah, exactly as written: '286k' is 286000, '59.2k' is "
            "59200, '2,5jt' is 2500000, 'Rp 533.775' is 533775. Null only for the share "
            "described as the rest or given as a share of the whole; a shop or purpose named "
            "without a figure is not an item."
        )
    )
    the_rest: bool = Field(
        description=(
            "True only for a share described as the rest, the remainder, sisanya or what is "
            "left. Its amount is null and is worked out from the total."
        )
    )
    # Defaulted so that readings recorded before it existed still load; the
    # strict schema sent to OpenAI requires it all the same.
    percent: float | None = Field(
        default=None,
        description=(
            "For a share given as a part of the whole rather than as a figure, that part in "
            "percent: 'half half' or '50-50' is 50 for each of two shares, 'split evenly "
            "three ways' 33.33 for each of three, '60/40' 60 and 40, 'a third for the "
            "builder, the rest kitchen' 33.33 and then the rest. Null when a figure is given."
        ),
    )
    count: int = Field(
        description=(
            "How many bills this one figure is the total of: 1 for a single bill, 3 for "
            "'three building materials bills: total 372,000'."
        )
    )
    vendor_hint: str | None = Field(
        description="The shop or person named for this figure, as written, or null."
    )
    category_hint: str | None = Field(
        description=(
            "What this figure was for, in the sender's own words: 'building materials', "
            "'laundry', 'the kitchen worker'. Never a category name of your own."
        )
    )
    role: Role = Field(
        description=(
            "'bill' for something bought or owed, 'transfer' for money sent to pay or "
            "reimburse, 'unknown' when the words do not say."
        )
    )


class RefersTo(BaseModel):
    """The earlier message or row this one is about, if it is about one."""

    model_config = ConfigDict(extra="forbid")

    message_id: int | None = Field(
        description=(
            "The id of the message this is about: the receipt a question was asked about, "
            "the receipt replied to, or an earlier message it points back to ('the previous "
            "transfer'). Only an id you were shown; null when it is not clear."
        )
    )
    expense_id: str | None = Field(
        description="An expense id written in the message, such as exp_20261107_3e8033, or null."
    )
    description: str | None = Field(
        description="How the sender referred to it, in their words, or null."
    )


class Directive(BaseModel):
    """Something the sender told the bot to do, beyond describing documents."""

    model_config = ConfigDict(extra="forbid")

    kind: DirectiveKind = Field(
        description=(
            "'file_separately' for 'create four expenses' or 'one expense per bill'; "
            "'keep_whole' for 'do not split it up' or 'one expense'; 'split_as_listed' for "
            "'split as provided in my message'; 'other' for anything else."
        )
    )
    count: int | None = Field(description="A number the directive carries, or null.")
    said: str = Field(description="The directive in the sender's words.")


class Part(BaseModel):
    """One share of a payment that covered more than one kind of expense.

    A figure, a percent of the whole, or neither, which makes it the rest.
    """

    amount_idr: int | None
    what: str
    percent: float | None = None

    @property
    def is_the_rest(self) -> bool:
        return self.amount_idr is None and self.percent is None


class Brief(BaseModel):
    """What the sender claimed. Sent to OpenAI as a strict schema."""

    model_config = ConfigDict(extra="forbid")

    speech_act: SpeechAct = Field(
        description=(
            "'new_documents' when the message introduces documents: a caption describing the "
            "photo it is on, or an /expense command. 'answer' when it answers one of the bot's "
            "questions. 'correction' when it says a receipt already filed is wrong. "
            "'instruction' when it tells the bot to do something without answering a "
            "question. 'chatter' when it is people in the group talking to each other."
        )
    )
    refers_to: RefersTo
    declared_count: int | None = Field(
        description=(
            "How many documents the sender says this photo holds ('four bills' is 4), or null "
            "when they do not say. Not the number of bills a transfer paid."
        )
    )
    items: list[Item] = Field(
        description="Every figure the sender stated, in the order written. Empty if none."
    )
    stated_date: str | None = Field(
        description=(
            "A calendar date the sender wrote for the documents, as YYYY-MM-DD, or null. "
            "Never a date you inferred."
        )
    )
    relation: Relation = Field(
        description=(
            "'reimburses_these' when a transfer pays bills the message lists or points to; "
            "'settles_previous' when this completes an expense sent earlier ('bill for the "
            "previous transfer', 'transfer for the sticker invoice'); 'its_own' when the "
            "sender says it is a separate expense; 'unstated' otherwise."
        )
    )
    directives: list[Directive] = Field(
        description="Things the sender told the bot to do. Empty if none."
    )
    intent: Intent | None = Field(
        description=(
            "For an answer, a correction or an instruction, what it wants done with the "
            "receipt it is about. Null for new documents and chatter."
        )
    )
    confidence: float = Field(description="How sure you are of this reading, from 0.0 to 1.0.")
    note: str = Field(
        description=(
            "One short sentence: what was understood, or what is still missing, phrased so it "
            "can be read out to the group."
        )
    )

    @property
    def is_an_answer(self) -> bool:
        """Whether the bot is being spoken to about a receipt it already has."""
        return self.speech_act in (SpeechAct.ANSWER, SpeechAct.CORRECTION, SpeechAct.INSTRUCTION)

    @property
    def is_sure(self) -> bool:
        if self.confidence < SURE_ENOUGH:
            return False
        if self.is_an_answer:
            return self.intent not in (None, Intent.UNCLEAR)
        return True

    @property
    def total_idr(self) -> int | None:
        """The one total an answer gives, or None when it gives none or several.

        A division names its shares rather than a total, so it has none: taking
        its first share for a correction would rewrite the receipt with a part
        of itself. A figure given as the transfer is not one either. The bank
        screenshot says what was sent; a typed figure beside it is the bills'
        total or a difference explained ("accept as 982k, the roundup"), and
        rewriting the transfer with it unmatched five bills it had paid.
        """
        if self.intent is Intent.SPLITS_THE_EXPENSE:
            return None
        figures = [
            item.amount_idr
            for item in self.items
            if item.amount_idr is not None and item.role is not Role.TRANSFER
        ]
        return figures[0] if len(figures) == 1 else None

    @property
    def figures(self) -> list[int]:
        """Every figure given for a bill or for nothing in particular, in the order written."""
        return [
            item.amount_idr
            for item in self.items
            if item.amount_idr is not None and item.role is not Role.TRANSFER
        ]

    @property
    def parts(self) -> list[Part]:
        """The shares of a division, in the form `expenses.divide` checks."""
        if self.intent is not Intent.SPLITS_THE_EXPENSE:
            return []
        return [
            Part(
                amount_idr=None if item.the_rest else item.amount_idr,
                what=item.category_hint or item.vendor_hint or "a share",
                percent=None if item.the_rest else item.percent,
            )
            for item in self.items
        ]

    @property
    def splits_cleanly(self) -> bool:
        """Whether the shares are at least arguable before the money is checked.

        Two shares at the least, or there is nothing to divide, and no more than
        one left as the remainder, or the remainder cannot be worked out.
        """
        parts = self.parts
        return len(parts) >= 2 and sum(1 for part in parts if part.is_the_rest) <= 1

    @property
    def bills_stated(self) -> int:
        """How many bills the stated figures account for, counting a total of three as three."""
        return sum(item.count for item in self.items if item.role is Role.BILL)
