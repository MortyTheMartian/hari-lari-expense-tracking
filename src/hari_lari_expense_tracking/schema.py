"""The data model: what the classifier returns and what lands in the sheet.

The models in the "classifier output" section are sent to OpenAI as a strict
JSON schema, which constrains what the model may answer. Strict mode requires
every field to be present, so optional values are typed `X | None` rather than
given a default, and it rejects numeric bounds and string formats, so dates
arrive as plain strings and are parsed here instead.
"""

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .categories import (
    Category1,
    Category2,
    Category3,
    is_allowed_detail,
    is_allowed_pair,
)

# --------------------------------------------------------------------------- #
# Enumerations
# --------------------------------------------------------------------------- #


class MessageKind(StrEnum):
    """Does this message document an expense?"""

    EXPENSE = "expense"
    NOT_EXPENSE = "not_expense"
    INCONCLUSIVE = "inconclusive"


class DocumentType(StrEnum):
    """Which side produced the photo, rather than whether it was paid.

    A shop's till receipt is a BILL even though it proves payment: someone paid
    at the counter out of their own pocket, and the bank transfer paying them
    back arrives as its own photo. Only our banking app produces a
    TRANSFER_RECEIPT. Confusing the two marks a bill as already reimbursed and
    hides it from the matching.
    """

    BILL = "bill"
    TRANSFER_RECEIPT = "transfer_receipt"
    BILL_AND_RECEIPT = "bill_and_receipt"
    NONE = "none"


class PaymentMethod(StrEnum):
    BANK_TRANSFER = "Bank Transfer"
    CASH = "Cash"
    CARD = "Card"
    E_WALLET = "E-Wallet"
    UNKNOWN = "Unknown"


class Currency(StrEnum):
    """The currency printed on the document.

    The sheet totals in IDR only; there is no conversion anywhere in this
    service. A document in another currency is recorded with what it says and
    sent for review, because inventing an exchange rate would quietly change
    the totals.
    """

    IDR = "IDR"
    EUR = "EUR"
    USD = "USD"


@dataclass(frozen=True)
class Evidence:
    """Which of the two documents a photo provides.

    The sheet carries these as the two tick boxes, which makes "billed but
    never paid" something you can filter for rather than something you have to
    notice.
    """

    bill: bool
    transfer: bool


class Action(StrEnum):
    """What the bot did with a message, recorded for every message received."""

    CREATED_EXPENSE = "created expense"
    ENRICHED_EXPENSE = "enriched expense"
    SETTLED_MANY = "settled several bills"
    IGNORED = "ignored"
    ASKED_HUMAN = "asked human"
    # A receipt that was asked about twice and still could not be settled. It is
    # no longer an open question, so nothing replays it or asks about it again;
    # the owner was told and decides what becomes of it.
    PARKED = "parked"
    ANSWERED = "answered"
    DUPLICATE_MESSAGE = "duplicate message"
    DUPLICATE_EXPENSE = "duplicate expense"
    AWAITING_CLASSIFIER = "awaiting classifier"
    AWAITING_SHEET = "awaiting sheet"
    CHAT_MIGRATED = "chat migrated"
    # Written by hand-off tooling, never by the pipeline: it closes a receipt
    # whose question or expense was withdrawn, so the log's newest word on it
    # is neither an open question nor a row that no longer exists.
    WITHDRAWN = "withdrawn"
    # What the bot itself said in the group. Not a message it received: its id
    # is the bot's own message's, and `detail` names the message it replied to.
    BOT_SAID = "bot_said"
    # A transfer kept off the books until the bills it pays are filed. Its
    # reading and plan are on the record, and every later message replays it
    # until it settles them or is filed or asked about (see `holding.py`).
    HELD = "held for its bills"


# --------------------------------------------------------------------------- #
# Amounts
# --------------------------------------------------------------------------- #

IDR_PER_K = 1000

# Bali, which has no daylight saving. Telegram timestamps are UTC, and a bill
# sent over breakfast would otherwise be filed under the previous day.
LOCAL_TZ = timezone(timedelta(hours=8), "WITA")


# A date printed on a document further than this from the day the document
# was sent is a misreading (2022 for 2026), not a receipt that sat unsent.
DOCUMENT_DATE_REACH = timedelta(days=60)


def round_up_to_k_idr(amount_idr: int) -> int:
    """Convert rupiah to the sheet's k IDR unit, always rounding up.

    102_500 IDR becomes 103 k IDR. The classifier reads the exact rupiah off the
    document and this does the arithmetic, so the model never has to divide.
    """
    if amount_idr < 0:
        raise ValueError(f"amount_idr must not be negative, got {amount_idr}")
    return -(-amount_idr // IDR_PER_K)


# --------------------------------------------------------------------------- #
# Classifier output
# --------------------------------------------------------------------------- #


class ExtractedExpense(BaseModel):
    """The expense fields read off a bill or transfer receipt."""

    model_config = ConfigDict(extra="forbid")

    document_date: str | None = Field(
        description="The date printed on the document as YYYY-MM-DD, or null if unreadable."
    )
    category_1: Category1
    category_2: Category2
    category_3: Category3 | None = Field(
        description="What was bought in more detail, or null. Only the values allowed for "
        "the chosen category_2; null whenever the document does not say enough."
    )
    description: str = Field(
        description="What was bought, in a few words. Never a category name or an amount."
    )
    recipient: str | None = Field(
        description="Who was paid, exactly as printed. Bank receipts truncate names; "
        "copy what is shown rather than guessing the full name."
    )
    currency: Currency
    amount: float = Field(
        description="The total printed on the document, in `currency`, with no thousands "
        "separators. For IDR give whole rupiah, so 102.500 is 102500."
    )
    payment_method: PaymentMethod
    transfer_txn_id: str | None = Field(
        description="The transaction or reference number on a transfer receipt, which "
        "identifies the payment uniquely. Null for bills."
    )
    caption_note: str | None = Field(
        default=None,
        description=(
            "Only when the sender's caption states an amount, count or date for this "
            "document that differs from what the document itself shows: what the document "
            "shows and what the caption says, for instance 'the photo reads 50,000; the "
            "caption says 30,000'. The caption's figure is the one used in `amount` or "
            "`document_date`. Null when they agree or the caption says nothing about this "
            "document."
        ),
    )

    @field_validator("document_date")
    @classmethod
    def _check_date(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            datetime.strptime(value, "%Y-%m-%d")
        except ValueError as exc:
            raise ValueError(f"document_date must be YYYY-MM-DD, got {value!r}") from exc
        return value

    @model_validator(mode="after")
    def _check_pair(self) -> "ExtractedExpense":
        if not is_allowed_pair(self.category_1, self.category_2):
            raise ValueError(f"{self.category_2!r} is not a sub-category of {self.category_1!r}")
        # Dropped rather than rejected: a detail that does not belong under this
        # category costs nothing to discard, and the rest of the reading is good.
        if not is_allowed_detail(self.category_2, self.category_3):
            self.category_3 = None
        return self

    @property
    def parsed_date(self) -> date | None:
        if self.document_date is None:
            return None
        return datetime.strptime(self.document_date, "%Y-%m-%d").date()

    def date_near(self, sent_on: date | None) -> date | None:
        """The document's date, unless it cannot be the day it was sent about.

        A handwritten 6 November 2026 read as 2022 is a misreading, and filing
        the bill under the wrong year puts it years from the transfer that
        paid it. A document sent now was written within `DOCUMENT_DATE_REACH`
        of now, in either direction; anything else is dropped so that the day
        it was sent applies. A day typed beside the photo never comes through
        here, so it still wins.
        """
        printed = self.parsed_date
        if printed is None or sent_on is None:
            return printed
        return printed if abs(printed - sent_on) <= DOCUMENT_DATE_REACH else None

    def misread_date_note(self, sent_on: date | None) -> str:
        """Said on the row when `date_near` threw a date away, else empty."""
        if self.parsed_date is None or self.date_near(sent_on) is not None:
            return ""
        return (
            f"document date {self.parsed_date.isoformat()} ignored as a misreading "
            f"(more than {DOCUMENT_DATE_REACH.days} days from the day it was sent)"
        )

    @property
    def amount_idr(self) -> int | None:
        """Exact rupiah, or None when the document is in another currency."""
        if self.currency is not Currency.IDR:
            return None
        return round(self.amount)


class ExpenseRecord(BaseModel):
    """One expense, which is one row in the `Expenses` sheet.

    The row is the expense and the photos are its evidence, so a bill and the
    transfer receipt that settles it share a row rather than competing for two.
    `doc_status` says which evidence is present, which makes a missing receipt
    visible instead of silent.
    """

    model_config = ConfigDict(extra="forbid")

    expense_id: str
    expense_date: date | None
    category_1: Category1
    category_2: Category2
    # Left empty whenever the document does not say enough to tell, which is
    # most of the time outside supplies and construction materials.
    category_3: Category3 | None = None
    description: str
    # Split because a bill and the transfer settling it name different parties:
    # the shop supplied the goods, a staff member fronted the cash. Keeping both
    # means neither document has to overwrite the other, and reimbursed_to stays
    # empty for the ordinary case of paying a supplier directly.
    vendor: str
    reimbursed_to: str = ""
    bill_sent: bool = False
    transfer_sent: bool = False
    amount_k_idr: int
    comment: str = ""
    transfer_txn_id: str | None = None
    bill_photo_url: str | None = None
    transfer_photo_url: str | None = None

    # Where the row sits in the sheet. Not a column; needed to update in place.
    row_number: int | None = Field(default=None, exclude=True)

    @property
    def parties(self) -> tuple[str, ...]:
        """Every name on the row, since a document may match either of them."""
        return tuple(name for name in (self.vendor, self.reimbursed_to) if name)

    @property
    def has_bill(self) -> bool:
        return self.bill_sent

    @property
    def has_transfer(self) -> bool:
        return self.transfer_sent


OURS = "exp_"
BY_HAND = "hist_"

# How a row says it is one part of a payment that was divided, written at the
# front of its comment. Two shares of one transfer have the same amount, payee
# and day whenever the split is even, which is exactly what filing the same
# receipt twice looks like, and nothing else in the sheet tells them apart.
# Said outright rather than inferred: a shared transaction id means both, and
# an audit that cannot distinguish them has to cry wolf on every even split.
SHARE_OF_A_PAYMENT = "one share of a divided payment"


def is_a_share(comment: str) -> bool:
    return comment.startswith(SHARE_OF_A_PAYMENT)


# How a row says its date was typed by a person rather than read off a photo.
# A typed date outranks the transfer's, so a transfer arriving later must
# leave it alone, and the row is the only place that survives to say so. Kept
# in the comment, like the share marker, rather than in a column of its own on
# a sheet that is also kept by hand. Added to the end of the comment rather
# than the front, which belongs to the share marker.
DATE_GIVEN_BY_HAND = "date given by hand"


def is_dated_by_hand(comment: str) -> bool:
    return DATE_GIVEN_BY_HAND in comment


def new_expense_id(when: date, suffix: str) -> str:
    """Sortable and short enough to quote in a Telegram message."""
    return f"{OURS}{when:%Y%m%d}_{suffix}"


def history_expense_id(when: date | None, number: int) -> str:
    """An id for a row that was kept by hand before any of this existed.

    Shaped like the bot's own so the two read alike, and prefixed differently
    so nothing has to guess which is which.
    """
    stamp = f"{when:%Y%m%d}" if when is not None else "undated"
    return f"{BY_HAND}{stamp}_{number:04d}"


def is_ours(expense_id: str) -> bool:
    """Whether this service wrote the row, and may therefore add to it.

    The one question that decides whether a new transfer can attach itself to
    a row. It used to be answered by whether the Expense ID cell had anything
    in it, which made a blank cell in a hand-edited spreadsheet load-bearing.
    """
    return expense_id.startswith(OURS)


def evidence_for(document_type: "DocumentType") -> Evidence:
    if document_type is DocumentType.BILL:
        return Evidence(bill=True, transfer=False)
    if document_type is DocumentType.BILL_AND_RECEIPT:
        return Evidence(bill=True, transfer=True)
    return Evidence(bill=False, transfer=True)


class Classification(BaseModel):
    """The classifier's verdict on one Telegram message."""

    model_config = ConfigDict(extra="forbid")

    kind: MessageKind
    document_type: DocumentType
    confidence: float = Field(description="How certain the verdict is, from 0.0 to 1.0.")
    note: str = Field(description="One short sentence explaining the verdict.")
    documents: list[ExtractedExpense] = Field(
        description=(
            "Every document the photo holds, one entry each, in the order shown. A single "
            "bill or a transfer receipt is a list of one. Several separate bills in one "
            "photo (seller orders on a marketplace page, rows of a reimbursement recap, "
            "paper bills side by side) are one entry per bill, each with its own seller or "
            "vendor as recipient, its own total (its own 'Total Pesanan' on a marketplace "
            "page), its own date where it has one, and its own category. Empty only when "
            "`kind` is not 'expense'. A receipt with many items and an order page with one "
            "seller are one document."
        ),
    )

    covers_several: bool = Field(
        default=False,
        description=(
            "True when this one payment plainly covers more than one kind of expense, so "
            "filing it under a single category would attribute the cost wrongly: wages for "
            "a kitchen worker and a builder paid together, or a shop receipt with both "
            "kitchen supplies and building materials on it. False for anything that belongs "
            "under one category, however many items it lists. Information for whoever "
            "reconciles the reading; it does not stop the document being filed."
        ),
    )

    amount_in_doubt: bool = Field(
        default=False,
        description=(
            "True when the total on a document cannot be taken at face value: a "
            "handwritten figure written over or beside a printed total, a figure that was "
            "crossed out or corrected, line items that do not add up to the stated total, "
            "or two different totals on the same document. False for a total that is "
            "plainly legible and consistent."
        ),
    )

    @field_validator("confidence")
    @classmethod
    def _clamp(cls, value: float) -> float:
        return min(1.0, max(0.0, value))

    @model_validator(mode="before")
    @classmethod
    def _read_the_old_shape(cls, data: object) -> object:
        """Accept a reading written when it was `expense` plus `more_expenses`.

        Readings are kept in the message log and in recorded cases, and code
        builds them by keyword, so the first-and-the-rest form still has to
        load. It is folded into the one list, which is all anything reads.
        """
        if not isinstance(data, dict) or "documents" in data:
            return data
        if "expense" not in data and "more_expenses" not in data:
            return data
        data = dict(data)
        first = data.pop("expense", None)
        rest = data.pop("more_expenses", None) or []
        data["documents"] = [*([first] if first is not None else []), *rest]
        return data

    @model_validator(mode="after")
    def _documents_present_when_claimed(self) -> "Classification":
        if self.kind is MessageKind.EXPENSE and not self.documents:
            raise ValueError("kind is 'expense' but no document was extracted")
        if len(self.documents) > 1 and self.document_type is not DocumentType.BILL:
            # Several documents are several bills. Giving one transfer receipt's
            # reference to several rows would make each look like a duplicate
            # of the others, so only a bill may be read this way.
            raise ValueError("only a bill can list several documents")
        return self

    @property
    def expenses(self) -> list[ExtractedExpense]:
        """Every document read off the photo: one, or one per separate bill."""
        return list(self.documents)

    @property
    def expense(self) -> ExtractedExpense | None:
        """The first document, which is the only one for anything but a pile of bills."""
        return self.documents[0] if self.documents else None

    @property
    def more_expenses(self) -> list[ExtractedExpense]:
        """The documents after the first."""
        return self.documents[1:]
