"""Holding what the sender said against what the photo shows.

The understander reads the words into a Brief and the classifier reads the
paper into documents. This is where the two meet, and it is deterministic: the
same caption and the same reading always come to the same decision, and a
replay can show why.

Each comparison comes out one of three ways:

- complies: the photo says what the sender said, or the sender said nothing it
  could be held to;
- minor: they differ, and what the sender stated settles it. The sender is
  holding the paper, so their figure is filed and the photo's is written on
  the row beside it, where whoever reads the sheet can see it;
- conflict: they differ in a way no stated value can settle. Four bills
  declared and three read cannot be filed by trusting either side, so the
  receipt goes back to the group with the discrepancy named.

What is compared: how many documents, each stated figure against the document
it belongs to, a total stated for several bills against what they add up to,
the bills a transfer is said to repay against what it sent, and the date. A
transfer is the exception to the stated value winning: the bank printed what
was sent, and a figure typed beside it describes the bills.

The reading's own doubts, a confidence under the threshold or a total the model
flagged as written over, are a fallback. They decide only when the sender
stated nothing that vouches for the figures. A caption that agrees with every
total has already answered the question the doubt would have asked.

A payment the classifier says covers more than one kind of expense is divided
as the caption divides it, when the caption's shares add up to it. Without
shares it is filed whole, and the row says it may need dividing.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from .brief import Brief, Item, Part, Relation, Role, SpeechAct
from .expenses import ROUNDING_IDR_PER_PART, divide
from .schema import Classification, DocumentType, ExtractedExpense


class Standing(StrEnum):
    COMPLIES = "complies"
    MINOR = "minor"
    CONFLICT = "conflict"


class Kind(StrEnum):
    """What was compared, which decides how a question about it is answered."""

    COUNT = "count"
    AMOUNT = "amount"
    TOTAL = "total"
    FIGURES = "figures"
    TRANSFER = "transfer"
    DATE = "date"
    DIVISION = "division"
    UNREADABLE = "unreadable"
    UNSURE = "unsure"
    # Not compared here: raised by the planner when a transfer held for the
    # bills its caption listed has waited long enough without them.
    MISSING_BILLS = "missing_bills"


@dataclass(frozen=True)
class Finding:
    """One way the photo and the words differ.

    `said` names the discrepancy in a sentence the group can read, figures
    included, so a question built from it never has to say "the total is in
    doubt" when it could say which total and what it was read as. `stated`
    holds the sender's figures it is about, for an example of how to answer.
    """

    kind: Kind
    standing: Standing
    said: str
    document: int | None = None
    stated: tuple[int, ...] = ()


# Parties to a payment the caption names as the bills it repays. A division
# would carve the transfer up by category before its bills arrive, and the
# bills would then have nothing whole to settle against.
_REPAYS = (Relation.REIMBURSES_THESE, Relation.SETTLES_PREVIOUS)

MAY_NEED_DIVIDING = "may cover more than one kind of expense"


@dataclass(frozen=True)
class Reconciled:
    """The reading with what the sender stated applied, and what differed."""

    classification: Classification
    findings: tuple[Finding, ...] = ()
    # Shares the caption divided one payment into, checked against its total.
    division: tuple[Part, ...] = ()
    # For a new row, a note no document field carries.
    comment: str = ""

    @property
    def conflicts(self) -> list[Finding]:
        return [f for f in self.findings if f.standing is Standing.CONFLICT]

    @property
    def standing(self) -> Standing:
        if self.conflicts:
            return Standing.CONFLICT
        return Standing.MINOR if self.findings else Standing.COMPLIES

    @property
    def why(self) -> str:
        """What a question is asked about, kept on the log record as its reason."""
        return "; ".join(_unstop(f.said) for f in self.conflicts)

    def for_trace(self) -> dict[str, Any]:
        return {
            "standing": self.standing.value,
            "findings": [
                {"kind": f.kind.value, "standing": f.standing.value, "said": f.said}
                for f in self.findings
            ],
            "division": [{"amount_idr": p.amount_idr, "what": p.what} for p in self.division],
            "amounts": [document.amount for document in self.classification.expenses],
        }


def figure(idr: float) -> str:
    """Rupiah the way the group writes them: 286k, 59.2k, 3.5jt."""
    whole = round(idr)
    if whole >= 1_000_000 and whole % 100_000 == 0:
        return f"{whole / 1_000_000:g}jt"
    if whole % 1_000 == 0:
        return f"{whole // 1_000:,}k"
    return f"{whole / 1_000:,.3f}".rstrip("0").rstrip(".") + "k"


def _unstop(sentence: str) -> str:
    return sentence.rstrip(" .")


def _listed(words: Sequence[str]) -> str:
    if len(words) <= 1:
        return "".join(words)
    return f"{', '.join(words[:-1])} and {words[-1]}"


def _ordinal(position: int) -> str:
    if 10 <= position % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(position % 10, "th")
    return f"{position}{suffix}"


def _bills(count: int) -> str:
    return "1 bill" if count == 1 else f"{count} bills"


def _shown(document: ExtractedExpense) -> str:
    name = f" ({document.recipient})" if document.recipient else ""
    return f"{figure(document.amount)}{name}"


def _agrees(stated: int, read: int) -> bool:
    """Within the rounding a typed figure carries: '286k' for 285,500 is the same bill."""
    return abs(stated - read) < ROUNDING_IDR_PER_PART


def _same_name(hint: str, recipient: str | None) -> bool:
    if not recipient:
        return False
    words = {word for word in hint.casefold().split() if len(word) >= 3}
    return bool(words & {word for word in recipient.casefold().split() if len(word) >= 3})


def _what(item: Item) -> str:
    return item.category_hint or item.vendor_hint or ""


@dataclass
class _Working:
    """The documents as the comparisons leave them, and what each found."""

    verdict: Classification
    documents: list[ExtractedExpense]
    findings: list[Finding] = field(default_factory=list)
    # Every document's figure is backed by something the sender stated.
    vouched: bool = False
    division: tuple[Part, ...] = ()
    comment: str = ""

    def minor(self, kind: Kind, said: str, document: int | None = None) -> None:
        self.findings.append(Finding(kind, Standing.MINOR, said, document))

    def conflict(
        self, kind: Kind, said: str, document: int | None = None, stated: Sequence[int] = ()
    ) -> None:
        self.findings.append(Finding(kind, Standing.CONFLICT, said, document, tuple(stated)))

    def note_on(self, index: int, note: str) -> None:
        """Say on the document's row what the photo said instead."""
        document = self.documents[index]
        current = document.caption_note
        if current and note in current:
            return
        update = f"{current}; {note}" if current else note
        self.documents[index] = document.model_copy(update={"caption_note": update})

    @property
    def has_conflict(self) -> bool:
        return any(f.standing is Standing.CONFLICT for f in self.findings)

    def result(self) -> Reconciled:
        return Reconciled(
            classification=self.verdict.model_copy(update={"documents": self.documents}),
            findings=tuple(self.findings),
            division=self.division,
            comment=self.comment,
        )


def reconcile(brief: Brief | None, verdict: Classification, threshold: float) -> Reconciled:
    """Compare what the sender said with what was read, and apply what they stated.

    Only a Brief that describes this photo is held against it. An answer typed
    as a caption is about another receipt, and its figures are that one's.
    """
    work = _Working(verdict, list(verdict.expenses))
    if not work.documents or any(d.amount_idr is None for d in work.documents):
        # Nothing to hold the words against, or a currency the sheet does not
        # total, which matching puts to a person on its own.
        return work.result()

    claims = brief if brief is not None and brief.speech_act is SpeechAct.NEW_DOCUMENTS else None
    if claims is not None:
        if verdict.document_type is DocumentType.TRANSFER_RECEIPT:
            _against_a_transfer(claims, work)
        else:
            _against_bills(claims, work)
        _against_the_date(claims, work)

    if verdict.covers_several and not work.division and len(work.documents) == 1:
        repays = claims is not None and claims.relation in _REPAYS
        if not repays and not any(f.kind is Kind.DIVISION for f in work.findings):
            document = work.documents[0]
            work.minor(Kind.DIVISION, f"it {MAY_NEED_DIVIDING}: {document.description}")
            work.comment = (
                f"{MAY_NEED_DIVIDING} ({document.description}); reply to the receipt "
                "with the parts to divide it"
            )

    if not work.has_conflict:
        _the_reading_s_own_doubts(work, threshold)
    return work.result()


def _against_bills(claims: Brief, work: _Working) -> None:
    documents = work.documents
    count = len(documents)
    declared = claims.declared_count
    if declared is not None and declared != count:
        work.conflict(
            Kind.COUNT,
            f"You said {_bills(declared)}; I can read {count}: "
            f"{_listed([_shown(d) for d in documents])}.",
            stated=[i.amount_idr for i in claims.items if i.amount_idr is not None],
        )
        return

    figures = [item for item in claims.items if item.role is not Role.TRANSFER]
    if not figures:
        return
    if count == 1 and len(figures) >= 2 and (work.verdict.covers_several or _shares(figures)):
        _divide(figures, work)
        return
    # Parts of the whole only ever divide one payment; against several bills
    # they say nothing about any one of them.
    figures = [item for item in figures if item.percent is None]
    if not figures:
        return
    if any(item.count != 1 or item.the_rest for item in figures):
        _against_a_total(figures, work, declared)
        return

    figures = without_a_total(figures, count + 1)
    stated = [item.amount_idr for item in figures if item.amount_idr is not None]
    if count == 1 and len(figures) >= 2:
        work.conflict(
            Kind.FIGURES,
            f"You listed {len(figures)} figures ({_listed([figure(s) for s in stated])}, "
            f"{figure(sum(stated))} together); I read one bill of {figure(documents[0].amount)}.",
            stated=stated,
        )
        return
    _pair(figures, work)


def without_a_total(figures: list[Item], when_there_are: int | None) -> list[Item]:
    """The figures without one that is only the others added up.

    "286k, 30k, 56k, total 372k" lists three bills, not four. Only dropped
    when the count says one too many, or for a transfer, where nothing is
    paired one to one and a total counted twice would double the bills.
    """
    if len(figures) < 3 or (when_there_are is not None and len(figures) != when_there_are):
        return figures
    for index, candidate in enumerate(figures):
        others = figures[:index] + figures[index + 1 :]
        rest = sum(item.amount_idr or 0 for item in others)
        if candidate.amount_idr is not None and abs(candidate.amount_idr - rest) <= (
            ROUNDING_IDR_PER_PART * len(others)
        ):
            return others
    return figures


def _pair(figures: list[Item], work: _Working) -> None:
    """Each stated figure against the bill it is for; the stated one wins.

    Paired by agreeing amounts first, so that a caption listing the bills in
    another order than the photo still meets each one, then by the shop named,
    then by order. A figure that cannot be placed is a conflict, because
    applying it to the wrong bill would rewrite a total nobody disputed.
    """
    documents = work.documents
    free = list(range(len(documents)))
    pairs: dict[int, Item] = {}

    waiting = list(enumerate(figures))
    for position, item in list(waiting):
        assert item.amount_idr is not None
        stated = item.amount_idr
        nearest = sorted(free, key=lambda d: abs(d - position))
        match = next(
            (d for d in nearest if _agrees(stated, documents[d].amount_idr or 0)),
            None,
        )
        if match is not None:
            pairs[match] = item
            free.remove(match)
            waiting.remove((position, item))
    for position, item in list(waiting):
        if item.vendor_hint is None:
            continue
        match = next(
            (d for d in free if _same_name(item.vendor_hint, documents[d].recipient)), None
        )
        if match is not None:
            pairs[match] = item
            free.remove(match)
            waiting.remove((position, item))
    if len(waiting) == len(free):
        pairs.update(zip(free, (item for _, item in waiting), strict=True))
        free, waiting = [], []
    unplaced = waiting

    if unplaced:
        shown = _listed([_shown(d) for d in documents])
        stated = [item.amount_idr or 0 for item in figures]
        if len(figures) > len(documents):
            work.conflict(
                Kind.FIGURES,
                f"You listed {len(figures)} figures "
                f"({_listed([figure(s) for s in stated])}); I can read "
                f"{_bills(len(documents))}: {shown}.",
                stated=stated,
            )
        else:
            for _, item in unplaced:
                what = f" for the {_what(item)}" if _what(item) else ""
                work.conflict(
                    Kind.FIGURES,
                    f"You said {figure(item.amount_idr or 0)}{what}; none of the "
                    f"{len(documents)} bills I read comes to that: {shown}.",
                    stated=stated,
                )
        return

    for index, item in sorted(pairs.items()):
        stated = item.amount_idr
        assert stated is not None
        read = documents[index].amount_idr or 0
        if _agrees(stated, read):
            continue
        which = f"the {_ordinal(index + 1)} bill" if len(documents) > 1 else "the bill"
        name = documents[index].recipient
        work.minor(
            Kind.AMOUNT,
            f"You said {figure(stated)} for {which}{f' ({name})' if name else ''}; "
            f"the photo reads {figure(read)}.",
            document=index,
        )
        work.documents[index] = documents[index].model_copy(update={"amount": float(stated)})
        work.note_on(index, f"the photo reads {read:,}; the caption says {stated:,}")
    work.vouched = len(pairs) == len(documents)


def _against_a_total(figures: list[Item], work: _Working, declared: int | None) -> None:
    """A figure for several bills at once, held against what they add up to.

    "Three building materials bills: total 372,000" cannot say which bill is
    which, so nothing is rewritten. If the total agrees every bill is vouched
    for; if not, which bill is wrong is for the person holding them to say.
    """
    if any(item.the_rest for item in figures):
        return
    documents = work.documents
    covered = sum(item.count for item in figures)
    shown = _listed([_shown(d) for d in documents])
    stated = [item.amount_idr or 0 for item in figures]
    if declared is None and covered != len(documents):
        work.conflict(
            Kind.FIGURES,
            f"Your figures account for {_bills(covered)}; I can read {len(documents)}: {shown}.",
            stated=stated,
        )
        return
    total = sum(stated)
    read = sum(document.amount_idr or 0 for document in documents)
    if abs(total - read) <= ROUNDING_IDR_PER_PART * covered:
        work.vouched = True
        return
    work.conflict(
        Kind.TOTAL,
        f"You said the bills come to {figure(total)}; the {len(documents)} I read add up to "
        f"{figure(read)}: {shown}.",
        stated=stated,
    )


def _shares(figures: list[Item]) -> bool:
    """Whether the caption divides by parts of the whole, which only a division does."""
    return any(item.percent is not None for item in figures)


def _share_named(part: Part) -> str:
    if part.percent is not None:
        return f"{part.percent:g}% for {part.what}"
    if part.amount_idr is None:
        return f"the rest for {part.what}"
    return f"{figure(part.amount_idr)} for {part.what}"


def _divide(figures: list[Item], work: _Working) -> None:
    """Shares the caption gives one payment, checked by the rule an answer's are."""
    document = work.documents[0]
    total = document.amount_idr or 0
    parts = [
        Part(
            amount_idr=None if item.the_rest else item.amount_idr,
            what=_what(item) or "a share",
            percent=None if item.the_rest else item.percent,
        )
        for item in figures
    ]
    shares, complaint = divide(total, parts)
    named = _listed([_share_named(p) for p in parts])
    if complaint or not shares:
        work.conflict(
            Kind.DIVISION,
            f"You divided this {figure(total)} payment as {named}. {complaint}",
            stated=[p.amount_idr for p in parts if p.amount_idr is not None],
        )
        return
    work.division = tuple(parts)
    work.vouched = True
    work.minor(Kind.DIVISION, f"divided as the caption says: {named}")


def _against_a_transfer(claims: Brief, work: _Working) -> None:
    """What a transfer's caption says it paid, against what the bank printed.

    The printed amount stands, since it is the money that moved. Figures for
    the bills it repays are held against it: agreeing within their rounding,
    they vouch for it, and otherwise the difference is written on the row and
    matching decides what the transfer settles, as it would with no caption.
    """
    document = work.documents[0]
    paid = document.amount_idr or 0
    bills = [
        item for item in claims.items if item.role is not Role.TRANSFER and item.percent is None
    ]
    sent = [item for item in claims.items if item.role is Role.TRANSFER and item.amount_idr]

    # The shares of one transfer are money sent as much as bought, so a share
    # the model marked 'transfer' is still a share.
    shares = without_a_total(list(claims.items), None)
    divides = work.verdict.covers_several or _shares(shares)
    if divides and len(shares) >= 2 and claims.relation not in _REPAYS:
        _divide(shares, work)
        return

    for item in sent:
        stated = item.amount_idr or 0
        if _agrees(stated, paid):
            work.vouched = True
            continue
        work.minor(
            Kind.TRANSFER, f"You said {figure(stated)} was sent; the receipt prints {figure(paid)}."
        )
        work.note_on(0, f"the caption says {stated:,} was sent; the receipt prints {paid:,}")

    if not bills or any(item.the_rest for item in bills):
        return
    bills = without_a_total(bills, None)
    total = sum(item.amount_idr or 0 for item in bills)
    covered = sum(item.count for item in bills)
    if abs(total - paid) <= ROUNDING_IDR_PER_PART * covered:
        work.vouched = True
        return
    work.minor(
        Kind.TRANSFER,
        f"The bills you listed add up to {figure(total)}; the transfer is {figure(paid)}.",
    )
    if document.caption_note is None:
        work.note_on(0, f"the caption's bills add to {total:,}; the transfer is {paid:,}")


def _against_the_date(claims: Brief, work: _Working) -> None:
    """A typed date is the one used (see `build_expense`); the printed one is noted."""
    if claims.stated_date is None:
        return
    for index, document in enumerate(work.documents):
        printed = document.document_date
        if printed is None or printed == claims.stated_date:
            continue
        work.minor(
            Kind.DATE,
            f"You said {claims.stated_date}; the document is dated {printed}.",
            document=index,
        )
        work.note_on(
            index, f"the document is dated {printed}; the caption says {claims.stated_date}"
        )


def _the_reading_s_own_doubts(work: _Working, threshold: float) -> None:
    """The model's doubts, which decide only what the sender's words did not.

    A total flagged as written over is a doubt about that total, and a caption
    that agrees with it has settled it. Without one, the person holding the
    paper is asked, saying what was read. Low confidence is asked about only
    when nothing else already explains it.
    """
    verdict = work.verdict
    documents = work.documents
    if verdict.amount_in_doubt:
        if work.vouched:
            work.minor(Kind.UNREADABLE, "the total looked amended; the caption's figures settle it")
        elif len(documents) == 1:
            paper = "receipt" if verdict.document_type is DocumentType.TRANSFER_RECEIPT else "bill"
            work.conflict(
                Kind.UNREADABLE,
                f"The total on this {paper} cannot be taken at face value (written over, "
                f"amended, or not adding up); I read {figure(documents[0].amount)}.",
                document=0,
            )
        else:
            work.conflict(
                Kind.UNREADABLE,
                f"One of the {len(documents)} totals cannot be taken at face value; I read "
                f"{_listed([_shown(d) for d in documents])}.",
            )
        return
    if verdict.confidence < threshold:
        if work.vouched:
            work.minor(
                Kind.UNSURE,
                f"confidence {verdict.confidence:.2f} is below {threshold:.2f}, "
                "but the caption's figures agree with the reading",
            )
        else:
            work.conflict(
                Kind.UNSURE,
                f"I am not sure I read this right: confidence {verdict.confidence:.2f} "
                f"is below {threshold:.2f}.",
            )
