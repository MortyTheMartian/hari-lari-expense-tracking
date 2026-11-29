"""Turning a classified document into a row, or into evidence for one."""

import secrets
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING

from .recipients import UNKNOWN, RecipientBook
from .schema import (
    DATE_GIVEN_BY_HAND,
    DocumentType,
    ExpenseRecord,
    ExtractedExpense,
    evidence_for,
    is_dated_by_hand,
    new_expense_id,
    round_up_to_k_idr,
)

if TYPE_CHECKING:
    from .brief import Part


# Figures people quote come off bills rounded up to the thousand, so each part
# may be that far from what it really cost.
ROUNDING_IDR_PER_PART = 1_000

# How a reading says it could not tell what was bought. Such a description says
# less than the transfer's "oat milk" it would replace.
_HEDGES = ("unidentified", "unknown", "unclear", "unspecified", "illegible", "unreadable")


def says_what_was_bought(description: str) -> bool:
    text = description.casefold()
    return bool(text.strip()) and not any(hedge in text for hedge in _HEDGES)


@dataclass(frozen=True)
class Share:
    """One part of a payment that covered more than one kind of expense."""

    amount_idr: int
    what: str


def divide(total_idr: int, parts: Sequence["Part"]) -> tuple[list[Share], str]:
    """The shares of one payment, or why they cannot be trusted.

    Splitting is the one correction that can change what the books say was
    spent, so the arithmetic is checked here and nowhere else. Shares that do
    not add up to the receipt are refused rather than filed: a split that
    loses 500 k leaves no trace of the money, and one that gains 500 k invents
    it. Both are worse than asking again.

    One share may be left for the remainder, which is how people actually
    speak -- "1,5jt was the security guard, the rest is wages" -- and the
    amount is worked out rather than typed. Shares may instead be given as
    parts of the whole, "half half" or "60/40", and are then worked out too.
    """
    if len(parts) < 2:
        return [], "I need at least two parts to divide it into."

    unstated = [part for part in parts if part.is_the_rest]
    if len(unstated) > 1:
        return [], "Only one part can be the remainder; the others need an amount."
    if any(part.percent is not None for part in parts):
        return _by_proportion(total_idr, parts)
    for part in parts:
        if part.amount_idr is not None and part.amount_idr <= 0:
            return [], f"{part.what} came to nothing, which cannot be right."

    stated = sum(part.amount_idr or 0 for part in parts)
    if unstated:
        remainder = total_idr - stated
        if remainder <= 0:
            return [], (
                f"The parts already come to {_rupiah(stated)} of {_rupiah(total_idr)}, "
                "so there is nothing left over."
            )
        return [
            Share(part.amount_idr if part.amount_idr is not None else remainder, part.what)
            for part in parts
        ], ""

    if stated != total_idr:
        short = total_idr - stated
        allowance = ROUNDING_IDR_PER_PART * len(parts)
        if abs(short) <= allowance:
            # Figures quoted off bills rounded to the thousand are each up to
            # 1 k out, so a gap this small is the rounding and not a mistake.
            # The largest share absorbs it, where it is the smallest fraction
            # of itself, so the rows still add up to the receipt exactly.
            shares = [Share(part.amount_idr or 0, part.what) for part in parts]
            largest = max(range(len(shares)), key=lambda i: shares[i].amount_idr)
            adjusted = shares[largest].amount_idr + short
            if adjusted > 0:
                shares[largest] = Share(adjusted, shares[largest].what)
                return shares, ""
        missing = "short by" if short > 0 else "over by"
        return [], (
            f"Those parts come to {_rupiah(stated)}, {missing} {_rupiah(abs(short))} "
            f"against the {_rupiah(total_idr)} on the receipt. Rounding to the thousand "
            f"explains up to {_rupiah(allowance)} here, and this is more than that."
        )
    return [Share(part.amount_idr or 0, part.what) for part in parts], ""


def _by_proportion(total_idr: int, parts: Sequence["Part"]) -> tuple[list[Share], str]:
    """Shares given as parts of the whole, in rupiah.

    Every share but one is a whole thousand, and the one left absorbs the odd
    rupiah: the rest when there is one, the last share otherwise. The sheet
    rounds each row up to the thousand, so exact halves of 6,322,581 would be
    filed as 3,162 k twice, 1 k more than the 6,323 k that was sent.
    """
    if any(part.amount_idr is not None for part in parts):
        return [], (
            "Give every part as a figure or every part as a share of the whole, not some of each."
        )
    for part in parts:
        if part.percent is not None and not 0 < part.percent < 100:
            return [], f"{part.what} was given {part.percent:g}% of it, which cannot be right."

    given = sum(part.percent or 0 for part in parts)
    rest = next((index for index, part in enumerate(parts) if part.is_the_rest), None)
    if rest is not None and given >= 100:
        return [], f"The shares already come to {given:g}% of it, so there is nothing left over."
    # Thirds written as 33.33 each come to 99.99, which is all of it.
    if rest is None and abs(given - 100) > 1:
        return [], f"Those shares come to {given:g}% of the payment rather than all of it."

    absorbs = rest if rest is not None else len(parts) - 1
    amounts: list[int] = []
    for index, part in enumerate(parts):
        if index == absorbs:
            amounts.append(0)
            continue
        exact = total_idr * (part.percent or 0) / 100
        thousands = int(exact // 1_000) * 1_000
        amounts.append(thousands if thousands > 0 else int(exact))
    amounts[absorbs] = total_idr - sum(amounts)
    if any(amount <= 0 for amount in amounts):
        return [], f"{_rupiah(total_idr)} is too little to divide that way."
    return [Share(amount, part.what) for amount, part in zip(amounts, parts, strict=True)], ""


def _rupiah(amount: int) -> str:
    return f"{amount:,} IDR".replace(",", ".")


def caption_comment(note: str) -> str:
    """How a disagreement between the caption and the document reads on the row."""
    return f"caption used: {note.rstrip('.')}"


def build_expense(
    incoming: ExtractedExpense,
    document_type: DocumentType,
    recipients: RecipientBook,
    message_url: str | None,
    received_on: date,
    comment: str = "",
    stated_on: date | None = None,
    expense_id: str | None = None,
) -> ExpenseRecord:
    """A new row. The k IDR figure is computed here, never by the classifier.

    Dated by the first of three that is known: the day a person typed beside
    the photo (`stated_on`), then the date the document itself carries, then
    the day it reached the group. A transfer arriving later moves the date to
    the day the money left, unless the date was typed, which is marked on the
    row so that it can tell.

    `expense_id` is the id a plan gave the row before it was written, so the
    row it filed is the row it planned around.
    """
    exact = incoming.amount_idr
    if exact is None:
        raise ValueError(
            f"{incoming.currency.value} cannot be written to an IDR sheet without a rate"
        )
    evidence = evidence_for(document_type)
    # The model is told to give no date rather than a day the document does
    # not carry, so what it returns is a whole date or nothing. A bill cannot
    # have been written after it was photographed, though, so one dated later
    # than that is a misreading and the day it arrived is the better guess.
    printed_on = incoming.date_near(received_on)
    if printed_on is not None and not evidence.transfer and printed_on > received_on:
        printed_on = None
    expense_date = stated_on or printed_on or received_on
    if incoming.caption_note:
        # The caption won, so the row carries the figure it stated. What the
        # photo said instead is kept here, where whoever reads the sheet sees it.
        comment = _note(comment, caption_comment(incoming.caption_note))
    if stated_on is not None:
        comment = _note(comment, DATE_GIVEN_BY_HAND)
    elif printed_on is None and (misread := incoming.misread_date_note(received_on)):
        # A date typed by hand needs no note: the printed one was not used.
        comment = _note(comment, misread)
    return ExpenseRecord(
        expense_id=expense_id or new_expense_id(expense_date, secrets.token_hex(3)),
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
    stated_on: date | None = None,
    received_on: date | None = None,
) -> ExpenseRecord:
    """Add a second document to an expense we already hold.

    Each document fills its own half of the row: the bill says what was bought
    and from whom, the transfer says when the money left and who received it.
    The totals are not touched, because overwriting a bill's amount with a
    transfer amount would silently rewrite history when the two legitimately
    differ, as they do when one transfer settles two bills.

    `stated_on` is a date typed beside the arriving document, which dates the
    row in place of the transfer's own, whichever of the two arrives second.
    Neither displaces a date already typed.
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
        # The bill is the better authority on what was bought: its itemised
        # "strawberries and watermelon" over the transfer's "fruits", and a
        # detail it supplies fills a gap the transfer could not.
        if says_what_was_bought(incoming.description):
            updates["description"] = incoming.description
        if existing.category_3 is None and incoming.category_3 is not None:
            updates["category_3"] = incoming.category_3
        if stated_on is not None and not is_dated_by_hand(existing.comment):
            updates["expense_date"] = stated_on
            updates["comment"] = _note(existing.comment, DATE_GIVEN_BY_HAND)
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
        # Until now the date was the bill's, or the day it was sent. This is the
        # outflow, which outranks both, but not a day a person typed: that is
        # the one date nobody read off a photo, and the reason it was typed at
        # all is usually that the photo would have got it wrong.
        if not is_dated_by_hand(existing.comment):
            if stated_on is not None:
                updates["expense_date"] = stated_on
                updates["comment"] = _note(existing.comment, DATE_GIVEN_BY_HAND)
            elif (printed := incoming.date_near(received_on)) is not None:
                updates["expense_date"] = printed
            elif note := incoming.misread_date_note(received_on):
                updates["comment"] = _note(existing.comment, note)

    if incoming.caption_note:
        updates["comment"] = _note(
            str(updates.get("comment", existing.comment)), caption_comment(incoming.caption_note)
        )
    return existing.model_copy(update=updates)


def settle_with_transfer(
    existing: ExpenseRecord,
    incoming: ExtractedExpense,
    message_url: str | None,
    recipients: RecipientBook,
    stated_on: date | None = None,
    received_on: date | None = None,
    gap: str = "",
) -> ExpenseRecord:
    """One of several bills paid off by a single transfer.

    The transfer's amount is the total of them all, so unlike an ordinary merge
    the amount on each row must be left exactly as its own bill stated it.
    """
    merged = merge_evidence(
        existing,
        incoming,
        DocumentType.TRANSFER_RECEIPT,
        message_url,
        recipients,
        stated_on,
        received_on,
    )
    comment = _note(merged.comment, "settled together with other bills")
    return merged.model_copy(update={"comment": _note(comment, gap) if gap else comment})


def settle_with_early_transfer(
    bill: ExpenseRecord, transfer: ExpenseRecord, recipients: RecipientBook, gap: str = ""
) -> ExpenseRecord:
    """A bill paid off by a transfer that was filed before the bill arrived.

    The transfer's own row is what carries its evidence, so the bill takes it
    over from there, and the amount stays exactly what the bill stated. The
    transfer's date outranks the bill's, as it does when the order is the other
    way round, but never a date a person typed on the bill.
    """
    updates: dict[str, object] = {
        "transfer_sent": True,
        "transfer_photo_url": transfer.transfer_photo_url,
        "transfer_txn_id": bill.transfer_txn_id or transfer.transfer_txn_id,
    }
    paid_to = transfer.vendor
    if paid_to != UNKNOWN and not any(recipients.same(paid_to, party) for party in bill.parties):
        updates["reimbursed_to"] = paid_to
    if not is_dated_by_hand(bill.comment) and transfer.expense_date is not None:
        updates["expense_date"] = transfer.expense_date
        if is_dated_by_hand(transfer.comment):
            updates["comment"] = _note(bill.comment, DATE_GIVEN_BY_HAND)
    merged = bill.model_copy(update=updates)
    comment = _note(merged.comment, "settled together with other bills")
    return merged.model_copy(update={"comment": _note(comment, gap) if gap else comment})


def _k(idr: float) -> str:
    """Rupiah as thousands, without a trailing .0: 430800 is '430.8', 432000 is '432'."""
    return f"{idr / 1000:,.1f}".removesuffix(".0")


def gap_note(bills: Sequence[ExpenseRecord], transfer_idr: float) -> str:
    """What to write on each bill when its batch and the transfer differ a little.

    Each bill is stored rounded up to the thousand, so a batch that paid exactly
    the transfer still reads a little over it, and a transfer typed by a person
    may be off by a few hundred. Matching accepts the difference; this keeps it
    visible on the row, so nobody wonders later why the figures do not agree.
    Nothing is written when the two agree.
    """
    total = sum(bill.amount_k_idr for bill in bills) * 1000
    if abs(total - transfer_idr) < 1:
        return ""
    return (
        f"{len(bills)} bills total {_k(total)} k against a transfer of {_k(transfer_idr)} k; "
        f"gap of {_k(abs(total - transfer_idr))} k accepted"
    )


def _note(comment: str, addition: str) -> str:
    """Append to the comment without repeating or clobbering what is there."""
    if addition in comment:
        return comment
    return f"{comment}; {addition}" if comment else addition
