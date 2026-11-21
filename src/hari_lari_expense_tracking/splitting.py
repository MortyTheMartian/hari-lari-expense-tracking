"""Dividing one payment that covered several kinds of expense into shares."""

import logging
from collections.abc import Sequence

from . import trace
from .answers import answer_notice
from .brief import Part
from .classifier import ClassificationResult
from .expenses import (
    Share,
    divide,
)
from .outcome import Outcome, message_from
from .prompt import share_caption
from .reconcile import Finding, Kind, Standing
from .schema import (
    SHARE_OF_A_PAYMENT,
    Action,
    Classification,
    Currency,
)
from .store import MessageRecord
from .telegram import Message

log = logging.getLogger(__name__)


def _split_confirmation(filed: list["Outcome"]) -> str:
    """What the division came to, so it can be checked at a glance."""
    lines = [f"Divided into {len(filed)} expenses:"]
    lines += [f"  {outcome.detail}" for outcome in filed]
    return "\n".join(lines)


class Splitting:
    """One payment, several expenses."""

    async def _split(
        self, message: Message, asked: MessageRecord, verdict: Classification, parts: list[Part]
    ) -> Outcome:
        """Divide one payment into the expenses it actually covered.

        The only correction that can change what the books say was spent, so
        the arithmetic is checked before anything is written and a split that
        does not add up is refused. Each share goes back to the photo to be
        categorised on its own, because that is the whole point: a builder's
        wages belong under Construction Labour and a cook's under Staff
        Salary, and filing both under one heading is what was wrong with the
        payment in the first place.
        """
        expense = verdict.expense
        assert expense is not None
        total = expense.amount_idr
        shares, complaint = divide(total, parts) if total is not None else ([], "")
        trace.note(
            "split",
            "refused" if complaint or not shares else "divided",
            total=total,
            shares=[share.amount_idr for share in shares],
            complaint=complaint,
        )
        if complaint or not shares:
            await self._say_in_group(
                message, complaint or "I could not work out how to divide that one."
            )
            return await self._remember(
                message,
                Action.IGNORED,
                f"could not divide {asked.message_id}: {complaint or 'no parts given'}",
            )

        image = await self._photo_again(asked)
        if image is None:
            log.warning("cannot get the photo for %s back to divide it", asked.message_id)
        readings = await self._read_shares(image, shares, message.body, asked.body)
        if readings is None:
            await self._say_in_group(
                message,
                "I could not read the photo again to divide it, so nothing was filed. "
                "Please send the photo again.",
            )
            return await self._remember(
                message, Action.IGNORED, f"could not re-read {asked.message_id} to divide it"
            )

        receipt = message_from(asked)
        comment = f"{SHARE_OF_A_PAYMENT}, split by {message.sender_label}: {message.body}"
        filed = [
            # Filed without asking matching, because a person has just said
            # what these are: offering a share to matching would have the
            # second one recognised as a near-duplicate of the first.
            await self._create_regardless(receipt, reading, asked.photo_path, comment=comment)
            for reading in readings
        ]

        await self._say_in_group(message, _split_confirmation(filed))
        await self._tell_owner(
            answer_notice(message, asked, "; ".join(outcome.detail for outcome in filed))
        )
        return filed[0]

    async def _divide_as_stated(
        self,
        message: Message,
        result: ClassificationResult,
        photo_path: str | None,
        parts: Sequence[Part],
    ) -> Outcome:
        """Divide a payment the moment it arrives, as its caption divides it.

        "3.5j for the kitchen worker and 3.5j for the construction worker" on
        a 7,000,000 transfer is the division a question would have asked for,
        already given, and reconcile has checked that the shares add up. So
        each share is read off the photo for its category and filed, and
        nobody is asked. Nothing is filed unless every share could be read,
        and if one cannot, the group is asked to divide it instead.
        """
        expense = result.classification.expense
        assert expense is not None and expense.amount_idr is not None
        shares, complaint = divide(expense.amount_idr, list(parts))
        readings = None
        if not complaint and shares:
            image = await self._fetch_photo(message)
            readings = await self._read_shares(image, shares, message.body, message.body)
        trace.note(
            "split",
            "divided as the caption says" if readings else "could not divide as the caption says",
            shares=[share.amount_idr for share in shares],
            complaint=complaint,
        )
        if readings is None:
            finding = Finding(
                Kind.DIVISION,
                Standing.CONFLICT,
                "The caption divides this payment, but I could not read the photo again to "
                "file each share.",
            )
            return await self._ask_human(
                message, result, photo_path, finding.said, findings=[finding]
            )

        comment = f"{SHARE_OF_A_PAYMENT}, as the caption divides it: {message.body}"
        filed = [
            await self._create_regardless(message, reading, photo_path, comment=comment)
            for reading in readings
        ]
        return Outcome(
            Action.CREATED_EXPENSE,
            f"divided as the caption says into {len(filed)}: "
            + "; ".join(outcome.detail for outcome in filed),
        )

    async def _read_shares(
        self, image: bytes | None, shares: list[Share], said: str, caption: str
    ) -> list[ClassificationResult] | None:
        """Every share read, or None if any one could not be: half a division is worse."""
        if image is None:
            return None
        readings = []
        for share in shares:
            reading = await self._read_share(image, share, said, caption)
            if reading is None:
                return None
            readings.append(reading)
        return readings

    async def _read_share(
        self, image: bytes, share: Share, said: str, caption: str
    ) -> ClassificationResult | None:
        """One share of a divided payment, read off the photo on its own.

        The amount is imposed rather than taken from the reading. It was
        decided by a person and checked against the receipt, and a model
        echoing a figure back is one more place for it to change.
        """
        if self._classify is None:
            return None
        prompt = share_caption(
            what=share.what, amount_idr=share.amount_idr, said=said, caption=caption
        )
        try:
            result = await self._classify(image, prompt)
        except Exception:
            log.exception("reading a share of %s failed", share.what)
            return None

        verdict = result.classification
        if verdict.expense is None:
            return None
        return ClassificationResult(
            verdict.model_copy(
                update={
                    "covers_several": False,
                    "confidence": max(verdict.confidence, 0.9),
                    "documents": [
                        verdict.expense.model_copy(
                            update={
                                "amount": float(share.amount_idr),
                                "currency": Currency.IDR,
                            }
                        )
                    ],
                }
            ),
            result.usage,
        )
