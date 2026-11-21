"""Dividing one payment that covered several kinds of expense into shares."""

import logging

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

        receipt = message_from(asked)
        comment = f"{SHARE_OF_A_PAYMENT}, split by {message.sender_label}: {message.body}"
        filed: list[Outcome] = []
        for share in shares:
            reading = await self._read_share(asked, share, message.body)
            if reading is None:
                await self._say_in_group(
                    message,
                    "I could not read the photo again to divide it, so nothing was filed. "
                    "Please send the photo again.",
                )
                return await self._remember(
                    message, Action.IGNORED, f"could not re-read {asked.message_id} to divide it"
                )
            # Filed without asking matching, because a person has just said
            # what these are: offering a share to matching would have the
            # second one recognised as a near-duplicate of the first.
            filed.append(
                await self._create_regardless(receipt, reading, asked.photo_path, comment=comment)
            )

        await self._say_in_group(message, _split_confirmation(filed))
        await self._tell_owner(
            answer_notice(message, asked, "; ".join(outcome.detail for outcome in filed))
        )
        return filed[0]

    async def _read_share(
        self, asked: MessageRecord, share: Share, said: str
    ) -> ClassificationResult | None:
        """One share of a divided payment, read off the photo on its own.

        The amount is imposed rather than taken from the reading. It was
        decided by a person and checked against the receipt, and a model
        echoing a figure back is one more place for it to change.
        """
        if self._classify is None:
            return None
        image = await self._photo_again(asked)
        if image is None:
            log.warning("cannot get the photo for %s back to divide it", asked.message_id)
            return None

        caption = share_caption(
            what=share.what, amount_idr=share.amount_idr, said=said, caption=asked.body
        )
        try:
            result = await self._classify(image, caption)
        except Exception:
            log.exception("reading a share of message %s failed", asked.message_id)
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
