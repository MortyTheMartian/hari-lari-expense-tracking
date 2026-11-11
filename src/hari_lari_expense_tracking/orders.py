"""One photo of a marketplace page, filed as one bill per seller order."""

import logging

from .classifier import ClassificationResult
from .matching import MatchKind
from .outcome import Outcome
from .replies import find_date
from .schema import (
    Action,
    DocumentType,
    ExpenseRecord,
)
from .sheets import telegram_message_url
from .telegram import Message

log = logging.getLogger(__name__)


class Orders:
    """Marketplace pages that list several sellers' orders."""

    async def _file_orders(
        self,
        message: Message,
        result: ClassificationResult,
        photo_path: str | None,
        comment: str,
        confirmed: bool,
    ) -> Outcome:
        """One photo of a marketplace page, filed as one bill per seller order.

        Every order is matched on its own, as a bill photographed alone would
        be, and the whole photo is logged once, with the whole reading, so that
        an answer or a correction sees all the orders. Matching is done for all
        of them before anything is written, because a question about one order
        is a question about the photo and must not leave the others half filed.
        """
        verdict = result.classification
        orders = verdict.expenses
        url = telegram_message_url(message.chat.id, message.message_id)
        stated_on = find_date(message.body, message.received_on)

        existing = await self._expenses.load_expenses()
        matches = [
            await self._match(message, order, DocumentType.BILL, stated_on, existing)
            for order in orders
        ]
        if not confirmed:
            for order, match in zip(orders, matches, strict=True):
                if match.kind is MatchKind.ASK:
                    return await self._ask_human(
                        message,
                        result,
                        photo_path,
                        f"{order.recipient or 'one order'}: {match.reason}",
                        match=match,
                        message_url=url,
                    )

        used: set[str] = set()
        created: list[ExpenseRecord] = []
        details: list[str] = []
        for order, match in zip(orders, matches, strict=True):
            row, merged = await self._merge_or_create(
                message, order, DocumentType.BILL, match, url, stated_on, comment, taken=used
            )
            if merged:
                details.append(
                    f"{row.expense_id}: {row.amount_k_idr} k IDR to {row.vendor} (merged)"
                )
            else:
                created.append(row)
                details.append(f"{row.expense_id}: {row.amount_k_idr} k IDR to {row.vendor}")

        detail = f"{len(orders)} orders, " + "; ".join(details)
        detail += await self._settle_early_transfer(created, message)
        return await self._remember(
            message,
            Action.CREATED_EXPENSE if created else Action.ENRICHED_EXPENSE,
            detail,
            photo_path,
            result=result,
            expense_id=created[0].expense_id if created else next(iter(used)),
            message_url=url,
        )
