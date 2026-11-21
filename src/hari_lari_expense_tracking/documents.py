"""One photo that holds several separate documents, filed as one bill each."""

import logging

from . import trace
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


class Documents:
    """Photos of several bills: a marketplace page, a recap, or bills side by side."""

    async def _file_documents(
        self,
        message: Message,
        result: ClassificationResult,
        photo_path: str | None,
        comment: str,
        confirmed: bool,
        answered: bool = False,
        asked_why: str = "",
        may_ask: bool = True,
    ) -> Outcome:
        """One photo holding several bills, filed as one row per bill.

        Whether the bills are a marketplace page's seller orders, a recap's rows
        or four paper notas laid on a desk, each is matched on its own, as a
        bill photographed alone would be, and the whole photo is logged once,
        with the whole reading, so that an answer or a correction sees all of
        them. Matching is done for all of them before anything is written,
        because a question about one bill is a question about the photo and must
        not leave the others half filed.
        """
        verdict = result.classification
        documents = verdict.expenses
        url = telegram_message_url(message.chat.id, message.message_id)
        stated_on = find_date(message.body, message.received_on)

        existing = await self._expenses.load_expenses()
        matches = [
            await self._match(message, document, DocumentType.BILL, stated_on, existing)
            for document in documents
        ]
        trace.note(
            "documents",
            f"{len(documents)} documents",
            matches=[match.kind.value for match in matches],
            amounts=[document.amount for document in documents],
            confirmed=confirmed,
        )
        if not confirmed:
            for document, match in zip(documents, matches, strict=True):
                # Asked once already about this very thing, and a person has
                # answered: the answer stands rather than being asked for again.
                if match.kind is MatchKind.ASK and not (answered and match.reason in asked_why):
                    trace.note("gate:match", "ask", reason=match.reason)
                    if not may_ask:
                        return self._left_waiting(match.reason)
                    return await self._ask_human(
                        message,
                        result,
                        photo_path,
                        f"{document.recipient or 'one bill'}: {match.reason}",
                        match=match,
                        message_url=url,
                    )

        used: set[str] = set()
        created: list[ExpenseRecord] = []
        details: list[str] = []
        for document, match in zip(documents, matches, strict=True):
            row, merged = await self._merge_or_create(
                message, document, DocumentType.BILL, match, url, stated_on, comment, taken=used
            )
            if merged:
                details.append(
                    f"{row.expense_id}: {row.amount_k_idr} k IDR to {row.vendor} (merged)"
                )
            else:
                created.append(row)
                details.append(f"{row.expense_id}: {row.amount_k_idr} k IDR to {row.vendor}")

        detail = f"{len(documents)} bills, " + "; ".join(details)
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
