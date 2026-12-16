"""Carrying out a plan: the one place filing writes to the books."""

import logging
from datetime import date

from . import trace
from .classifier import ClassificationResult
from .expenses import (
    build_expense,
    gap_note,
    merge_evidence,
    settle_with_early_transfer,
    settle_with_transfer,
)
from .outcome import Outcome, evidence_held, message_from, stored_verdict
from .plan import Plan, Step, StepKind
from .pricing import Usage
from .schema import Action, ExpenseRecord
from .sheets import telegram_message_url
from .telegram import Message

log = logging.getLogger(__name__)


class Executing:
    """Rows created, merged, settled or taken over, as a plan says."""

    async def _carry_out(
        self,
        message: Message,
        result: ClassificationResult,
        photo_path: str | None,
        plan: Plan,
        comment: str = "",
        stated_on: date | None = None,
    ) -> Outcome:
        """Write what the plan says, then log the message with the plan beside it.

        The plan was made against the books as they were read a moment ago,
        or, for one a question proposed, checked against them just now (see
        `Plan.stale_in`). Rows are found by id rather than by where they were,
        because rows above them may have moved.
        """
        documents = result.classification.expenses
        url = telegram_message_url(message.chat.id, message.message_id)
        steps = {step.kind for step in plan.steps}

        if StepKind.DIVIDE in steps:
            parts = next(step.parts for step in plan.steps if step.kind is StepKind.DIVIDE)
            return await self._divide_as_stated(message, result, photo_path, parts)
        if plan.hold is not None:
            trace.note("hold", "held for its bills", why=plan.reason)
            return await self._remember(
                message, Action.HELD, plan.reason, photo_path, result=result, plan=plan
            )

        rows = {row.expense_id: row for row in await self._expenses.load_expenses()}
        created: list[ExpenseRecord] = []
        merged: list[ExpenseRecord] = []
        settled: list[ExpenseRecord] = []
        # One per document, in the order they are on the page.
        details: list[str] = []
        early = ""
        for step in plan.steps:
            document = documents[step.document]
            if step.kind is StepKind.CREATE:
                row = build_expense(
                    document,
                    plan.document_type,
                    self._recipients,
                    message_url=url,
                    received_on=message.received_on,
                    comment=comment,
                    stated_on=stated_on,
                    expense_id=step.expense_id,
                )
                await self._expenses.append_expense(row)
                created.append(row)
                details.append(f"{row.expense_id}: {row.amount_k_idr} k IDR to {row.vendor}")
            elif step.kind is StepKind.MERGE:
                row = merge_evidence(
                    rows[step.expense_id or ""],
                    document,
                    plan.document_type,
                    url,
                    self._recipients,
                    stated_on,
                    message.received_on,
                )
                await self._expenses.update_expense(row)
                merged.append(row)
                details.append(
                    f"{row.expense_id}: {row.amount_k_idr} k IDR to {row.vendor} (merged)"
                )
            elif step.kind is StepKind.SETTLE:
                for expense_id in step.rows:
                    row = settle_with_transfer(
                        rows[expense_id],
                        document,
                        url,
                        self._recipients,
                        stated_on,
                        message.received_on,
                        step.note,
                    )
                    await self._expenses.update_expense(row)
                    settled.append(row)
            elif step.kind is StepKind.SETTLE_EARLY:
                early = await self._settle_early(step, message)

        if settled:
            return await self._remember(
                message,
                Action.SETTLED_MANY,
                plan.reason,
                photo_path,
                result=result,
                expense_id=settled[0].expense_id,
                message_url=url,
                plan=plan,
            )

        if result.classification.more_expenses:
            trace.note("file", "several bills on one photo", created=len(created))
            return await self._remember(
                message,
                Action.CREATED_EXPENSE if created else Action.ENRICHED_EXPENSE,
                f"{len(documents)} bills, " + "; ".join(details) + early,
                photo_path,
                result=result,
                expense_id=(created or merged)[0].expense_id,
                message_url=url,
                plan=plan,
            )

        if merged:
            row = merged[0]
            trace.note("file", "merged into a row", expense=row.expense_id)
            return await self._remember(
                message,
                Action.ENRICHED_EXPENSE,
                # What happened, not why it was ever in doubt. The doubt is
                # already recorded against the question that was asked, and
                # repeating it back as a confirmation reads like being asked
                # the same thing twice.
                f"{row.expense_id}: {row.amount_k_idr} k IDR to {row.vendor} "
                f"now has {evidence_held(row)}",
                photo_path,
                result=result,
                expense_id=row.expense_id,
                message_url=url,
                plan=plan,
            )

        row = created[0]
        trace.note("file", "new row", expense=row.expense_id)
        return await self._remember(
            message,
            Action.CREATED_EXPENSE,
            f"{row.expense_id}: {row.amount_k_idr} k IDR to {row.vendor}{early}",
            photo_path,
            result=result,
            expense_id=row.expense_id,
            message_url=url,
            plan=plan,
        )

    async def _settle_early(self, step: Step, message: Message) -> str:
        """Bills just filed take over a transfer that was filed before them.

        Returns a sentence to append to what was done, or nothing. The
        transfer was filed as an expense of its own when it arrived, since no
        bill existed to settle; once its bills are in, that row is the batch
        counted a second time, so each bill takes its evidence and the row goes.
        Read afresh, because the bills were written a moment ago and an update
        goes by the row number the sheet gave them.
        """
        existing = {row.expense_id: row for row in await self._expenses.load_expenses()}
        transfer = existing.get(step.expense_id or "")
        bills = [existing[expense_id] for expense_id in step.rows if expense_id in existing]
        if transfer is None or transfer.has_bill or len(bills) != len(step.rows):
            trace.note("early_transfer", "no longer stands", transfer=step.expense_id)
            return ""
        trace.note(
            "early_transfer",
            "bills settled by an earlier transfer",
            transfer=transfer.expense_id,
            bills=step.rows,
        )
        record = await self._record_at(transfer.transfer_photo_url, message.chat.id)
        verdict = stored_verdict(record) if record is not None else None
        # What the transfer really was, to the rupiah, when its reading is
        # still in the log; otherwise the thousand its row was rounded up to.
        paid = (
            verdict.expense.amount
            if verdict is not None and verdict.expense is not None
            else transfer.amount_k_idr * 1000
        )
        gap = gap_note(bills, paid)
        for bill in bills:
            await self._expenses.update_expense(
                settle_with_early_transfer(bill, transfer, self._recipients, gap)
            )
        # Last, because deleting a sheet row moves every row beneath it and the
        # updates above go by row number.
        await self._expenses.delete_expense(transfer)

        ids = ", ".join(bill.expense_id for bill in bills)
        if record is not None and verdict is not None:
            await self._remember(
                message_from(record),
                Action.SETTLED_MANY,
                f"settled {len(bills)} bills that arrived after it: {ids}",
                record.photo_path,
                result=ClassificationResult(verdict, Usage(self._model_name(), 0, 0, 0, 0)),
                expense_id=bills[0].expense_id,
                message_url=record.message_url,
            )
        return (
            f"; settled by the earlier transfer {transfer.expense_id} "
            f"({transfer.amount_k_idr} k IDR), whose row is replaced by "
            f"these {len(bills)}"
        )
