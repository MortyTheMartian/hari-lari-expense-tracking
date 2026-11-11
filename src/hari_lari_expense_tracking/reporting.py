"""Saying things in the group and writing every outcome to the log."""

import logging

from .classifier import ClassificationResult
from .matching import Match
from .outcome import Outcome, evidence_held
from .pricing import Usage
from .schema import (
    LOCAL_TZ,
    Action,
    Classification,
    DocumentType,
)
from .store import MessageRecord
from .telegram import Message, Update

log = logging.getLogger(__name__)


def _what_to_reply(verdict: Classification, match: Match | None = None) -> str:
    """What would actually unblock this, said in one line.

    An amount nobody could read is the expensive case: one number settles both
    the bill and the transfer that was waiting on it, so it is worth asking for
    plainly rather than leaving a person to work out what is wanted.
    """
    if verdict.covers_several and verdict.expense is not None:
        # The example carries the shape of an answer rather than demanding it:
        # "the rest" is how people divide a payment out loud, and typing every
        # figure when one can be worked out is the sort of thing that gets a
        # correction left undone.
        return (
            "How should I divide it? Reply with the parts, for example "
            f"'{_a_plausible_share(verdict.expense.amount)} for the first, the rest for "
            "the other', or 'ok' to file it whole as read."
        )
    if verdict.more_expenses:
        return (
            f"Reply 'ok' to file all {len(verdict.expenses)} orders as read, or say which "
            "order is wrong and what its total is."
        )
    if match is not None and match.missing_k is not None:
        return (
            f"Reply with the total of the missing bill in IDR (about "
            f"{match.missing_k} k), or 'alone' to file this transfer as its own expense."
        )
    if verdict.document_type is DocumentType.TRANSFER_RECEIPT:
        # A figure typed here is read as the missing bill's, never as this
        # transfer's: a bank screenshot's total was never in doubt.
        return (
            "Reply with the total of the bill I could not read, "
            "or 'alone' to file this transfer as its own expense."
        )
    expense = verdict.expense
    if expense is None or expense.amount <= 0:
        return "Reply with the total in IDR, or 'no' if this is not an expense."
    return "Reply 'ok' to file it as read, or with the correct total in IDR."


def _a_plausible_share(total: float) -> str:
    """A round figure under the total, so the example reads like a real answer."""
    half = int(total) // 2
    millions = max(1, half // 1_000_000)
    return f"{millions}jt" if millions * 1_000_000 < total else f"{half:,}".replace(",", ".")


class Reporting:
    """Questions asked, the log written, the owner told."""

    async def _ask_human(
        self,
        message: Message,
        result: ClassificationResult,
        photo_path: str | None,
        why: str,
        match: Match | None = None,
        message_url: str | None = None,
    ) -> Outcome:
        pending = await self._recent_questions(message)
        text = self._question(message, result, why, match, pending)

        # Asked in the group, as a reply to the receipt itself. The photos are
        # here, so this is where the question can actually be looked at and
        # answered; a direct message would mean scrolling back to the group to
        # see what it was about.
        question_message_id = await self._say_in_group(message, text)
        return await self._remember(
            message,
            Action.ASKED_HUMAN,
            why,
            photo_path,
            result=result,
            message_url=message_url,
            question_message_id=question_message_id,
        )

    async def _say_in_group(self, message: Message, text: str) -> int | None:
        """The id of the question, which is what an answer will reply to."""
        try:
            sent = await self._telegram.send_message(
                message.chat.id, text, reply_to_message_id=message.message_id
            )
        except Exception:
            log.exception("could not ask the group about message %s", message.message_id)
            # Otherwise nobody learns the group was never told: a refused split
            # timed out here and the person who typed it saw only silence.
            await self._tell_owner(
                f"I could not reach the group about message {message.message_id}, so "
                f"it never saw this reply: {text}"
            )
            return None
        return sent.message_id

    async def _tell_owner(self, text: str) -> None:
        """A quiet copy for the owner, who asked to be told what was answered."""
        owner = self._settings.telegram_owner_chat_id
        if owner is None:
            return
        try:
            await self._telegram.send_message(owner, text)
        except Exception:
            log.exception("could not send the owner a copy")

    async def report_failure(self, update: Update, error: BaseException) -> None:
        """Tell the owner an update was lost, so the log line is not the only record.

        Only the kind of error goes out, never its text: HTTP errors from the
        Bot API carry the request URL, and that URL holds the bot token.
        """
        message = update.effective_message
        where = (
            f"message {message.message_id} in chat {message.chat.id}"
            if message is not None
            else "an update with no message"
        )
        await self._tell_owner(
            f"Update {update.update_id} failed and will not be retried ({where}): "
            f"{type(error).__name__}. Nothing was filed for it; re-send the receipt "
            "once the cause is fixed. The server log has the details."
        )

    def _question(
        self,
        message: Message,
        result: ClassificationResult,
        why: str,
        match: Match | None = None,
        pending: list[MessageRecord] | None = None,
    ) -> str:
        """Everything needed to answer from a phone, without opening the sheet."""
        verdict = result.classification
        lines = [
            "I need a decision on an expense.",
            "",
            f"Why: {why}.",
            f"What I saw: {verdict.note}",
        ]
        if verdict.more_expenses:
            lines += ["", f"{len(verdict.expenses)} seller orders on this photo:"]
            for order in verdict.expenses:
                lines.append(
                    f"  {order.amount:,.0f} {order.currency.value}  "
                    f"{order.recipient or 'not legible'}  ({order.description})"
                )
        elif verdict.expense is not None:
            expense = verdict.expense
            lines += [
                "",
                f"Date      : {expense.document_date or 'not legible'}",
                f"Amount    : {expense.amount:,.0f} {expense.currency.value}",
                f"Paid to   : {expense.recipient or 'not legible'}",
                f"Category  : {expense.category_1.value} / {expense.category_2.value}",
                f"For       : {expense.description}",
            ]
        if match is not None and match.candidates:
            lines += ["", "Already on file:"]
            for candidate in match.candidates[:6]:
                lines.append(
                    f"  {candidate.expense_id}  {candidate.expense_date or 'undated'}  "
                    f"{candidate.amount_k_idr} k IDR  {' / '.join(candidate.parties)}  "
                    f"({evidence_held(candidate)})"
                )
        if pending:
            lines += ["", "I also gave up on these recently, which may be the gap:"]
            for record in pending[:3]:
                when = record.received_at.astimezone(LOCAL_TZ).strftime("%H:%M")
                lines.append(f"  {when}  {record.summary}")
        if message.body:
            lines += ["", f"The sender wrote: {message.body}"]
        lines += ["", _what_to_reply(verdict, match)]
        return "\n".join(lines)

    async def _remember(
        self,
        message: Message,
        action: Action,
        detail: str,
        photo_path: str | None = None,
        result: ClassificationResult | None = None,
        expense_id: str | None = None,
        message_url: str | None = None,
        question_message_id: int | None = None,
        usage: Usage | None = None,
    ) -> Outcome:
        verdict: Classification | None = result.classification if result else None
        photo = message.largest_photo
        if result is not None:
            usage = result.usage
        await self._log.record(
            MessageRecord(
                question_message_id=question_message_id,
                chat_id=message.chat.id,
                message_id=message.message_id,
                message_date=message.date,
                sender=message.sender.label if message.sender else "",
                has_photo=photo is not None,
                body=message.body,
                action=action,
                detail=detail,
                photo_path=photo_path,
                file_id=photo.file_id if photo else None,
                message_url=message_url,
                expense_id=expense_id,
                kind=verdict.kind.value if verdict else "",
                confidence=verdict.confidence if verdict else 0.0,
                classification=verdict.model_dump(mode="json") if verdict else None,
                model=usage.model if usage else "",
                input_tokens=usage.input_tokens if usage else 0,
                cached_input_tokens=usage.cached_input_tokens if usage else 0,
                output_tokens=usage.output_tokens if usage else 0,
                reasoning_tokens=usage.reasoning_tokens if usage else 0,
                cost_usd=usage.cost_usd if usage else 0.0,
            )
        )
        return Outcome(action, detail)

    def _model_name(self) -> str:
        return self._settings.openai_model
