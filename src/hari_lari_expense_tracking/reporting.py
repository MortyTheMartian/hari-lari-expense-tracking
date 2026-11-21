"""Saying things in the group and writing every outcome to the log."""

import logging
from collections.abc import Sequence

from . import trace
from .classifier import ClassificationResult
from .matching import Match
from .outcome import Outcome, evidence_held
from .plan import Plan
from .pricing import Usage
from .reconcile import Finding, Kind, Standing, figure
from .schema import (
    LOCAL_TZ,
    Action,
    Classification,
    DocumentType,
)
from .sheets import telegram_message_url
from .store import MessageRecord
from .telegram import Message, Update

log = logging.getLogger(__name__)

# Questions put to the group about one receipt before it is parked. A receipt
# that two questions could not settle is not settled by a third, and a bot that
# keeps asking is worse than one that stops and says so.
MAX_QUESTIONS = 2


def what_to_reply(
    verdict: Classification, match: Match | None = None, findings: Sequence[Finding] = ()
) -> str:
    """What would actually unblock this, said in one line.

    An amount nobody could read is the expensive case: one number settles both
    the bill and the transfer that was waiting on it, so it is worth asking for
    plainly rather than leaving a person to work out what is wanted. A
    discrepancy reconcile found is answered in its own terms: a count that
    disagrees by the bills' totals, a total in doubt by the one figure.
    """
    conflict = next((f for f in findings if f.standing is Standing.CONFLICT), None)
    if conflict is not None:
        reply = _reply_to(conflict, verdict)
        if reply:
            return reply
        # Only on a question about the reading itself. One about what a
        # transfer pays is answered by the bills, and offering to divide it
        # there invites splitting a reimbursement by category.
        if verdict.covers_several and verdict.expense is not None:
            return _how_to_divide(verdict.expense.amount)
    if verdict.more_expenses:
        return (
            f"Reply 'ok' to file all {len(verdict.expenses)} bills as read, or say which "
            "bill is wrong and what its total is."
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


def _reply_to(conflict: Finding, verdict: Classification) -> str:
    """The answer a discrepancy asks for, or empty to fall back on the usual ones."""
    documents = verdict.expenses
    as_read = (
        "the bill as I read it"
        if len(documents) == 1
        else (f"the {len(documents)} bills as I read them")
    )
    if conflict.kind in (Kind.COUNT, Kind.FIGURES):
        example = ", ".join(figure(amount) for amount in conflict.stated)
        listing = f", for example '{example}'" if example else ""
        return (
            f"Reply 'ok' to file {as_read}, or with every bill's total in the order "
            f"they appear{listing}."
        )
    if conflict.kind is Kind.TOTAL:
        return f"Reply 'ok' to file {as_read}, or say which bill is wrong and what its total is."
    if conflict.kind is Kind.DIVISION and verdict.expense is not None:
        return _how_to_divide(verdict.expense.amount)
    if conflict.kind is Kind.UNREADABLE and len(documents) == 1:
        return (
            f"Reply 'ok' if {figure(documents[0].amount)} is right, or with the correct "
            "total in IDR."
        )
    if conflict.kind is Kind.UNREADABLE:
        return f"Reply 'ok' to file {as_read}, or say which bill is wrong and what its total is."
    if conflict.kind is Kind.MISSING_BILLS:
        return (
            "Send the missing bills and I will settle them with it, or reply 'alone' to "
            "file this transfer as its own expense."
        )
    return ""


def _how_to_divide(total: float) -> str:
    # The example carries the shape of an answer rather than demanding it:
    # "the rest" is how people divide a payment out loud, and typing every
    # figure when one can be worked out is the sort of thing that gets a
    # correction left undone.
    return (
        "How should I divide it? Reply with the parts, for example "
        f"'{_a_plausible_share(total)} for the first, the rest for the other', "
        "or 'ok' to file it whole as read."
    )


def _unstop(sentence: str) -> str:
    return sentence.rstrip(" .")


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
        findings: Sequence[Finding] = (),
        plan: Plan | None = None,
    ) -> Outcome:
        """Put the receipt to the group. `plan` is what a yes will carry out."""
        if await self._log.times_asked(message.chat.id, message.message_id) >= MAX_QUESTIONS:
            return await self._park(message, result, photo_path, why, message_url)
        pending = await self._recent_questions(message)
        text = self._question(message, result, why, match, pending, findings)
        trace.note("ask", "asked the group", why=why, also_waiting=len(pending))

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
            plan=plan,
        )

    async def _park(
        self,
        message: Message,
        result: ClassificationResult,
        photo_path: str | None,
        why: str,
        message_url: str | None = None,
    ) -> Outcome:
        """Stop asking about a receipt, and tell the owner it needs a person.

        Parked is not open: the log's newest word on the receipt is no longer a
        question, so no answer replays it and no gate asks about it again. The
        group is told so that the silence is not mistaken for agreement, and the
        owner gets everything needed to file it by hand.
        """
        verdict = result.classification
        trace.note("park", "asked twice already", why=why)
        await self._say_in_group(
            message,
            f"I have asked about this {MAX_QUESTIONS} times and still cannot settle it, so I "
            "am leaving it out of the books for now and have told the owner.",
        )
        link = message_url or telegram_message_url(message.chat.id, message.message_id)
        await self._tell_owner(
            f"Parked after {MAX_QUESTIONS} questions, nothing filed: message "
            f"{message.message_id} from {message.sender_label or 'someone'}.\n\n"
            f"Still undecided: {why}\n"
            f"What I saw: {verdict.note}\n"
            f"The sender wrote: {message.body or '(no caption)'}\n"
            f"{link}"
        )
        return await self._remember(
            message,
            Action.PARKED,
            f"parked after {MAX_QUESTIONS} questions: {why}",
            photo_path,
            result=result,
            message_url=message_url,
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
        await self._record_bot_said(message, text, sent)
        return sent.message_id

    async def _record_bot_said(self, replied_to: Message, text: str, sent: Message) -> None:
        """Put the bot's own words in the log, beside the messages they answered.

        Without this the log holds only what people said, so a question asked
        three times looks like one question and nothing can show which wording
        an answer was given to. The record is keyed by the bot's own message id,
        so it never collides with a receipt, and `detail` names the message it
        replied to. A failure to write it must not undo the reply already sent.
        """
        try:
            await self._log.record(
                MessageRecord(
                    chat_id=replied_to.chat.id,
                    message_id=sent.message_id,
                    message_date=sent.date,
                    sender="bot",
                    body=text,
                    action=Action.BOT_SAID,
                    detail=f"reply to {replied_to.message_id}",
                )
            )
        except Exception:
            log.exception("could not log what the bot said in reply to %s", replied_to.message_id)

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
        findings: Sequence[Finding] = (),
    ) -> str:
        """Everything needed to answer from a phone, without opening the sheet.

        It opens with the discrepancy itself, figures and all ("You said 4
        bills; I can read 3: ..."), because that is what the person has to
        settle, and a heading that only says a decision is needed leaves them
        to find out which one from the lines below.
        """
        verdict = result.classification
        conflicts = [f for f in findings if f.standing is Standing.CONFLICT]
        if conflicts:
            lead = [f"{_unstop(f.said)}." for f in conflicts]
        else:
            lead = [f"I need a decision on this expense: {_unstop(why)}."]
        lines = [*lead, "", f"What I saw: {verdict.note}"]
        if verdict.more_expenses:
            lines += ["", f"{len(verdict.expenses)} bills on this photo:"]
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
        lines += ["", what_to_reply(verdict, match, conflicts)]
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
        plan: Plan | None = None,
    ) -> Outcome:
        verdict: Classification | None = result.classification if result else None
        photo = message.largest_photo
        if result is not None:
            usage = result.usage
        trace.planned(plan.for_trace() if plan is not None else None)
        decisions = trace.current()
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
                trace=decisions.snapshot(action.value, detail) if decisions else None,
                plan=plan.model_dump(mode="json") if plan is not None else None,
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
