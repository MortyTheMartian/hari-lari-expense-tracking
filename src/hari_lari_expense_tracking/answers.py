"""Reading a typed answer to an open question and acting on it."""

import logging
from datetime import timedelta

from . import trace
from .brief import Brief, Intent, Part
from .classifier import ClassificationResult
from .dialogue import asked_at, misfit
from .expenses import (
    build_expense,
)
from .listening import RECENT_MESSAGES, Heard, plainly, replied_to_id, the_bill_among
from .matching import MatchKind, find_match, paid_by_named_transfer
from .outcome import Outcome, message_from, stored_plan, stored_verdict
from .plan import Situation, Status, StepKind, plan_paid_by
from .pricing import Usage
from .prompt import correction_caption
from .replies import find_date, parse_reply, what_went_wrong
from .reporting import MAX_QUESTIONS
from .schema import (
    Action,
    Classification,
    Currency,
    DocumentType,
    ExpenseRecord,
    MessageKind,
    round_up_to_k_idr,
)
from .sheets import telegram_message_url
from .store import MessageRecord
from .telegram import Message
from .understand import ReadBy, Reading

log = logging.getLogger(__name__)


# How far back a question looks for other photos recently given up on. Long
# enough to cover a batch being photographed one receipt at a time, short enough
# that an unrelated question from the morning is not offered as the explanation.
# It no longer limits which questions are open: that is `chasing.py`'s job.
QUESTION_MEMORY = timedelta(minutes=30)

# Said once, instead of a reply the bot has already given lately (see `_say_once`).
PASSED_ON = (
    "I still cannot act on this, so I have passed it to the owner instead of repeating myself."
)


def _with_amount(verdict: Classification, amount_idr: int | None, said: str) -> Classification:
    """A person's correction over the top of what the model read.

    All this can take from an answer is the figure, so it is the fallback for
    when the photo cannot go back to the model, not the usual path.
    """
    expense = verdict.expense
    if amount_idr is not None and expense is not None:
        # The currency goes with the amount: a total typed into the group is
        # rupiah, whatever the model thought it was looking at.
        expense = expense.model_copy(update={"amount": float(amount_idr), "currency": Currency.IDR})
    return verdict.model_copy(
        update={
            "documents": [expense, *verdict.more_expenses] if expense else verdict.documents,
            "kind": MessageKind.EXPENSE,
            "confidence": 1.0,
            "note": f"{verdict.note} Corrected in the group: {said}.",
        }
    )


def _confirmation(outcome: "Outcome", settled: list[str]) -> str:
    """Said back in the group, so an answer is visibly acted on."""
    lines = [f"Done: {outcome.detail}"]
    if settled:
        lines += ["", "That also closed:"]
        lines += [f"  {detail}" for detail in settled]
    return "\n".join(lines)


def answer_notice(message: Message, asked: MessageRecord, outcome: str) -> str:
    """The copy the owner asked for: what was answered, and by whom."""
    return (
        f"{message.sender_label or 'Someone'} answered a question in the group.\n\n"
        f"About  : {asked.summary}\n"
        f"Said   : {message.body}\n"
        f"Result : {outcome}"
    )


class Answers:
    """What happens when someone replies to a question."""

    async def _act_on_answer(self, message: Message, heard: Heard) -> Outcome | None:
        """Act on a message as an answer to a question, if that is what it is.

        None when it is not an answer at all, so ordinary conversation falls
        through to the usual handling. Anyone in the group may answer, because
        whoever bought the thing knows what it cost, and waiting for the owner
        is what leaves a batch open; the owner is told afterwards instead.

        A receipt already in the books that the message replies to is listed
        first among `heard.questions`: replying to it reopens it, so the answer
        is read against it, and its row is withdrawn only once the answer is
        understood.
        """
        questions = heard.questions
        targeted = heard.targeted
        reading = heard.reading
        stale = await self._already_settled(message, questions, heard.asked_as)
        if stale is not None:
            trace.note("already_settled", "told it was settled")
            return stale
        if not questions:
            return await self._loose_follow_up(message) or await self._nothing_waiting(
                message, reading, heard.set_aside
            )

        asked, intent, amount = self._understand(message, heard)
        trace.note(
            "understand_answer",
            intent.value if intent else "not an answer",
            answers=asked.message_id if asked else None,
            amount_idr=amount,
            open_questions=[question.message_id for question in questions],
            read_by=reading.read_by.value,
        )
        if asked is None:
            if intent is None:
                return None
            # A reply to the question names the receipt even when the words
            # cannot be used, so the question is put again more specifically
            # and counts as its follow-up. Without that gesture it is not
            # known which receipt the words were meant for, and nothing is
            # counted against one.
            hinted = heard.hinted
            filed = targeted is not None and hinted is not None and hinted.key == targeted.key
            if hinted is not None and not filed and stored_verdict(hinted) is not None:
                note = reading.brief.note if reading.read_by is ReadBy.MODEL else ""
                said = note or what_went_wrong(parse_reply(message.body))
                return await self._follow_up(
                    message, hinted, said, usage=reading.charged, restate=True
                )
            return await self._not_understood(message, reading)

        verdict = stored_verdict(asked)
        receipt = message_from(asked)
        correcting = targeted is not None and asked.key == targeted.key
        parts = reading.brief.parts
        payer, unpaid = await self._payer_named(reading.brief, verdict, intent, asked)
        if unpaid:
            said = f"{unpaid}, so I have not settled them with it."
            if correcting:
                await self._say_once(message, said)
                return await self._remember(message, Action.IGNORED, said, usage=reading.charged)
            return await self._follow_up(message, asked, said, usage=reading.charged, restate=True)
        if payer is None and intent is Intent.AGREES and not correcting:
            elsewhere = self._names_another_expense(reading.brief, asked)
            if elsewhere:
                return await self._follow_up(
                    message, asked, elsewhere, usage=reading.charged, restate=True
                )
        if payer is None and verdict is not None and verdict.expense is not None:
            if intent is Intent.SPLITS_THE_EXPENSE and await self._lists_the_open_bills(
                receipt, verdict, parts
            ):
                # "260k Restoware, 99k Toko 39, ..." names bills already in the
                # books. That is "this pays these", not a division, and dividing it
                # demands the parts equal the receipt to the rupiah, which bills
                # rounded up to the thousand never do.
                intent = Intent.AGREES
            question = self._question_on(asked)
            wrong = misfit(
                question,
                verdict,
                intent,
                amount,
                figures=reading.brief.figures,
                parts=parts,
                needs_reading=parse_reply(message.body).needs_reading,
            )
            trace.note(
                "slot",
                "not filled" if wrong else "filled",
                slot=question.slot.value,
                plan=question.plan_id,
                attempt=question.attempt,
                why=wrong or None,
            )
            if wrong and correcting:
                # A receipt already in the books is not asked about: its row
                # stands until a correction that can be used arrives.
                await self._say_in_group(message, wrong)
                return await self._remember(
                    message,
                    Action.IGNORED,
                    f"a correction to message {asked.message_id} that cannot be used: {wrong}",
                    usage=reading.charged,
                )
            if wrong:
                return await self._follow_up(message, asked, wrong, usage=reading.charged)

        # Logged before anything is filed, so there is a record of what was
        # said and a redelivered message cannot apply the same answer twice.
        # The reading is charged to this record, where the cost of answering
        # belongs: the expense itself was already paid for when it was read.
        # The question's own id goes on the record, not just into the wording,
        # so which answer settled which receipt can be read back rather than
        # parsed out of a sentence.
        await self._remember(
            message,
            Action.ANSWERED,
            f"answers the question about message {asked.message_id}",
            question_message_id=asked.question_message_id,
            usage=reading.charged,
        )

        if verdict is None or verdict.expense is None:
            await self._say_in_group(
                message, "I no longer have what I read off that photo, so please send it again."
            )
            return await self._remember(
                message, Action.IGNORED, "the question has no reading left to correct"
            )

        if intent is Intent.NOT_AN_EXPENSE:
            await self._say_in_group(message, "Right, leaving it out of the books.")
            await self._tell_owner(answer_notice(message, asked, "not an expense"))
            return await self._remember(
                message, Action.IGNORED, f"{message.sender_label} says this is not an expense"
            )

        # The latest word stands, and what it replaced is kept beside it on the
        # row: what an earlier answer said, or what the row said before this
        # correction withdrew it.
        earlier = list(self._question_on(asked).answers)
        if correcting:
            assert targeted is not None
            if intent is Intent.AGREES and payer is None:
                await self._say_in_group(
                    message, f"That one is already filed as {targeted.detail}. Nothing changed."
                )
                return await self._remember(
                    message, Action.IGNORED, "agreement with a receipt that is already filed"
                )
            trace.note("withdraw", "row withdrawn for a correction", receipt=targeted.message_id)
            earlier += await self._withdraw(targeted)

        # On the row itself, so that a corrected figure is obvious to anyone
        # reading the spreadsheet rather than only to anyone reading the log.
        comment = f"{message.sender_label}: {message.body}"
        if earlier:
            comment += f" (earlier: {'; '.join(earlier)})"

        if payer is not None:
            outcome = await self._file_as_paid_by(receipt, verdict, asked, payer, comment)
            return await self._report_answer(message, asked, receipt, outcome)

        if intent is Intent.SPLITS_THE_EXPENSE:
            return await self._split(message, asked, verdict, parts)

        corrected = None
        if intent is Intent.CORRECTS_THE_READING and parse_reply(message.body).needs_reading:
            # Only here does the photo go back to the model: when the answer
            # says more than a figure, so there is something in it a parser
            # cannot take. An answer about which rows belong together is not
            # something re-reading a photograph can settle, and trying cost a
            # question asked twice. A bare "260k" needs no reading either.
            corrected = await self._read_again(asked, message.body)
            if corrected is not None and corrected.classification.expense is None:
                return await self._ask_again(message, asked, corrected)
        if corrected is None and verdict.more_expenses and amount is not None:
            # One figure cannot say which of several bills it corrects, and
            # guessing would rewrite a different bill's total.
            await self._say_in_group(
                message,
                f"That photo holds {len(verdict.expenses)} bills, so I cannot tell "
                "which one that total is for. Say which bill and its total, for example "
                "'the Rosce one is 109k', or 'ok' to file them as read.",
            )
            return await self._remember(
                message, Action.IGNORED, "a single total cannot correct a photo of several bills"
            )
        if corrected is None:
            corrected = ClassificationResult(
                _with_amount(verdict, amount, message.body),
                Usage(self._model_name(), 0, 0, 0, 0),
            )

        resumed = None
        if intent is Intent.AGREES:
            resumed = await self._resume(receipt, corrected, asked, comment)
        if intent is Intent.ITS_OWN_EXPENSE:
            # Said of a transfer the bot suspected was reimbursing a bill: it is
            # its own expense, so it must not merge into anything.
            outcome = await self._create_regardless(
                receipt, corrected, asked.photo_path, comment=comment
            )
        elif resumed is not None:
            outcome = resumed
        else:
            # Agreeing to a question whose plan no longer stands, or one asked
            # before plans were kept, runs matching again with the doubt taken
            # as settled. A correction goes through matching afresh.
            plan = stored_plan(asked)
            outcome = await self._file_expense(
                receipt,
                corrected,
                asked.photo_path,
                comment=comment,
                confirmed=intent is Intent.AGREES,
                answered=True,
                asked_why=asked.detail,
                stated=tuple(plan.stated) if plan is not None else (),
            )
        return await self._report_answer(message, asked, receipt, outcome)

    async def _report_answer(
        self, message: Message, asked: MessageRecord, receipt: Message, outcome: Outcome
    ) -> Outcome:
        """Close what else the answer settled, and say what was done."""
        settled = await self._reconsider_open_questions(receipt)
        if outcome.action not in (Action.ASKED_HUMAN, Action.PARKED):
            # A new question or a parking notice was already said in the group,
            # and following it with "Done" would say the opposite.
            await self._say_in_group(message, _confirmation(outcome, settled))
        await self._tell_owner(answer_notice(message, asked, outcome.detail))
        return outcome

    async def _payer_named(
        self,
        brief: Brief,
        verdict: Classification | None,
        intent: Intent | None,
        asked: MessageRecord,
    ) -> tuple[ExpenseRecord | None, str]:
        """A transfer on file the answer names as what paid the bills it is about.

        "The transfer receipt (exp_20261216_429c08) was a bulk reimbursement for
        all these" was read as a yes to the question, which proposed merging
        one of the nine bills into a different transfer, and that merge was
        carried out: the opposite of what was said. An expense id written in
        the answer is the plainest thing in it, so a transfer-only row it names
        decides what paid these bills, whatever the intent was read as.

        Returns the row, or the row and why the bills cannot be what it paid.
        None when nothing such is named, when it is the very row the question
        proposed, or when the answer says the receipt is no expense or its own.
        """
        named = brief.refers_to.expense_id
        if (
            named is None
            or self._expenses is None
            or verdict is None
            or verdict.expense is None
            or verdict.document_type is not DocumentType.BILL
            or intent in (Intent.NOT_AN_EXPENSE, Intent.ITS_OWN_EXPENSE)
        ):
            return None, ""
        rows = await self._expenses.load_expenses()
        row = next((row for row in rows if row.expense_id.lower() == named.lower()), None)
        if row is None or not row.has_transfer or row.has_bill:
            return None, ""
        plan = stored_plan(asked)
        proposed = plan is not None and any(
            step.kind is StepKind.MERGE and step.expense_id == row.expense_id for step in plan.steps
        )
        if proposed and not verdict.more_expenses:
            return None, ""
        amounts = [round_up_to_k_idr(document.amount_idr or 0) for document in verdict.expenses]
        return row, paid_by_named_transfer(amounts, row)

    @staticmethod
    def _names_another_expense(brief: Brief, asked: MessageRecord) -> str:
        """What to say when a yes names an expense the question did not propose.

        Carrying out the proposal then would do one thing while the person
        meant another, so the question is put again, saying so.
        """
        named = brief.refers_to.expense_id
        plan = stored_plan(asked)
        if named is None or plan is None:
            return ""
        involved = {plan.expense_id, *plan.candidates}
        for step in plan.steps:
            involved |= {step.expense_id, *step.rows}
        if named.lower() in {expense_id.lower() for expense_id in involved if expense_id}:
            return ""
        return (
            f"You mentioned {named}, but that is not what I proposed, so I have not done "
            f"anything yet. What I asked: {asked.detail}."
        )

    async def _file_as_paid_by(
        self,
        receipt: Message,
        verdict: Classification,
        asked: MessageRecord,
        payer: ExpenseRecord,
        comment: str,
    ) -> Outcome:
        """File the bills as paid by the transfer a person named, taking its row over."""
        existing = await self._expenses.load_expenses()
        transfer = next((row for row in existing if row.expense_id == payer.expense_id), None)
        if transfer is None or transfer.has_bill:
            # Withdrawing a correction's rows may have taken it too.
            return await self._file_expense(
                receipt,
                ClassificationResult(verdict, Usage(self._model_name(), 0, 0, 0, 0)),
                asked.photo_path,
                comment=comment,
                answered=True,
                asked_why=asked.detail,
            )
        stated_on = find_date(receipt.body, receipt.received_on)
        plan, why_not = plan_paid_by(
            verdict,
            transfer,
            Situation(
                existing=existing,
                recipients=self._recipients,
                message_id=receipt.message_id,
                url=telegram_message_url(receipt.chat.id, receipt.message_id),
                received_on=receipt.received_on,
                stated_on=stated_on,
                caption=receipt.body,
                comment=comment,
                answered=True,
            ),
        )
        assert plan is not None, why_not  # checked by `_payer_named` against the same amounts
        trace.note("paid_by", "a person named the transfer", transfer=transfer.expense_id)
        return await self._carry_out(
            receipt,
            ClassificationResult(verdict, Usage(self._model_name(), 0, 0, 0, 0)),
            asked.photo_path,
            plan,
            comment=comment,
            stated_on=stated_on,
        )

    async def _say_once(self, message: Message, text: str) -> None:
        """Say this in the group, unless the bot said it lately already.

        A reply that did not help the first time does not help the second. The
        person rephrases, the bot answers in the same words, and the group sees
        a loop: three corrections in a row were each told no question was open.
        So the second time the owner is told instead, and after that nothing is
        said at all.
        """
        try:
            history = await self._log.recent(message.chat.id, RECENT_MESSAGES)
        except Exception:
            log.exception("could not read back what the bot said lately")
            history = []
        said = {record.body for record in history if record.action is Action.BOT_SAID}
        if text not in said:
            await self._say_in_group(message, text)
            return
        trace.note("loop_guard", "not said again")
        if PASSED_ON in said:
            return
        await self._say_in_group(message, PASSED_ON)
        await self._tell_owner(
            f"{message.sender_label or 'Someone'} keeps writing something I cannot act on, "
            f"and my answer did not help:\n\n{message.body}\n\nPlease have a look."
        )

    async def _photos_of(self, expense_id: str | None) -> list[str]:
        """The links to the photos behind an expense, to reply to when correcting it."""
        if expense_id is None or self._expenses is None:
            return []
        rows = await self._expenses.load_expenses()
        row = next((row for row in rows if row.expense_id.lower() == expense_id.lower()), None)
        if row is None:
            return []
        return [url for url in (row.bill_photo_url, row.transfer_photo_url) if url]

    async def _resume(
        self, receipt: Message, result: ClassificationResult, asked: MessageRecord, comment: str
    ) -> Outcome | None:
        """Carry out what the question proposed, now that a person has agreed to it.

        The plan was stored when the question was asked, so a yes does exactly
        what it was a yes to, rather than running every check again against
        books that may have moved and finding something else to ask. An answer
        naming one of several candidate rows chooses that one. None when there
        is no plan, or the rows it names have changed since: then the receipt
        is matched again with the doubt taken as settled.
        """
        plan = stored_plan(asked)
        incoming = result.classification.expense
        if plan is None or plan.status is not Status.ASK or incoming is None:
            return None
        existing = await self._expenses.load_expenses()
        plan = plan.naming(comment, existing, self._recipients, incoming.recipient)
        stale = plan.stale_in(existing)
        trace.note(
            "resume",
            "planned again" if stale else "carried out what the question proposed",
            plan=plan.id,
            why=stale or None,
        )
        if stale:
            return None
        return await self._carry_out(
            receipt,
            result,
            asked.photo_path,
            plan.ready(),
            comment=comment,
            stated_on=find_date(receipt.body, receipt.received_on),
        )

    async def _lists_the_open_bills(
        self, receipt: Message, verdict: Classification, parts: list[Part]
    ) -> bool:
        """Whether the shares someone listed are the unpaid bills this transfer settles.

        Judged by what is in the books and not by how the answer was worded:
        matching must settle exactly these rows, and every listed figure must
        be one of their amounts. A genuine division of a payment that happens
        to settle nothing is left to be divided.
        """
        incoming = verdict.expense
        if self._expenses is None or incoming is None or len(parts) < 2:
            return False
        if any(part.amount_idr is None for part in parts):
            return False
        match = find_match(
            incoming,
            verdict.document_type,
            await self._expenses.load_expenses(),
            self._recipients,
            receipt.received_on,
            find_date(receipt.body, receipt.received_on),
            caption=receipt.body,
            message_number=receipt.message_id,
        )
        if match.kind is not MatchKind.SETTLE_MANY and not (
            match.kind is MatchKind.ASK and match.settles_together
        ):
            return False
        listed = sorted(round_up_to_k_idr(part.amount_idr or 0) for part in parts)
        return listed == sorted(row.amount_k_idr for row in match.candidates)

    async def _filed_receipt_replied_to(
        self, message: Message, questions: list[MessageRecord]
    ) -> MessageRecord | None:
        """A receipt already in the books that this message replies to, directly or not.

        This is how a mistake is fixed after the question is long gone: reply to
        the original photo, to the bot's question about it, or to what the bot
        said when it filed it, and say what is wrong. Only the photo used to
        count, and three corrections typed under the settled question and under
        the bot's "Done" were each told nothing was waiting. None when the reply
        leads to a receipt still being asked about, or to anything not filed.
        """
        replied_to = message.reply_to_message
        if replied_to is None or self._expenses is None:
            return None
        try:
            record = await self._receipt_behind(message.chat.id, replied_to.message_id)
        except Exception:
            log.exception("could not look up the receipt %s replied to", replied_to.message_id)
            return None
        if record is None or any(question.key == record.key for question in questions):
            return None
        filed = (
            Action.CREATED_EXPENSE,
            Action.ENRICHED_EXPENSE,
            Action.SETTLED_MANY,
            Action.DUPLICATE_EXPENSE,
        )
        if record.action not in filed or stored_verdict(record) is None:
            return None
        return record

    async def _receipt_behind(self, chat_id: int, message_id: int) -> MessageRecord | None:
        """The newest word on the receipt a message stands for.

        The message itself, unless the bot sent it: everything the bot says is
        logged as a reply to a message (see `_record_bot_said`), a question to
        its receipt and a confirmation to the answer it acted on, and an answer
        names the question it was given to. So at most two steps lead from
        anything the bot said back to the photo it was about.
        """
        record = await self._log.latest_for(chat_id, message_id)
        if record is not None and record.action is Action.BOT_SAID:
            about = replied_to_id(record)
            record = await self._log.latest_for(chat_id, about) if about is not None else None
        if (
            record is not None
            and record.action in (Action.ANSWERED, Action.IGNORED)
            and record.question_message_id is not None
        ):
            asked = await self._log.question_asked_as(chat_id, record.question_message_id)
            record = await self._log.latest_for(*asked.key) if asked is not None else None
        return record

    async def _parked_replied_to(
        self, message: Message, asked_as: MessageRecord | None
    ) -> MessageRecord | None:
        """A parked receipt this message replies to, directly or by way of its question.

        Parking stops the bot asking, not people answering: an answer that
        comes after the owner was told is still the answer, and the receipt is
        taken up again as if its question were open. The parked record kept the
        reading, the plan and the question, so nothing has to be read again.
        """
        replied_to = message.reply_to_message
        if replied_to is None:
            return None
        key = asked_as.key if asked_as is not None else (message.chat.id, replied_to.message_id)
        try:
            record = await self._log.latest_for(*key)
        except Exception:
            log.exception("could not look up message %s", key[1])
            return None
        if record is None or record.action is not Action.PARKED:
            return None
        trace.note("reopen", "a parked receipt is answered", receipt=record.message_id)
        return record

    async def _withdraw(self, record: MessageRecord) -> list[str]:
        """Take one receipt's evidence back out of the books, returning what its rows said.

        A row may hold this receipt next to another one, and the fields they
        gave it are mixed together, so the row cannot be unpicked. It is deleted
        and the other receipts that backed it are filed again from their stored
        readings, which costs nothing and leaves each one alone in the books
        until the corrected receipt is filed and matched afresh. What each
        deleted row held is returned, for the corrected row's comment.
        """
        assert self._expenses is not None
        url = telegram_message_url(record.chat_id, record.message_id)
        rows = [
            row
            for row in await self._expenses.load_expenses()
            if url in (row.bill_photo_url, row.transfer_photo_url)
        ]
        others: list[MessageRecord] = []
        was = [f"{row.amount_k_idr}k{f', {row.comment}' if row.comment else ''}" for row in rows]
        # Bottom first: deleting a sheet row moves the ones beneath it up.
        rows.sort(key=lambda row: row.row_number or 0, reverse=True)
        for row in rows:
            await self._expenses.delete_expense(row)
            for other_url in (row.bill_photo_url, row.transfer_photo_url):
                other = await self._record_at(other_url, record.chat_id)
                if other is not None and other.key != record.key:
                    others.append(other)
        refiled: set[tuple[int, int]] = set()
        for other in others:
            verdict = stored_verdict(other)
            if other.key in refiled or verdict is None or verdict.expense is None:
                continue
            refiled.add(other.key)
            await self._file_expense(
                message_from(other),
                ClassificationResult(verdict, Usage(self._model_name(), 0, 0, 0, 0)),
                other.photo_path,
                confirmed=True,
            )
        return was

    async def _record_at(self, url: str | None, chat_id: int) -> MessageRecord | None:
        """The log record for a message link, if it is in this chat."""
        if not url:
            return None
        tail = url.rstrip("/").rsplit("/", 1)[-1]
        if not tail.isdigit() or f"/{str(chat_id).removeprefix('-100')}/" not in url:
            return None
        return await self._log.latest_for(chat_id, int(tail))

    def _understand(
        self, message: Message, heard: Heard
    ) -> tuple[MessageRecord | None, Intent | None, int | None]:
        """Which question a message answers, what it means, and any total.

        A question and an intent of None together mean this was not an answer
        at all, so ordinary conversation falls through untouched. An intent
        without a question means it was meant as one and could not be used.

        The plain cases were settled by the parser for nothing when the message
        was heard: one question waiting and a reply of "ok" or "260k" needs no
        help. Everything else was read by the model, because three times a
        keyword list has thrown away an answer that any person would have
        understood.
        """
        questions, hinted, reading = heard.questions, heard.hinted, heard.reading
        brief = reading.brief

        if reading.read_by is ReadBy.PARSER:
            routed = next(
                (q for q in questions if q.message_id == brief.refers_to.message_id), None
            )
            return routed, brief.intent, brief.total_idr

        if reading.read_by is ReadBy.FALLBACK:
            # No model to ask, so the parser's verdict stands or nothing does.
            reply = parse_reply(message.body)
            settled = plainly(reply)
            if settled is not None and hinted is not None:
                return hinted, settled, reply.amount_idr
            # A reply to the question was meant as an answer even when it
            # cannot be used, so it is queried rather than passed over.
            return (None, Intent.UNCLEAR, None) if hinted is not None else (None, None, None)

        if brief.intent is Intent.SPLITS_THE_EXPENSE and not brief.splits_cleanly:
            # Shares that cannot even be laid out are a misreading rather than
            # a division, and asking costs less than filing part of a payment.
            return None, Intent.UNCLEAR, None
        if not brief.is_sure or not brief.is_an_answer:
            # Asked again when it was plainly meant for the bot, because the
            # person can then say more. Left alone when it was not: the group
            # is a working chat and most of what goes through it is people
            # talking to each other. A reply to the question that reads as
            # something else, a description of a document, is asked about too,
            # because it carries nothing to act on.
            if hinted is not None or brief.is_an_answer:
                return None, Intent.UNCLEAR, None
            return None, None, None

        answered = next(
            (q for q in questions if q.message_id == brief.refers_to.message_id), hinted
        )
        amount = brief.total_idr
        if amount is not None:
            # By the same rule the parser follows: a figure describes a bill,
            # never the bank screenshot that reimbursed it.
            answered = the_bill_among(answered, questions) or answered
        if answered is None:
            return None, Intent.UNCLEAR, None
        return answered, brief.intent, amount

    async def _asked_as(self, message: Message) -> MessageRecord | None:
        """The receipt a reply gesture points at, found by the question's id.

        Looked up against every question ever asked rather than against the
        ones still open, because the same receipt is asked about more than
        once. An unusable answer gets the question put again, which supersedes
        the bubble the person is still looking at, and the log keeps only the
        newest word on each receipt. Matching on what is open would lose the
        one thing we know for certain about where an answer belongs.
        """
        replied_to = message.reply_to_message
        if replied_to is None:
            return None
        try:
            return await self._log.question_asked_as(message.chat.id, replied_to.message_id)
        except Exception:
            log.exception("could not look up the question asked as %s", replied_to.message_id)
            return None

    async def _question_replied_to(
        self, message: Message, questions: list[MessageRecord], asked: MessageRecord | None
    ) -> MessageRecord | None:
        """The open question a reply points at, by way of the receipt it named.

        `asked` is what `_asked_as` found for the bubble replied to, if any.
        """
        if asked is None:
            # Replying to the receipt itself rather than to the bubble the bot
            # put under it is just as clear about which one is meant.
            replied_to = message.reply_to_message
            if replied_to is None:
                return None
            key = (message.chat.id, replied_to.message_id)
            return next((question for question in questions if question.key == key), None)
        return next((question for question in questions if question.key == asked.key), None)

    async def _already_settled(
        self, message: Message, questions: list[MessageRecord], asked: MessageRecord | None
    ) -> Outcome | None:
        """An answer to a question that has since been answered by someone else.

        Two people reach for the same question, or one answer closes a whole
        batch while another is still being typed. Saying what became of it is
        the only way to tell that apart from an answer that went nowhere.
        """
        if asked is None or any(question.key == asked.key for question in questions):
            return None
        # A receipt that was filed is among `questions` by now, reopened for
        # correction, so what is left here never reached the books. Only what
        # can actually be done next is offered.
        latest = await self._log.latest_for(*asked.key)
        became = f" ({latest.detail})" if latest is not None and latest.detail else ""
        await self._say_once(
            message,
            f"That question has already been settled{became}, so I have left things as "
            "they are. If that was wrong, send the photo again with a caption saying what "
            "it is.",
        )
        return await self._remember(
            message,
            Action.IGNORED,
            f"the question about message {asked.message_id} was settled before this answer",
            question_message_id=asked.question_message_id,
        )

    async def _nothing_waiting(
        self, message: Message, reading: Reading, set_aside: tuple[MessageRecord, ...] = ()
    ) -> Outcome | None:
        """Someone answering when there is nothing left to answer.

        Staying silent here reads as agreement: the answer looks sent, and
        nothing says it was never used. It happens when a question has already
        been settled, when the bot was restarted, or when the photo it was
        about never reached the books at all. Only the model's word that the
        bot was being spoken to is taken for it, because most of what goes
        through a working group chat is not for the bot and replying to all of
        it would be worse than silence.

        `set_aside` are questions still open but asked too far back for text
        that replies to nothing, which is then asked to reply to the one meant.
        """
        if reading.read_by is not ReadBy.MODEL or not reading.brief.is_an_answer:
            return None
        named = reading.brief.refers_to.expense_id
        photos = await self._photos_of(named)
        if set_aside:
            about = ", ".join(str(question.message_id) for question in set_aside)
            await self._say_once(
                message,
                "I did not use that, because it is not a reply to anything and the "
                f"questions I still have open were asked a while ago (about message {about}). "
                "Reply directly to the question you mean (long-press it, then Reply).",
            )
            detail = f"not a reply, and the open questions ({about}) were out of view"
        elif photos:
            # Sending the photo again, the advice below, would only find it
            # filed already. A correction goes under the photo that was filed.
            await self._say_once(
                message,
                f"I could not tell which photo that is about. To change {named}, reply to "
                f"its photo ({' or '.join(photos)}) and say what it should be.",
            )
            detail = f"a correction to {named} that replies to none of its photos"
        else:
            await self._say_once(
                message,
                "I have no question open, so I could not use that. To correct an expense "
                "already filed, reply to its photo and say what it should be; otherwise send "
                "the photo again and I will ask about it.",
            )
            detail = f"nothing was waiting to answer {message.body!r}"
        return await self._remember(message, Action.IGNORED, detail, usage=reading.charged)

    async def _not_understood(self, message: Message, reading: Reading) -> Outcome:
        """Say what is still missing, so the next answer can settle it."""
        note = reading.brief.note if reading.read_by is ReadBy.MODEL else ""
        await self._say_once(message, note or what_went_wrong(parse_reply(message.body)))
        return await self._remember(
            message,
            Action.IGNORED,
            f"could not use the answer {message.body!r}: {note}",
            usage=reading.charged,
        )

    async def _read_again(self, asked: MessageRecord, said: str) -> ClassificationResult | None:
        """Read the photo again, with what the person said beside it.

        A sentence corrects more than the total. "The Restoware bill is 260k
        for a kitchen knife" also names the shop and what was bought, and the
        reading that prompted the question is usually wrong about both, so
        patching in a parsed figure would leave the row saying Unknown. Giving
        the photo back to the model with the answer gets all of it at once,
        keeps the date and the payment reference nobody would type out, and
        lets it object when the figure does not fit what it can see.

        None when it cannot be done, which leaves the parsed figure to be
        applied on its own rather than losing the answer.
        """
        if self._classify is None:
            return None
        image = await self._photo_again(asked)
        if image is None:
            log.warning(
                "cannot get the photo for %s back, so applying the answer as typed",
                asked.message_id,
            )
            return None

        caption = correction_caption(said=said, asked=asked.summary, caption=asked.body)
        try:
            result = await self._classify(image, caption)
        except Exception:
            log.exception("re-reading the photo failed, so applying the answer as typed")
            return None

        verdict = result.classification
        log.info(
            "re-read with the answer: %s (%.2f), %s",
            verdict.kind.value,
            verdict.confidence,
            result.usage.summary(),
        )
        return ClassificationResult(
            verdict.model_copy(update={"note": f"{verdict.note} Said in the group: {said}"}),
            result.usage,
        )

    async def _ask_again(
        self, message: Message, asked: MessageRecord, result: ClassificationResult
    ) -> Outcome:
        """Put the photo back in front of the group, saying what is missing.

        The reading kept on the record is the one the question was first raised
        on, not the re-reading that rejected the answer. A re-reading that
        objects has no expense in it, and storing that would leave the receipt
        with nothing left to correct: the next answer, however good, would be
        told to send the photo again. Only the objection's wording and what it
        cost come from the re-reading.
        """
        objection = result.classification.note
        return await self._follow_up(
            message,
            asked,
            f"That still does not settle it: {objection} "
            "Reply with the total in IDR, or 'no' if it is not an expense.",
            usage=result.usage,
            why=objection,
            answer_logged=True,
        )

    async def _follow_up(
        self,
        message: Message,
        asked: MessageRecord,
        said: str,
        usage: Usage | None = None,
        why: str = "",
        answer_logged: bool = False,
        restate: bool = False,
    ) -> Outcome:
        """An answer that does not fill its question: ask once more, naming why, or park.

        `restate` repeats what the question asked for after `said`, for when
        `said` only says what was missing and not how to answer.

        The follow-up is the receipt's next attempt, recorded as a question
        like the first, with the same slot, the same plan, so the next "ok"
        can still carry it out, and the answer that did not fit kept beside
        them. A receipt asked about `MAX_QUESTIONS` times is parked instead.

        The answer gets its own record unless it already has one, so that a
        redelivered message is not taken for a second answer.
        """
        if not answer_logged:
            await self._remember(
                message,
                Action.IGNORED,
                f"did not fill the question about message {asked.message_id}: {said}",
                question_message_id=asked.question_message_id,
                usage=usage,
            )
        receipt = message_from(asked)
        kept = stored_verdict(asked)
        result = (
            ClassificationResult(kept, Usage(self._model_name(), 0, 0, 0, 0))
            if kept is not None
            else None
        )
        question = self._question_on(asked)
        plan = stored_plan(asked)
        times = await self._log.times_asked(asked.chat_id, asked.message_id)
        if times >= MAX_QUESTIONS and result is not None:
            return await self._park(
                receipt,
                result,
                asked.photo_path,
                why or said,
                asked.message_url,
                plan=plan,
                question=question,
            )
        trace.note("follow_up", "asked once more", receipt=asked.message_id, attempt=times + 1)
        text = f"{said}\n\n{question.expects}" if restate and question.expects else said
        bubble = await self._say_in_group(message, text)
        return await self._remember(
            receipt,
            Action.ASKED_HUMAN,
            why or said,
            asked.photo_path,
            result=result,
            message_url=asked.message_url,
            question_message_id=bubble,
            plan=plan,
            question=question.follow_up(
                self._now(), f"{message.sender_label}: {message.body}", times + 1
            ),
        )

    async def _create_regardless(
        self,
        receipt: Message,
        result: ClassificationResult,
        photo_path: str | None,
        comment: str = "",
    ) -> Outcome:
        """File a row without asking matching again, because a person said so."""
        incoming = result.classification.expense
        assert incoming is not None
        url = telegram_message_url(receipt.chat.id, receipt.message_id)
        created = build_expense(
            incoming,
            result.classification.document_type,
            self._recipients,
            message_url=url,
            received_on=receipt.received_on,
            comment=comment,
            stated_on=find_date(receipt.body, receipt.received_on),
        )
        await self._expenses.append_expense(created)
        return await self._remember(
            receipt,
            Action.CREATED_EXPENSE,
            f"filed as {created.expense_id} on a person's say-so",
            photo_path,
            result=result,
            expense_id=created.expense_id,
            message_url=url,
        )

    async def _reconsider_open_questions(self, answered: Message) -> list[str]:
        """Run the other open questions again, now that a row has changed.

        This is what closes a batch. The transfer was asked about because its
        bills did not add up; once the missing bill has a total, the same
        stored reading settles the whole batch, and replaying it costs nothing
        because the reading was logged rather than re-read.
        """
        if self._expenses is None:
            return []
        pending = await self._open_questions()

        settled: list[str] = []
        for record in pending:
            if record.message_id == answered.message_id:
                continue
            outcome = await self._replay(record)
            trace.note("replay", outcome.action.value, receipt=record.message_id)
            if outcome.action in (Action.SETTLED_MANY, Action.ENRICHED_EXPENSE):
                settled.append(outcome.detail)
        return settled

    async def _open_questions(self) -> list[MessageRecord]:
        """Photos handed to a person and not resolved since, however long ago.

        A question is never let go by the clock alone: it is reminded and then
        parked (see `chasing.py`), so whatever is still open here is still
        being waited for.
        """
        try:
            return await self._log.open_questions()
        except Exception:
            log.exception("could not read back the open questions")
            return []

    async def _recent_questions(self, message: Message) -> list[MessageRecord]:
        """Photos given up on lately, which a later question can refer back to.

        A batch arrives over a minute or two, so the bill nobody could read is
        already in the log by the time its transfer turns up. Mentioning it is
        what makes the question answerable: the shortfall on the transfer and
        the unreadable bill are almost always the same missing number.
        """
        since = self._now() - QUESTION_MEMORY
        return [
            record
            for record in await self._open_questions()
            if record.key != (message.chat.id, message.message_id) and asked_at(record) >= since
        ]
