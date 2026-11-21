"""Reading a typed answer to an open question and acting on it."""

import logging
from datetime import UTC, datetime, timedelta

from . import trace
from .classifier import ClassificationResult
from .expenses import (
    build_expense,
)
from .interpret import (
    Intent,
    OpenQuestion,
    Understanding,
)
from .matching import MatchKind, find_match
from .outcome import Outcome, message_from, stored_verdict
from .pricing import Usage
from .prompt import correction_caption
from .replies import Answer, Reply, find_date, parse_reply, what_went_wrong
from .reporting import MAX_QUESTIONS
from .schema import (
    Action,
    Classification,
    Currency,
    MessageKind,
    round_up_to_k_idr,
)
from .sheets import telegram_message_url
from .store import MessageRecord
from .telegram import Message

log = logging.getLogger(__name__)


# How far back a question looks for other photos recently given up on. Long
# enough to cover a batch being photographed one receipt at a time, short enough
# that an unrelated question from the morning is not offered as the explanation.
QUESTION_MEMORY = timedelta(minutes=30)


def _plainly(reply: Reply) -> Intent | None:
    """What the parser can tell on its own, free and instantly.

    Only the unmistakable short answers. Anything that reads as prose is left
    to the model, which is the whole reason this is not a keyword list.
    """
    if reply.answer is Answer.CONFIRM:
        return Intent.AGREES
    if reply.answer is Answer.ALONE:
        return Intent.ITS_OWN_EXPENSE
    if reply.answer is Answer.REJECT:
        return Intent.NOT_AN_EXPENSE
    if reply.answer is Answer.AMOUNT:
        return Intent.CORRECTS_THE_READING
    return None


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
            "expense": expense,
            "kind": MessageKind.EXPENSE,
            "confidence": 1.0,
            "note": f"{verdict.note} Corrected in the group: {said}.",
        }
    )


def _question_answered(
    reply: Reply, hinted: MessageRecord | None, questions: list[MessageRecord]
) -> MessageRecord | None:
    """Which open question an answer is about, or None when it is unclear.

    An amount always describes a bill. A transfer's total is machine-printed on
    a bank screenshot and is never the thing in doubt, and the question raised
    about a transfer asks for the total of the bill that is missing from its
    batch. So a figure is taken to that bill even when it was typed under the
    transfer, which is what previously turned a 980 k transfer into a 260 k one.
    """
    if reply.amount_idr is not None or reply.candidates:
        bill = _the_bill_among(hinted, questions)
        if bill is not None:
            return bill
        if hinted is not None and not any(q.is_about_a_bill for q in questions):
            # Nothing but transfers are open, so the figure is this one's own.
            return hinted
        return None

    if hinted is not None:
        return hinted
    return questions[0] if len(questions) == 1 else None


def _describe(question: MessageRecord) -> OpenQuestion:
    """One waiting question, as it was put to the group.

    Nothing is worked out again here. The reason a question was asked already
    names everything an answer could be about, including the row a merge was
    proposed with and both of its dates, so re-deriving that would only risk
    saying something different from what the group was actually asked.
    """
    verdict = stored_verdict(question)
    expense = verdict.expense if verdict is not None else None
    return OpenQuestion(
        message_id=question.message_id,
        about=question.summary,
        asked=question.detail,
        amount_k_idr=int(expense.amount / 1000) if expense and expense.amount else None,
    )


def _the_bill_among(
    preferred: MessageRecord | None, questions: list[MessageRecord]
) -> MessageRecord | None:
    """The bill question a figure belongs to, if there is no doubt which.

    A transfer's total is machine-printed on a bank screenshot and is never the
    thing in doubt, and the question raised about one asks for the total of the
    bill missing from its batch. So a figure goes to the bill even when it was
    typed under the transfer, which is what turned a 980 k transfer into a
    260 k one.
    """
    if preferred is not None and preferred.is_about_a_bill:
        return preferred
    bills = [question for question in questions if question.is_about_a_bill]
    return bills[0] if len(bills) == 1 else None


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

    async def _act_on_answer(self, message: Message) -> Outcome | None:
        """Read a message as an answer to a question, if that is what it is.

        None when it is not an answer at all, so ordinary conversation falls
        through to the usual handling. Anyone in the group may answer, because
        whoever bought the thing knows what it cost, and waiting for the owner
        is what leaves a batch open; the owner is told afterwards instead.
        """
        if not message.body:
            return None
        questions = await self._open_questions()
        targeted = await self._filed_receipt_replied_to(message, questions)
        if targeted is not None:
            # Replying to a receipt that is already in the books reopens it: it
            # is listed with the waiting questions so the answer is read against
            # it, and its row is withdrawn only once the answer is understood.
            questions = [targeted, *questions]
        stale = await self._already_settled(message, questions)
        if stale is not None:
            trace.note("already_settled", "told it was settled")
            return stale
        if not questions:
            return await self._loose_follow_up(message) or await self._nothing_waiting(message)

        asked, intent, amount = await self._understand(message, questions)
        trace.note(
            "understand_answer",
            intent.value if intent else "not an answer",
            answers=asked.message_id if asked else None,
            amount_idr=amount,
            open_questions=[question.message_id for question in questions],
            read_by="model" if self._last_interpretation else "parser",
        )
        if asked is None:
            return None if intent is None else await self._not_understood(message, intent)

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
            usage=self._last_interpretation.usage if self._last_interpretation else None,
        )

        verdict = stored_verdict(asked)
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

        if targeted is not None and asked.key == targeted.key:
            if intent is Intent.AGREES:
                await self._say_in_group(
                    message, f"That one is already filed as {targeted.detail}. Nothing changed."
                )
                return await self._remember(
                    message, Action.IGNORED, "agreement with a receipt that is already filed"
                )
            trace.note("withdraw", "row withdrawn for a correction", receipt=targeted.message_id)
            await self._withdraw(targeted)

        receipt = message_from(asked)

        if intent is Intent.SPLITS_THE_EXPENSE and await self._lists_the_open_bills(
            receipt, verdict
        ):
            # "260k Restoware, 99k Toko 39, ..." names bills already in the
            # books. That is "this pays these", not a division, and dividing it
            # demands the parts equal the receipt to the rupiah, which bills
            # rounded up to the thousand never do.
            intent = Intent.AGREES

        if intent is Intent.SPLITS_THE_EXPENSE:
            return await self._split(message, asked, verdict)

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

        # On the row itself, so that a corrected figure is obvious to anyone
        # reading the spreadsheet rather than only to anyone reading the log.
        comment = f"{message.sender_label}: {message.body}"

        if intent is Intent.ITS_OWN_EXPENSE:
            # Said of a transfer the bot suspected was reimbursing a bill: it is
            # its own expense, so it must not merge into anything.
            outcome = await self._create_regardless(
                receipt, corrected, asked.photo_path, comment=comment
            )
        else:
            # Agreeing means do what was proposed, which may be a merge rather
            # than a new row, so matching runs and the same doubt is not raised
            # again. A correction goes through matching afresh.
            outcome = await self._file_expense(
                receipt,
                corrected,
                asked.photo_path,
                comment=comment,
                confirmed=intent is Intent.AGREES,
                answered=True,
                asked_why=asked.detail,
            )

        settled = await self._reconsider_open_questions(receipt)
        if outcome.action not in (Action.ASKED_HUMAN, Action.PARKED):
            # A new question or a parking notice was already said in the group,
            # and following it with "Done" would say the opposite.
            await self._say_in_group(message, _confirmation(outcome, settled))
        await self._tell_owner(answer_notice(message, asked, outcome.detail))
        return outcome

    async def _lists_the_open_bills(self, receipt: Message, verdict: Classification) -> bool:
        """Whether the shares someone listed are the unpaid bills this transfer settles.

        Judged by what is in the books and not by how the answer was worded:
        matching must settle exactly these rows, and every listed figure must
        be one of their amounts. A genuine division of a payment that happens
        to settle nothing is left to be divided.
        """
        parts = self._last_interpretation.understanding.parts if self._last_interpretation else []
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
        """A receipt already in the books that this message is a reply to.

        This is how a mistake is fixed after the question is long gone: reply to
        the original photo and say what is wrong. None when the reply points at
        a question bubble, a receipt still being asked about, or anything the
        bot did not file.
        """
        replied_to = message.reply_to_message
        if replied_to is None or self._expenses is None:
            return None
        key = (message.chat.id, replied_to.message_id)
        if any(question.key == key for question in questions):
            return None
        try:
            record = await self._log.latest_for(*key)
        except Exception:
            log.exception("could not look up the receipt %s replied to", replied_to.message_id)
            return None
        filed = (
            Action.CREATED_EXPENSE,
            Action.ENRICHED_EXPENSE,
            Action.SETTLED_MANY,
            Action.DUPLICATE_EXPENSE,
        )
        if record is None or record.action not in filed or stored_verdict(record) is None:
            return None
        return record

    async def _withdraw(self, record: MessageRecord) -> None:
        """Take one receipt's evidence back out of the books.

        A row may hold this receipt next to another one, and the fields they
        gave it are mixed together, so the row cannot be unpicked. It is deleted
        and the other receipts that backed it are filed again from their stored
        readings, which costs nothing and leaves each one alone in the books
        until the corrected receipt is filed and matched afresh.
        """
        assert self._expenses is not None
        url = telegram_message_url(record.chat_id, record.message_id)
        rows = [
            row
            for row in await self._expenses.load_expenses()
            if url in (row.bill_photo_url, row.transfer_photo_url)
        ]
        others: list[MessageRecord] = []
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

    async def _record_at(self, url: str | None, chat_id: int) -> MessageRecord | None:
        """The log record for a message link, if it is in this chat."""
        if not url:
            return None
        tail = url.rstrip("/").rsplit("/", 1)[-1]
        if not tail.isdigit() or f"/{str(chat_id).removeprefix('-100')}/" not in url:
            return None
        return await self._log.latest_for(chat_id, int(tail))

    async def _understand(
        self, message: Message, questions: list[MessageRecord]
    ) -> tuple[MessageRecord | None, Intent | None, int | None]:
        """Which question a message answers, what it means, and any total.

        A question and an intent of None together mean this was not an answer
        at all, so ordinary conversation falls through untouched. An intent
        without a question means it was meant as one and could not be used.

        The plain cases are settled here for nothing: one question waiting and
        a reply of "ok" or "260k" needs no help. Everything else is read by the
        model, because three times a keyword list has thrown away an answer
        that any person would have understood.
        """
        self._last_interpretation = None
        hinted = await self._question_replied_to(message, questions)
        reply = parse_reply(message.body)
        settled = _plainly(reply)

        if settled is not None and not reply.needs_reading:
            # Still by the rule that a figure describes a bill, so a total
            # typed under a transfer corrects the bill missing from its batch.
            routed = _question_answered(reply, hinted, questions)
            if routed is not None:
                return routed, settled, reply.amount_idr

        if self._interpret is None:
            # No model to ask, so the parser's verdict stands or nothing does.
            if settled is not None and hinted is not None:
                return hinted, settled, reply.amount_idr
            # A reply to the question was meant as an answer even when it
            # cannot be used, so it is queried rather than passed over.
            return (None, Intent.UNCLEAR, None) if hinted is not None else (None, None, None)

        understanding = await self._read_the_answer(message, questions, hinted)
        if understanding.intent is Intent.SPLITS_THE_EXPENSE and not understanding.splits_cleanly:
            # Shares that cannot even be laid out are a misreading rather than
            # a division, and asking costs less than filing part of a payment.
            return None, Intent.UNCLEAR, None
        if not understanding.is_sure:
            # Asked again when it was plainly meant for the bot, because the
            # person can then say more. Left alone when it was not: the group
            # is a working chat and most of what goes through it is people
            # talking to each other.
            if hinted is not None or understanding.is_an_answer:
                return None, Intent.UNCLEAR, None
            return None, None, None

        answered = next(
            (
                question
                for question in questions
                if question.message_id == understanding.answers_message_id
            ),
            hinted,
        )
        if understanding.amount_idr is not None:
            # By the same rule the parser follows: a figure describes a bill,
            # never the bank screenshot that reimbursed it.
            answered = _the_bill_among(answered, questions) or answered
        if answered is None:
            return None, Intent.UNCLEAR, None
        return answered, understanding.intent, understanding.amount_idr

    async def _read_the_answer(
        self, message: Message, questions: list[MessageRecord], hinted: MessageRecord | None
    ) -> "Understanding":
        """Put the waiting questions and the typed message to the model."""
        assert self._interpret is not None
        said = message.body
        if hinted is not None:
            # Which question they replied to is the strongest thing we know, so
            # it is said rather than left to be inferred from the words.
            said = f"{said}\n(typed as a reply to the question about message {hinted.message_id})"
        interpretation = await self._interpret([_describe(q) for q in questions], said)
        self._last_interpretation = interpretation
        return interpretation.understanding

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
        self, message: Message, questions: list[MessageRecord]
    ) -> MessageRecord | None:
        """The open question a reply points at, by way of the receipt it named."""
        asked = await self._asked_as(message)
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
        self, message: Message, questions: list[MessageRecord]
    ) -> Outcome | None:
        """An answer to a question that has since been answered by someone else.

        Two people reach for the same question, or one answer closes a whole
        batch while another is still being typed. Saying what became of it is
        the only way to tell that apart from an answer that went nowhere.
        """
        asked = await self._asked_as(message)
        if asked is None or any(question.key == asked.key for question in questions):
            return None
        await self._say_in_group(
            message,
            "That question has already been settled, so I have left things as they are. "
            "If it was settled wrongly, say what the expense should be and I will look again.",
        )
        return await self._remember(
            message,
            Action.IGNORED,
            f"the question about message {asked.message_id} was settled before this answer",
            question_message_id=asked.question_message_id,
        )

    async def _nothing_waiting(self, message: Message) -> Outcome | None:
        """Someone answering when there is nothing left to answer.

        Staying silent here reads as agreement: the answer looks sent, and
        nothing says it was never used. It happens when a question has already
        been settled, when the bot was restarted, or when the photo it was
        about never reached the books at all. The model is asked whether it was
        being spoken to, because most of what goes through a working group chat
        is not for the bot and replying to all of it would be worse than
        silence.
        """
        if self._interpret is None:
            return None
        interpretation = await self._interpret([], message.body)
        if not interpretation.understanding.is_an_answer:
            return None
        await self._say_in_group(
            message,
            "I have no question open, so I could not use that. If it was about a photo, "
            "send the photo again and I will ask about it.",
        )
        return await self._remember(
            message,
            Action.IGNORED,
            f"nothing was waiting to answer {message.body!r}",
            usage=interpretation.usage,
        )

    async def _not_understood(self, message: Message, intent: Intent) -> Outcome:
        """Say what is still missing, so the next answer can settle it."""
        note = ""
        if self._last_interpretation is not None:
            note = self._last_interpretation.understanding.note
        await self._say_in_group(message, note or what_went_wrong(parse_reply(message.body)))
        return await self._remember(
            message,
            Action.IGNORED,
            f"could not use the answer {message.body!r}: {note}",
            usage=self._last_interpretation.usage if self._last_interpretation else None,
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
        if await self._log.times_asked(asked.chat_id, asked.message_id) >= MAX_QUESTIONS:
            kept = stored_verdict(asked)
            return await self._park(
                message_from(asked),
                ClassificationResult(kept, result.usage) if kept is not None else result,
                asked.photo_path,
                objection,
                asked.message_url,
            )
        question_message_id = await self._say_in_group(
            message,
            f"That still does not settle it: {objection} "
            "Reply with the total in IDR, or 'no' if it is not an expense.",
        )
        kept = stored_verdict(asked)
        if kept is not None and kept.expense is not None:
            result = ClassificationResult(kept, result.usage)
        return await self._remember(
            message_from(asked),
            Action.ASKED_HUMAN,
            objection,
            asked.photo_path,
            result=result,
            question_message_id=question_message_id,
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
            verdict = stored_verdict(record)
            if verdict is None or verdict.expense is None:
                continue
            outcome = await self._file_expense(
                message_from(record),
                ClassificationResult(verdict, Usage(self._model_name(), 0, 0, 0, 0)),
                record.photo_path,
                may_ask=False,
            )
            trace.note("replay", outcome.action.value, receipt=record.message_id)
            if outcome.action in (Action.SETTLED_MANY, Action.ENRICHED_EXPENSE):
                settled.append(outcome.detail)
        return settled

    async def _open_questions(self) -> list[MessageRecord]:
        """Photos handed to a person lately and not resolved since."""
        since = datetime.now(UTC) - QUESTION_MEMORY
        try:
            return await self._log.open_questions(since)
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
        pending = await self._open_questions()
        return [record for record in pending if record.key != (message.chat.id, message.message_id)]
