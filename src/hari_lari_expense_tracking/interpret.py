"""Working out what a person meant by what they typed.

Three times now a keyword list has thrown away a perfectly clear answer. "The
Lunas/Restoware expense is 260k IDR for a kitchen knife" was discarded for not
being a number. "They belong to the same expense." sent the bot off to re-read
a photograph, which cannot settle whether two rows are one expense. "Ok" was
ignored because it arrived without a reply gesture.

So the words are not matched any more, they are read. The model is given every
question still waiting, with the figures and dates behind each, and the message
as typed, and it says which question is being answered and what the answer is.
When it is not sure, it says so and the person is asked again, which is cheaper
than acting on a guess about money.

The parser in `replies.py` still runs first and still decides the plain cases
for nothing: one question waiting and a reply of "ok" or "260k" needs no help.
This is for everything else.
"""

import logging
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field

from .pricing import Usage

if TYPE_CHECKING:
    from .config import Settings

log = logging.getLogger(__name__)

# Below this the answer is put back to the person rather than acted on. An
# expense filed from a guess is worse than a second question, because nobody
# goes looking for a row that was never doubted.
SURE_ENOUGH = 0.75


class Intent(StrEnum):
    """What a person wants done, which is all the pipeline needs from them."""

    AGREES = "agrees"
    ITS_OWN_EXPENSE = "its_own_expense"
    NOT_AN_EXPENSE = "not_an_expense"
    CORRECTS_THE_READING = "corrects_the_reading"
    SPLITS_THE_EXPENSE = "splits_the_expense"
    UNCLEAR = "unclear"


class Part(BaseModel):
    """One share of a payment that covered more than one kind of expense."""

    model_config = ConfigDict(extra="forbid")

    amount_idr: int | None = Field(
        description=(
            "This share in whole rupiah, or null for the one share described as the rest, "
            "the remainder or what is left. At most one share may be null."
        )
    )
    what: str = Field(
        description=(
            "What this share was for, in the person's own words: 'the kitchen worker', "
            "'cement', 'the security guard'. Never a category name."
        )
    )


class Understanding(BaseModel):
    """The model's reading of a reply. Sent to OpenAI as a strict schema."""

    is_an_answer: bool = Field(
        description=(
            "Whether this message is answering the bot at all, as opposed to people in the "
            "group talking to each other."
        )
    )
    answers_message_id: int | None = Field(
        description="The message id of the question being answered, or null if it is not clear."
    )
    intent: Intent
    amount_idr: int | None = Field(
        description="A total in whole rupiah if one was given, else null. Never a guess."
    )
    parts: list[Part] = Field(
        default_factory=list,
        description=(
            "How to divide one payment that covered more than one kind of expense. Empty "
            "unless the intent is 'splits_the_expense'."
        ),
    )
    confidence: float
    note: str = Field(description="One short sentence: what was understood, or what is missing.")

    @property
    def is_sure(self) -> bool:
        return self.confidence >= SURE_ENOUGH and self.intent is not Intent.UNCLEAR

    @property
    def splits_cleanly(self) -> bool:
        """Whether the shares are at least arguable before the money is checked.

        Two shares at the least, or there is nothing to divide, and no more than
        one left as the remainder, or the remainder cannot be worked out.
        """
        return (
            len(self.parts) >= 2 and sum(1 for part in self.parts if part.amount_idr is None) <= 1
        )


@dataclass(frozen=True)
class OpenQuestion:
    """One question still waiting, as the person would recognise it."""

    message_id: int
    about: str
    asked: str
    amount_k_idr: int | None = None

    def described(self) -> str:
        lines = [f"Question about message {self.message_id}:"]
        lines.append(f"  the photo: {self.about}")
        if self.amount_k_idr is not None:
            lines.append(f"  read as: {self.amount_k_idr} thousand IDR")
        lines.append(f"  asked because: {self.asked}")
        return "\n".join(lines)


@dataclass(frozen=True)
class Interpretation:
    understanding: Understanding
    usage: Usage


INSTRUCTIONS = """\
You help run expense tracking for Hari Lari, a cafe in Bali. Photographs of bills and
bank transfers are read automatically, and when the reading is doubtful the bot asks the
group about it. Your job is to read the answer someone typed and say what they meant.

You will be given every question still waiting and the message as typed. The people
answering are busy, write in English and Indonesian, often in a hurry and rarely in full
sentences. Read for meaning, not for keywords.

Set `is_an_answer` to false when the message is not addressed to you at all. The group is
a working chat and most of what goes through it is people talking to each other: "who
paid for this one?", "I'll send the rest later", "the delivery is here". Saying false
keeps the bot quiet, which is what it should be when it was not being spoken to. Say true
whenever it is plausibly meant for you, even if you cannot tell what it means, because
then the person is asked again and can say more.

Set `answers_message_id` to the question being answered. A message may say which by
repeating a figure, a shop or a date from it. When several questions are waiting and
nothing distinguishes them, that is not clear: say so rather than picking one.

What the answer can sensibly mean follows from what was asked, which the question's
"asked because" gives you in full. A question about a total the bot could not read is
answered by saying the total; a question about whether two rows are halves of one expense
is answered yes or no, and a figure in that answer is unlikely to be a correction.

Set `intent` to one of:

- "agrees": they accept what was put to them. Either the reading was right, or the two
  rows the bot asked about really are two halves of one expense. "ok", "ya", "betul",
  "same expense", "they belong together", "that's the one", "yes it's the reimbursement".
- "its_own_expense": the opposite, for a transfer the bot suspected was reimbursing a
  bill. "separate", "sendiri", "no, that one was paid directly", "not related to that".
- "not_an_expense": the photo should not be in the books at all. "not an expense",
  "bukan", "ignore this", "that was just a price list".
- "corrects_the_reading": they are telling you what the document actually says, which may
  be the total, the shop, what was bought, or several at once. "260k", "it was 2.5jt",
  "the Restoware bill is 260k for a kitchen knife", "that's Toko 39 not Toko 29".
- "splits_the_expense": one payment covered more than one kind of expense and they are
  saying how to divide it. "4jt for the kitchen worker, 3jt for the builder", "2 juta
  tukang, sisanya dapur", "1,5jt was the security guard, the rest is wages". Fill `parts`
  with one entry per share. A share they describe as the rest, the remainder, sisanya or
  what is left gets a null `amount_idr`, and the amount is worked out from the total; at
  most one share may be left that way. Two shares at the least, or there is nothing to
  divide. A list of amounts each naming a shop or a bill ("260k Restoware, 99k toko 39,
  136k Dapur Prima") in answer to a transfer is NOT a split: it says which bills the
  transfer paid. Use "agrees" for that, with `parts` empty. A split divides one payment
  by what it was for ("4jt for the cook, the rest for the builder"), not by whose bill.
- "unclear": it could be more than one of the above, it answers a question that was not
  asked, or it is not an answer at all. Someone talking to another person in the group is
  not answering you.

`parts` is empty for every intent but "splits_the_expense". Put the shares there rather
than in `amount_idr`, which is for a single corrected total.

Put a total in `amount_idr` only when one was actually given, in whole rupiah: "260k" is
260000, "2,5jt" is 2500000, "Rp 533.775" is 533775. A figure that is plainly a year, a
quantity, a time of day or a date is not a total. If no total was given, return null. Do
not infer one from the question.

`confidence` is how sure you are, from 0.0 to 1.0. Be honest. A one-word reply with one
question waiting is clear; the same reply with three questions waiting is not. Below 0.75
the person is asked again, which is the right outcome when you cannot tell: a wrong
amount filed quietly is worse than one more message.

`note` is one short sentence saying what you understood, or when unclear, exactly what
you still need to know, phrased so it can be read out to the group.\
"""


class OpenAIAnswerInterpreter:
    """Reads a typed answer against the questions that are waiting."""

    def __init__(
        self,
        api_key: str,
        model: str,
        reasoning_effort: str = "low",
        max_output_tokens: int = 2_000,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self._client = client or AsyncOpenAI(api_key=api_key)
        self._model = model
        self._reasoning_effort = reasoning_effort
        self._max_output_tokens = max_output_tokens

    async def __call__(self, questions: list[OpenQuestion], said: str) -> Interpretation:
        """Always returns a reading. One it could not make comes back unclear."""
        try:
            return await self._attempt(questions, said)
        except Exception as exc:
            log.exception("could not interpret %r", said)
            return self._cannot_tell(f"The answer could not be read: {exc}")

    async def _attempt(self, questions: list[OpenQuestion], said: str) -> Interpretation:
        response = await self._client.responses.parse(
            model=self._model,
            instructions=INSTRUCTIONS,
            input=[{"role": "user", "content": _user_text(questions, said)}],
            text_format=Understanding,
            reasoning={"effort": self._reasoning_effort},
            max_output_tokens=self._max_output_tokens,
        )
        parsed = response.output_parsed
        usage = self._usage(response)
        if parsed is None:
            return self._cannot_tell("The answer could not be read.", usage)

        log.info(
            "understood as %s (%.2f): %s",
            parsed.intent.value,
            parsed.confidence,
            usage.summary(),
        )
        return Interpretation(parsed, usage)

    def _cannot_tell(self, why: str, usage: Usage | None = None) -> Interpretation:
        return Interpretation(
            Understanding(
                is_an_answer=False,
                answers_message_id=None,
                intent=Intent.UNCLEAR,
                amount_idr=None,
                parts=[],
                confidence=0.0,
                note=why,
            ),
            usage or Usage(self._model, 0, 0, 0, 0),
        )

    def _usage(self, response: object) -> Usage:
        raw = getattr(response, "usage", None)
        if raw is None:
            return Usage(self._model, 0, 0, 0, 0)
        input_details = getattr(raw, "input_tokens_details", None)
        output_details = getattr(raw, "output_tokens_details", None)
        return Usage(
            model=self._model,
            input_tokens=getattr(raw, "input_tokens", 0) or 0,
            cached_input_tokens=getattr(input_details, "cached_tokens", 0) or 0,
            output_tokens=getattr(raw, "output_tokens", 0) or 0,
            reasoning_tokens=getattr(output_details, "reasoning_tokens", 0) or 0,
        )


def _user_text(questions: list[OpenQuestion], said: str) -> str:
    if not questions:
        # Nothing to route an answer to, so the only thing worth deciding is
        # whether the bot is being spoken to at all.
        return (
            "No questions are waiting.\n\n"
            f"Someone in the group typed:\n{said}\n\n"
            "Say whether this was addressed to you about an expense. The intent does not "
            "matter and cannot be acted on; only `is_an_answer` will be used."
        )
    waiting = "\n\n".join(question.described() for question in questions)
    return f"Questions waiting:\n\n{waiting}\n\nSomeone in the group typed:\n{said}"


def build_interpreter(settings: "Settings") -> OpenAIAnswerInterpreter | None:
    """None when no API key is set, which leaves the parser to cope alone."""
    if not settings.openai_api_key:
        return None
    return OpenAIAnswerInterpreter(
        api_key=settings.openai_api_key,
        model=settings.openai_model,
        # Reading a sentence is not the work that reading a creased invoice is,
        # and a long think here would only delay the answer in the group.
        reasoning_effort="low",
    )
