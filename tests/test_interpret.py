"""Reading a typed answer with the model rather than a keyword list.

The rule the owner set is that he should not have to learn a vocabulary: "The
model shall not be constrained to requiring specific responses. It should be
able to make the right inference from my simple responses." So what is tested
here is the handling around the reading, not the reading itself: that a
doubtful answer comes back as something to ask about rather than something to
file, and that a failed call is never mistaken for agreement.
"""

import pytest

from hari_lari_expense_tracking.interpret import (
    SURE_ENOUGH,
    Intent,
    OpenAIAnswerInterpreter,
    OpenQuestion,
    Understanding,
    _user_text,
    build_interpreter,
)

A_QUESTION = OpenQuestion(
    message_id=47,
    about="A bank transfer of 830,000 IDR to KETUT SAMPLER.",
    asked=(
        "exp_20261029_a1b2c3 is for exactly this amount and still has no transfer, "
        "but it is dated 29 October and this one 5 November, so whether they are two "
        "halves of one expense or two expenses needs a person"
    ),
    amount_k_idr=830,
)


def understanding(**changes) -> Understanding:
    fields = {
        "is_an_answer": True,
        "answers_message_id": 47,
        "intent": Intent.AGREES,
        "amount_idr": None,
        "confidence": 0.9,
        "note": "They are two halves of one expense.",
    }
    return Understanding(**{**fields, **changes})


class FakeResponses:
    def __init__(self, parsed=None, raises: Exception | None = None) -> None:
        self.parsed = parsed
        self.raises = raises
        self.calls: list[dict] = []

    async def parse(self, **kwargs):
        self.calls.append(kwargs)
        if self.raises is not None:
            raise self.raises
        return FakeResponse(self.parsed)


class FakeResponse:
    def __init__(self, parsed) -> None:
        self.output_parsed = parsed
        self.usage = None


class FakeClient:
    def __init__(self, responses: FakeResponses) -> None:
        self.responses = responses


def interpreter(responses: FakeResponses) -> OpenAIAnswerInterpreter:
    return OpenAIAnswerInterpreter(
        api_key="unused", model="gpt-6-luna", client=FakeClient(responses)
    )


@pytest.mark.parametrize(
    ("confidence", "intent", "sure"),
    [
        (0.95, Intent.AGREES, True),
        (SURE_ENOUGH, Intent.AGREES, True),
        (0.6, Intent.AGREES, False),
        (0.99, Intent.UNCLEAR, False),
    ],
)
def test_only_a_confident_reading_is_acted_on(confidence, intent, sure):
    """Below the line the person is asked again, which is what he asked for:

    "if confidence is not high enough, ask me again I will text with more
    details". A reading held with no real confidence is worse than a question,
    because the wrong figure goes into the books quietly.
    """
    assert understanding(confidence=confidence, intent=intent).is_sure is sure


async def test_a_failed_call_is_unclear_rather_than_agreement():
    """The one reading that must never be guessed at.

    Taking silence from a broken call as "ok" would merge or file on the
    strength of nothing at all.
    """
    reading = interpreter(FakeResponses(raises=RuntimeError("the model is down")))

    interpretation = await reading([A_QUESTION], "same expense")

    assert interpretation.understanding.intent is Intent.UNCLEAR
    assert not interpretation.understanding.is_sure
    assert not interpretation.understanding.is_an_answer


async def test_a_reply_with_nothing_parsed_out_of_it_is_unclear():
    """Running out of output tokens mid-think leaves nothing parsed."""
    interpretation = await interpreter(FakeResponses(parsed=None))([A_QUESTION], "ok")

    assert interpretation.understanding.intent is Intent.UNCLEAR
    assert interpretation.usage.model == "gpt-6-luna"


async def test_what_was_asked_goes_to_the_model_with_what_was_typed():
    """The question's own wording is the context an answer is read against.

    Nothing is worked out again to build it: the reason the bot gave the group
    already names the row a merge was proposed with and both dates, so this is
    what the model needs to tell a yes/no question from a correction.
    """
    responses = FakeResponses(parsed=understanding())
    await interpreter(responses)([A_QUESTION], "Same expense")

    [call] = responses.calls
    sent = call["input"][0]["content"]
    assert "message 47" in sent
    assert "830 thousand IDR" in sent
    assert "two halves of one expense or two expenses" in sent, "the question as asked"
    assert "Same expense" in sent


def test_several_waiting_questions_are_all_described():
    """An answer cannot be routed to a question the model was never shown."""
    other = OpenQuestion(message_id=53, about="A creased invoice.", asked="could not be read")

    sent = _user_text([A_QUESTION, other], "the second one is 260k")

    assert "message 47" in sent and "message 53" in sent


def test_no_api_key_leaves_the_parser_to_cope_alone(settings):
    """The bot stays usable without a key, as it does for classifying."""
    assert build_interpreter(settings.model_copy(update={"openai_api_key": ""})) is None
    assert build_interpreter(settings.model_copy(update={"openai_api_key": "sk-test"})) is not None
