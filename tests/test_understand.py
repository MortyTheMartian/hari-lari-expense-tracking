"""Reading a message into a Brief, and holding the Brief to what was written.

The captions here are the group's own, in English and Indonesian, and each
Brief is what the model returned for it when run live, or what it could
plausibly return. What is asserted is what survives `checked`: the figures,
counts and dates the sender wrote, and nothing the model carried over from
the question, the history or its own arithmetic.
"""

from datetime import date
from types import SimpleNamespace

import pytest

from hari_lari_expense_tracking.brief import (
    Directive,
    DirectiveKind,
    Intent,
    Part,
    RefersTo,
    Relation,
    Role,
    SpeechAct,
)
from hari_lari_expense_tracking.understand import (
    INSTRUCTIONS,
    Conversation,
    OpenAIUnderstander,
    OpenQuestion,
    ReadBy,
    build_understander,
    checked,
    obviously_chatter,
    plain_answer,
)

from .conftest import item, make_brief

SENT_ON = date(2026, 11, 15)


def caption(said: str, **changes) -> Conversation:
    fields = {"said": said, "has_photo": True, "sent_on": SENT_ON}
    return Conversation(**(fields | changes))


def typed(said: str, **changes) -> Conversation:
    return caption(said, has_photo=False, **changes)


def documents(**changes):
    return make_brief(speech_act=SpeechAct.NEW_DOCUMENTS, intent=None, **changes)


def bill(amount_idr: int | None, what: str | None = None, **changes):
    return item(amount_idr, what, role=Role.BILL, **changes)


# --- the real captions ---------------------------------------------------------


def test_four_bills_and_their_figures_survive_the_check():
    """#335, the photo of four bills filed as one."""
    said = (
        "15 November 2026, four bills. \n\nThree bills/expenses for building materials: "
        "286k, 30k, and 56k.\n\nLaundry bill: 59.2k"
    )
    read = documents(
        declared_count=4,
        items=[
            bill(286_000, "building materials"),
            bill(30_000, "building materials"),
            bill(56_000, "building materials"),
            bill(59_200, "laundry"),
        ],
        stated_date="2026-11-15",
    )

    brief, doubts = checked(read, caption(said))

    assert doubts == []
    assert [i.amount_idr for i in brief.items] == [286_000, 30_000, 56_000, 59_200]
    assert brief.declared_count == 4 and brief.bills_stated == 4
    assert brief.stated_date == "2026-11-15"


def test_a_total_of_three_bills_counts_as_three():
    """#337: "Three building materials bills: total 372,000" is one figure for three bills,
    and the count of four nobody wrote is what the figures add up to."""
    said = (
        "Reimbursement transfer for \n\nLaundry bill 59,200\n"
        "Three building materials bills: total 372,000"
    )
    read = documents(
        declared_count=4,
        items=[bill(59_200, "laundry"), bill(372_000, "building materials", count=3)],
        relation=Relation.REIMBURSES_THESE,
    )

    brief, doubts = checked(read, caption(said))

    assert doubts == []
    assert brief.bills_stated == 4
    assert brief.declared_count == 4, "kept: the figures account for four bills"


def test_four_bills_listed_in_an_answer_correct_the_reading_rather_than_split_it():
    """#339, the answer to "is this one bill?". Several figures make no single total."""
    said = (
        "These are four bills in total.\n\nThree bills for construction materials\n"
        "1. 286k\n2. 30k\n3. 56k\n\nLaundry bill (not written) but totals 59.2k"
    )
    read = make_brief(
        intent=Intent.CORRECTS_THE_READING,
        about=335,
        declared_count=4,
        items=[bill(286_000), bill(30_000), bill(56_000), bill(59_200, "laundry")],
    )

    brief, doubts = checked(read, typed(said, known_ids=frozenset({335})))

    assert doubts == []
    assert [i.amount_idr for i in brief.items] == [286_000, 30_000, 56_000, 59_200]
    assert brief.declared_count == 4
    assert brief.total_idr is None, "four figures are four bills, not one total"
    assert brief.parts == []


def test_millions_written_as_j_split_one_payment_two_ways():
    """#84: "3.5j" is 3,500,000, and two shares of it are a clean split."""
    said = (
        "3.5j for kitchen worker and 3.5j for construction worker paid to husband for both "
        "husband and wife"
    )
    read = make_brief(
        intent=Intent.SPLITS_THE_EXPENSE,
        about=84,
        items=[bill(3_500_000, "kitchen worker"), bill(3_500_000, "construction worker")],
    )

    brief, doubts = checked(read, typed(said, known_ids=frozenset({84})))

    assert doubts == []
    assert brief.splits_cleanly
    assert brief.parts == [
        Part(amount_idr=3_500_000, what="kitchen worker"),
        Part(amount_idr=3_500_000, what="construction worker"),
    ]


def test_sisanya_is_the_rest_and_its_figure_is_worked_out_not_taken():
    """ "2 juta tukang, sisanya dapur": the rest has no figure of its own, so one the
    model supplies by subtracting is dropped."""
    read = make_brief(
        intent=Intent.SPLITS_THE_EXPENSE,
        items=[
            item(2_000_000, "tukang"),
            item(1_500_000, "dapur", the_rest=True),
        ],
    )

    brief, doubts = checked(read, typed("2 juta tukang, sisanya dapur"))

    assert brief.parts == [
        Part(amount_idr=2_000_000, what="tukang"),
        Part(amount_idr=None, what="dapur"),
    ]
    assert brief.splits_cleanly
    assert doubts == ["dropped 1,500,000 IDR given for the rest, which is worked out"]


@pytest.mark.parametrize(
    ("said", "figures"),
    [
        ("Kitchen ingredients 378k", [378_000]),
        ("Laundry bill: 59.2k", [59_200]),
        ("Laundry bill 59,200", [59_200]),
        ("286k, 30k, and 56k", [286_000, 30_000, 56_000]),
        ("297k, the expense belongs to the transfer receipt", [297_000]),
        ("2,5jt tukang", [2_500_000]),
    ],
)
def test_figures_written_every_way_the_group_writes_them_are_kept(said, figures):
    read = documents(items=[item(figure) for figure in figures])

    brief, doubts = checked(read, caption(said))

    assert [i.amount_idr for i in brief.items] == figures
    assert doubts == []


def test_a_weight_is_not_a_figure():
    """ "Bill for 2kg coffee bean" once read as 2,000 IDR."""
    brief, doubts = checked(
        documents(items=[item(2_000, "coffee bean")]), caption("Bill for 2kg coffee bean")
    )

    assert brief.items == []
    assert doubts == ["dropped 2,000 IDR, which is not written in the message"]


def test_reim_points_back_without_borrowing_the_question_s_figure_or_id():
    """#79, "Reim kitchen ingredients", sent while a question about #78 was open at 534k.

    Live, the model added the expense id it saw in the history. Figures and ids
    belong to the sender's words or nowhere.
    """
    question = OpenQuestion(
        message_id=78, about="Kitchen ingredients", asked="no bill yet", amount_k_idr=534
    )
    read = documents(
        items=[item(534_000, "kitchen ingredients", role=Role.TRANSFER)],
        relation=Relation.REIMBURSES_THESE,
        refers_to=RefersTo(message_id=78, expense_id="exp_20261105_3ce9a5", description="kitchen"),
    )

    brief, doubts = checked(
        read,
        caption("Reim kitchen ingredients", questions=(question,), known_ids=frozenset({78})),
    )

    assert brief.items == []
    assert brief.refers_to.message_id == 78, "the question it was shown is fair to name"
    assert brief.refers_to.expense_id is None
    assert brief.relation is Relation.REIMBURSES_THESE
    assert doubts == [
        "dropped 534,000 IDR, which is not written in the message",
        "dropped exp_20261105_3ce9a5, which is not written in the message",
    ]


def test_an_expense_id_written_in_the_message_is_kept():
    """#257, a photo captioned with the expense it belongs to."""
    read = make_brief(
        speech_act=SpeechAct.INSTRUCTION,
        refers_to=RefersTo(message_id=None, expense_id="exp_20261107_3e8033", description=None),
    )

    brief, doubts = checked(read, caption("Match to expense exp_20261107_3E8033"))

    assert brief.refers_to.expense_id == "exp_20261107_3e8033"
    assert doubts == []


def test_a_message_the_model_was_never_shown_is_not_pointed_at():
    read = make_brief(about=287)

    brief, doubts = checked(read, typed("Tujuh Gagak CV transfer and Foci bakery bill match"))

    assert brief.refers_to.message_id is None
    assert doubts == ["dropped message 287, which it was never shown"]


def test_the_written_date_is_the_date_whatever_the_model_read():
    """#282: "6 Nov 2026" is the 6th, not the day before."""
    read = documents(items=[item(378_000)], stated_date="2026-11-05")

    brief, doubts = checked(
        read, caption("6 Nov 2026, Reim kitchen ingredients, 378k", sent_on=date(2026, 11, 7))
    )

    assert brief.stated_date == "2026-11-06"
    assert doubts == ["the model read the date as 2026-11-05; the message says 2026-11-06"]


def test_a_month_alone_is_not_a_date():
    """ "Oktober gardening invoice" says which month, not which day."""
    read = documents(stated_date="2026-10-01")

    brief, doubts = checked(read, caption("Oktober gardening invoice"))

    assert brief.stated_date is None
    assert doubts == ["the model read the date as 2026-10-01; no date is written plainly"]


def test_a_count_nobody_stated_is_dropped():
    read = documents(declared_count=3, items=[item(747_000)])

    brief, doubts = checked(read, caption("Kitchen ingredients in total 747k"))

    assert brief.declared_count is None
    assert doubts == ["dropped a count of 3, which the message does not state"]


def test_the_day_of_a_date_is_not_a_count():
    """Message 167, read live as two documents because of the '2' in the date."""
    read = documents(declared_count=2)

    brief, doubts = checked(
        read,
        caption("Building materials bill, transfer receipt 2 nov 2026", sent_on=date(2026, 11, 3)),
    )

    assert brief.declared_count is None
    assert "dropped a count of 2, which the message does not state" in doubts


@pytest.mark.parametrize("said", ["empat nota", "4 bills", "four bills"])
def test_a_count_written_in_either_language_is_kept(said):
    brief, doubts = checked(documents(declared_count=4), caption(said))

    assert brief.declared_count == 4
    assert doubts == []


def test_a_shop_named_without_a_figure_is_not_an_item():
    """ "Eggs" came back live as an item with no amount."""
    brief, doubts = checked(documents(items=[item(None, "eggs")]), caption("Eggs"))

    assert brief.items == []
    assert doubts == []


def test_create_four_expenses_is_a_directive_on_an_agreement():
    """#343, the answer to "does this transfer reimburse the photo of four bills?"."""
    read = make_brief(
        intent=Intent.AGREES,
        about=337,
        relation=Relation.REIMBURSES_THESE,
        directives=[Directive(kind=DirectiveKind.FILE_SEPARATELY, count=4, said="four")],
    )
    said = "This is correct, the transfer matches/is the reimbursement. Create four expenses."

    brief, doubts = checked(read, typed(said, known_ids=frozenset({337})))

    assert doubts == []
    assert brief.is_sure and brief.is_an_answer
    assert brief.directives[0].kind is DirectiveKind.FILE_SEPARATELY
    assert brief.total_idr is None


def test_a_figure_given_as_the_transfer_never_rewrites_it():
    """#199, "Accept as 982k total due to roundup", under a transfer of 979,712.

    Taken as a correction it rewrote the transfer to 982k, which then matched
    five different sets of bills and was asked about instead of settling them.
    """
    brief = make_brief(
        intent=Intent.CORRECTS_THE_READING,
        about=197,
        items=[item(982_000, role=Role.TRANSFER)],
    )

    assert brief.total_idr is None


def test_one_figure_given_for_a_bill_is_the_total():
    brief = make_brief(intent=Intent.CORRECTS_THE_READING, items=[bill(260_000)])

    assert brief.total_idr == 260_000


def test_a_split_has_no_single_total():
    brief = make_brief(intent=Intent.SPLITS_THE_EXPENSE, items=[bill(4_000_000)])

    assert brief.total_idr is None
    assert not brief.splits_cleanly, "one share divides nothing"


@pytest.mark.parametrize(
    ("intent", "confidence", "sure"),
    [
        (Intent.AGREES, 0.9, True),
        (Intent.AGREES, 0.7, False),
        (Intent.UNCLEAR, 0.95, False),
        (None, 0.95, False),
    ],
)
def test_an_answer_is_sure_only_with_an_intent_and_enough_confidence(intent, confidence, sure):
    assert make_brief(intent=intent, confidence=confidence).is_sure is sure


def test_a_parser_answer_has_the_model_s_shape():
    agreed = plain_answer(Intent.AGREES, 7, None, "ok")
    corrected = plain_answer(Intent.CORRECTS_THE_READING, 7, 260_000, "260k")
    alone = plain_answer(Intent.ITS_OWN_EXPENSE, 7, None, "alone")

    assert agreed.is_sure and agreed.is_an_answer and agreed.refers_to.message_id == 7
    assert corrected.total_idr == 260_000
    assert alone.relation is Relation.ITS_OWN


# --- what is let go for nothing --------------------------------------------------


@pytest.mark.parametrize(
    "said",
    [
        "Already correctly executed. Well done.",
        "the delivery is here, who is signing?",
        "👍",
        "",
    ],
)
def test_people_talking_to_each_other_is_let_go_for_nothing(said):
    assert obviously_chatter(typed(said))


@pytest.mark.parametrize(
    "said",
    [
        "Kitchen ingredients 378k",
        "reim kitchen",
        "Alone",
        "sendiri",
        "This is a separate expense",
        "Why did this not get matched to expense exp_20261107_3e8033",
    ],
)
def test_anything_that_could_be_about_a_receipt_is_read(said):
    assert not obviously_chatter(typed(said))


def test_chatter_is_never_assumed_while_something_could_make_it_an_answer():
    question = OpenQuestion(message_id=7, about="a bill", asked="unreadable total")
    said = "the delivery is here, who is signing?"

    assert not obviously_chatter(typed(said, questions=(question,)))
    assert not obviously_chatter(typed(said, is_reply=True))
    assert not obviously_chatter(caption(said))


# --- what the model is shown ------------------------------------------------------


def test_the_model_is_shown_each_question_and_what_it_asked_for():
    question = OpenQuestion(
        message_id=7,
        about="A seller's invoice marked Lunas",
        asked="the total is faint",
        expects="the total in IDR, or 'ok' to accept what was read",
        amount_k_idr=260,
    )
    text = typed(
        "260k",
        sender="@ray",
        questions=(question,),
        replied_to="the bot's question about message 7",
        recent=('#7 @ray, photo: "Lunas"',),
    ).as_text()

    assert "typed text, with no photo" in text
    assert "Question about message 7:" in text
    assert "read as: 260 thousand IDR" in text
    assert "the bot asked for: the total in IDR, or 'ok' to accept what was read" in text
    assert "It is a reply to: the bot's question about message 7" in text
    assert '#7 @ray, photo: "Lunas"' in text
    assert text.endswith("The message, from @ray:\n260k")


def test_the_model_is_told_when_nothing_is_waiting():
    text = caption("Gardening").as_text()

    assert "came with a photo" in text
    assert "No questions are waiting." in text
    assert "It is not a reply to anything." in text


# --- the call itself --------------------------------------------------------------


class FakeResponses:
    def __init__(self, parsed=None, error: Exception | None = None) -> None:
        self.parsed = parsed
        self.error = error
        self.requests: list[dict] = []

    async def parse(self, **request):
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(
            output_parsed=self.parsed,
            usage=SimpleNamespace(
                input_tokens=1_200,
                input_tokens_details=SimpleNamespace(cached_tokens=800),
                output_tokens=150,
                output_tokens_details=SimpleNamespace(reasoning_tokens=60),
            ),
        )


def understander(responses: FakeResponses) -> OpenAIUnderstander:
    return OpenAIUnderstander(
        api_key="sk-test", model="gpt-6-luna", client=SimpleNamespace(responses=responses)
    )


async def test_a_reading_is_checked_and_its_cost_kept():
    responses = FakeResponses(documents(items=[item(534_000)], stated_date="2026-11-05"))

    reading = await understander(responses)(caption("Reim kitchen ingredients"))

    assert reading.read_by is ReadBy.MODEL
    assert reading.brief.items == [] and reading.brief.stated_date is None
    assert len(reading.doubts) == 2
    assert reading.charged is not None and reading.charged.output_tokens == 150
    [request] = responses.requests
    assert request["instructions"] == INSTRUCTIONS
    assert request["input"][0]["content"].endswith("Reim kitchen ingredients")
    assert request["reasoning"] == {"effort": "low"}


async def test_a_failed_call_claims_nothing():
    """Never mistaken for an answer, and a photo is still read as documents."""
    responses = FakeResponses(error=RuntimeError("rate limited"))

    on_text = await understander(responses)(typed("They belong together"))
    on_photo = await understander(responses)(caption("Gardening"))

    assert on_text.read_by is ReadBy.FALLBACK
    assert not on_text.brief.is_an_answer and not on_text.brief.is_sure
    assert on_text.brief.speech_act is SpeechAct.CHATTER
    assert "rate limited" in on_text.brief.note
    assert on_text.charged is None
    assert on_photo.brief.speech_act is SpeechAct.NEW_DOCUMENTS


async def test_a_reply_that_would_not_parse_claims_nothing_but_was_paid_for():
    reading = await understander(FakeResponses(parsed=None))(typed("ok"))

    assert reading.read_by is ReadBy.FALLBACK
    assert not reading.brief.is_an_answer
    assert reading.charged is not None, "the tokens were spent all the same"


def test_no_key_means_no_understander(settings):
    assert build_understander(settings) is None
    assert isinstance(
        build_understander(settings.model_copy(update={"openai_api_key": "sk-test"})),
        OpenAIUnderstander,
    )
