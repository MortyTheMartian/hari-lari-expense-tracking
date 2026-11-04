import pytest

from hari_lari_expense_tracking.pricing import MODEL_RATES, Usage


def test_cost_follows_the_published_rates():
    # gpt-6-luna is $0.10 per million in, $0.50 per million out.
    usage = Usage(
        model="gpt-6-luna",
        input_tokens=2_000_000,
        cached_input_tokens=0,
        output_tokens=1_000_000,
        reasoning_tokens=0,
    )

    assert usage.cost_usd == pytest.approx(0.20 + 0.50)


def test_cached_input_is_billed_once_at_the_cheaper_rate():
    usage = Usage(
        model="gpt-6-luna",
        input_tokens=1_000_000,
        cached_input_tokens=900_000,
        output_tokens=0,
        reasoning_tokens=0,
    )

    # 100k uncached at $0.10/M plus 900k cached at $0.01/M, not 1M at both.
    assert usage.billed_input_tokens == 100_000
    assert usage.cost_usd == pytest.approx(0.01 + 0.009)


def test_reasoning_tokens_are_part_of_the_output_count_not_an_extra_charge():
    """OpenAI reports reasoning inside output_tokens; it is kept only for visibility."""
    with_reasoning = Usage("gpt-6-luna", 1000, 0, 500, 400)
    without = Usage("gpt-6-luna", 1000, 0, 500, 0)

    assert with_reasoning.cost_usd == without.cost_usd
    assert "400 reasoning" in with_reasoning.summary()


def test_an_unpriced_model_reports_zero_rather_than_a_wrong_number():
    usage = Usage("some-model-released-tomorrow", 10_000, 0, 5_000, 0)

    assert usage.cost_usd == 0.0


def test_the_default_model_has_a_rate_so_costs_are_never_silently_zero():
    from hari_lari_expense_tracking.config import Settings

    default_model = Settings.model_fields["openai_model"].default

    assert default_model in MODEL_RATES


def test_a_realistic_expense_stays_well_inside_two_cents():
    """One image plus the fixed prompt, twice, for a bill and a transfer receipt."""
    per_photo = Usage(
        "gpt-6-luna",
        input_tokens=2_200,
        cached_input_tokens=0,
        output_tokens=900,
        reasoning_tokens=600,
    )

    assert per_photo.cost_usd * 2 < 0.02
