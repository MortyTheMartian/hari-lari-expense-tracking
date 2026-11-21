"""What a classification actually cost.

Every call's cost is written to the message log, because the budget for this
service is about two cents per expense and the only way to know we are inside
it is to measure. Reasoning tokens are the reason this matters: they bill at
the output rate and do not appear in the answer, so a model left at a high
reasoning effort can cost many times what the visible output suggests.

Rates are US dollars per million tokens, standard tier, short context, taken
from OpenAI's pricing page on 2026-11-04. They do change.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Rates:
    input: float
    cached_input: float
    output: float


MODEL_RATES: dict[str, Rates] = {
    "gpt-6-astra": Rates(input=10.00, cached_input=1.00, output=50.00),
    "gpt-6.1-sol": Rates(input=2.00, cached_input=0.10, output=10.00),
    "gpt-6-sol": Rates(input=2.00, cached_input=0.20, output=10.00),
    "gpt-6.1-terra": Rates(input=1.00, cached_input=0.05, output=5.00),
    "gpt-6-luna": Rates(input=0.10, cached_input=0.01, output=0.50),
    "gpt-5.6-sol": Rates(input=4.00, cached_input=0.40, output=20.00),
    "gpt-5.6-terra": Rates(input=2.00, cached_input=0.20, output=12.00),
    "gpt-5.6-luna": Rates(input=0.20, cached_input=0.02, output=1.20),
    "gpt-5": Rates(input=1.25, cached_input=0.125, output=10.00),
    "gpt-5-nano": Rates(input=0.05, cached_input=0.005, output=0.40),
    # Deprecated by OpenAI, retires 2026-12-11. Here only to price old log rows.
    "gpt-5-mini": Rates(input=0.25, cached_input=0.025, output=2.00),
}

PER_MILLION = 1_000_000


@dataclass(frozen=True)
class Usage:
    """Tokens consumed by one classification, and what they cost."""

    model: str
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    reasoning_tokens: int

    @property
    def billed_input_tokens(self) -> int:
        """Cached tokens are billed separately, so they must not be counted twice."""
        return max(0, self.input_tokens - self.cached_input_tokens)

    @property
    def cost_usd(self) -> float:
        """Zero for a model with no published rate, so a new model is obvious."""
        rates = MODEL_RATES.get(self.model)
        if rates is None:
            return 0.0
        return (
            self.billed_input_tokens * rates.input
            + self.cached_input_tokens * rates.cached_input
            + self.output_tokens * rates.output
        ) / PER_MILLION

    def plus(self, other: "Usage | None") -> "Usage":
        """Two calls charged to one record, when both were made with the same model.

        A different model's tokens cannot be priced at this one's rates, so
        they are left off rather than charged wrongly.
        """
        if other is None or other.model != self.model:
            return self
        return Usage(
            model=self.model,
            input_tokens=self.input_tokens + other.input_tokens,
            cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
        )

    def summary(self) -> str:
        reasoning = f", {self.reasoning_tokens} reasoning" if self.reasoning_tokens else ""
        cached = f", {self.cached_input_tokens} cached" if self.cached_input_tokens else ""
        return (
            f"{self.input_tokens} in{cached}, {self.output_tokens} out{reasoning}"
            f" = ${self.cost_usd:.5f}"
        )
