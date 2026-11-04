"""The classification call.

Uses OpenAI's structured outputs, so the schema in `schema.py` constrains what
the model may answer rather than merely asking it to cooperate: a reply that is
not a valid `Classification` cannot come back. The instructions are passed
separately from the image so their tokens hit the prompt cache, which bills at a
tenth of the normal input rate.
"""

import base64
import logging
from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING

from openai import AsyncOpenAI

from .pricing import Usage
from .prompt import build_instructions
from .schema import Classification, DocumentType, MessageKind

if TYPE_CHECKING:
    from .config import Settings

log = logging.getLogger(__name__)

NO_PHOTO_NOTE = "Text-only message, nothing to read."


@dataclass(frozen=True)
class ClassificationResult:
    classification: Classification
    usage: Usage


class RefusedError(RuntimeError):
    """The model declined to answer, or hit the output cap mid-answer."""


class OpenAIClassifier:
    def __init__(
        self,
        api_key: str,
        model: str,
        reasoning_effort: str = "medium",
        max_output_tokens: int = 2000,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self._client = client or AsyncOpenAI(api_key=api_key)
        self._model = model
        self._reasoning_effort = reasoning_effort
        self._max_output_tokens = max_output_tokens

    async def __call__(self, image: bytes | None, caption: str) -> ClassificationResult:
        content: list[dict[str, object]] = [
            {"type": "input_text", "text": self._user_text(caption)}
        ]
        if image is not None:
            encoded = base64.b64encode(image).decode("ascii")
            content.append(
                {
                    "type": "input_image",
                    "image_url": f"data:image/jpeg;base64,{encoded}",
                    "detail": "high",
                }
            )

        response = await self._client.responses.parse(
            model=self._model,
            instructions=build_instructions(date.today()),
            input=[{"role": "user", "content": content}],
            text_format=Classification,
            reasoning={"effort": self._reasoning_effort},
            max_output_tokens=self._max_output_tokens,
        )

        usage = self._usage(response)
        parsed = response.output_parsed
        if parsed is None:
            # Usually the output cap reached mid-answer, which truncates the
            # JSON. Surfacing it as inconclusive would hide a real failure.
            raise RefusedError(
                f"{self._model} returned no parsable answer "
                f"(status={response.status!r}, {usage.summary()})"
            )

        log.info(
            "classified as %s (%.2f): %s", parsed.kind.value, parsed.confidence, usage.summary()
        )
        return ClassificationResult(classification=parsed, usage=usage)

    def _user_text(self, caption: str) -> str:
        if caption:
            return f"The sender wrote: {caption}"
        return "The sender wrote nothing."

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


def build_classifier(settings: "Settings") -> OpenAIClassifier | None:
    """None when no API key is set, which keeps the rest of the bot usable."""
    if not settings.openai_api_key:
        log.warning("OPENAI_API_KEY is not set; photos will be stored but not classified")
        return None
    return OpenAIClassifier(
        api_key=settings.openai_api_key,
        model=settings.openai_model,
        reasoning_effort=settings.openai_reasoning_effort,
        max_output_tokens=settings.openai_max_output_tokens,
    )


def text_only_not_an_expense() -> Classification:
    """The verdict for a message with no image, used without calling the API."""
    return Classification(
        kind=MessageKind.NOT_EXPENSE,
        document_type=DocumentType.NONE,
        confidence=1.0,
        note=NO_PHOTO_NOTE,
        expense=None,
    )
