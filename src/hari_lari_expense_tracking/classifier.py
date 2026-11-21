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
from pydantic import ValidationError

from .pricing import Usage
from .prompt import build_instructions
from .schema import Classification, DocumentType, MessageKind

if TYPE_CHECKING:
    from .config import Settings

log = logging.getLogger(__name__)

# The most a second attempt may be given, so that a photo failing twice still
# costs well under the one cent an expense is allowed to.
RETRY_CEILING = 16_000


def sniff_mime(data: bytes) -> str:
    """What the bytes are, judged by their header rather than a filename.

    Telegram photos are always JPEG, but files sent as documents may be PDFs
    or other image formats. Unknown content is treated as JPEG, as before.
    """
    if data.startswith(b"%PDF"):
        return "application/pdf"
    if data.startswith(b"\x89PNG"):
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:3] == b"GIF":
        return "image/gif"
    return "image/jpeg"


_EXTENSIONS = {
    "application/pdf": ".pdf",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "image/jpeg": ".jpg",
}


def extension_for(data: bytes) -> str:
    return _EXTENSIONS[sniff_mime(data)]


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
        max_output_tokens: int = 10_000,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self._client = client or AsyncOpenAI(api_key=api_key)
        self._model = model
        self._reasoning_effort = reasoning_effort
        self._max_output_tokens = max_output_tokens

    async def __call__(
        self, image: bytes | None, caption: str, neighbours: str = "", expected: str = ""
    ) -> ClassificationResult:
        """Always returns a verdict. A photo it cannot read is inconclusive.

        A creased, sideways invoice sends the model deep into reasoning, and
        reasoning tokens come out of the same budget as the answer, so the JSON
        gets cut off mid-sentence. The retry buys more room without asking a
        different question; if that fails too the answer becomes inconclusive,
        which puts the photo in front of a person. Raising instead would lose
        the message entirely, because a webhook that fails is never redelivered.
        """
        try:
            return await self._attempt(
                image, caption, self._max_output_tokens, neighbours, expected
            )
        except (ValidationError, RefusedError) as first:
            log.warning("unusable answer, retrying with a larger budget: %s", first)

        try:
            return await self._attempt(image, caption, self._retry_budget(), neighbours, expected)
        except (ValidationError, RefusedError) as second:
            log.error("%s could not read this photo: %s", self._model, second)
            return self._inconclusive(second)

    def _retry_budget(self) -> int:
        """Twice the room, but bounded so two attempts cannot get expensive.

        Only tokens actually produced are billed, so a budget nobody reaches
        costs nothing. The ceiling exists for the case where something is
        genuinely wrong and the model talks until it is stopped, twice.
        """
        return min(self._max_output_tokens * 2, RETRY_CEILING)

    async def _attempt(
        self,
        image: bytes | None,
        caption: str,
        max_output_tokens: int,
        neighbours: str = "",
        expected: str = "",
    ) -> ClassificationResult:
        content: list[dict[str, object]] = [
            {"type": "input_text", "text": self._user_text(caption)}
        ]
        if image is not None:
            encoded = base64.b64encode(image).decode("ascii")
            mime = sniff_mime(image)
            if mime == "application/pdf":
                content.append(
                    {
                        "type": "input_file",
                        "filename": "document.pdf",
                        "file_data": f"data:application/pdf;base64,{encoded}",
                    }
                )
            else:
                content.append(
                    {
                        "type": "input_image",
                        "image_url": f"data:{mime};base64,{encoded}",
                        "detail": "high",
                    }
                )

        if neighbours:
            # After the image, not before it. Ahead of the photo the same words
            # moved a handwritten "Oktober 2026" to "6 October" in most runs,
            # because the model arrived at the page already looking for a
            # twin; behind it, the page is read first and on its own terms.
            content.append({"type": "input_text", "text": neighbours})

        if expected:
            # Last, and for the same reason as the neighbours: the page is read
            # first and on its own terms, and only then held against the claim.
            content.append({"type": "input_text", "text": expected})

        response = await self._client.responses.parse(
            model=self._model,
            instructions=build_instructions(date.today()),
            input=[{"role": "user", "content": content}],
            text_format=Classification,
            reasoning={"effort": self._reasoning_effort},
            max_output_tokens=max_output_tokens,
        )

        usage = self._usage(response)
        parsed = response.output_parsed
        if parsed is None:
            raise RefusedError(
                f"{self._model} returned no parsable answer "
                f"(status={response.status!r}, {usage.summary()})"
            )

        log.info(
            "classified as %s (%.2f): %s", parsed.kind.value, parsed.confidence, usage.summary()
        )
        return ClassificationResult(classification=parsed, usage=usage)

    def _inconclusive(self, why: Exception) -> ClassificationResult:
        """The tokens of a failed attempt are spent but not reported back.

        The SDK validates as it parses, so a truncated answer arrives as an
        exception with no usage attached. The cost of these is therefore missing
        from the message log, which the note says so nobody trusts the total
        more than it deserves.
        """
        return ClassificationResult(
            classification=Classification(
                kind=MessageKind.INCONCLUSIVE,
                document_type=DocumentType.NONE,
                confidence=0.0,
                note=f"Could not be read in two attempts, so its cost is not counted: {why}",
                expense=None,
            ),
            usage=Usage(self._model, 0, 0, 0, 0),
        )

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
