"""A chat client for an OpenAI-compatible endpoint, set up the way PEAR's own robot station calls its vLLM server
(pear/deploy/station/agent_loop/clients/vllm.py): temperature 1, top-p 0.95, thinking on and preserved across
turns, images as JPEG data URLs."""

from __future__ import annotations

import base64
import io
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

JPEG_QUALITY = 90  # PEAR's station sends every image as JPEG at this quality


def image_part(image: Image.Image | str | Path) -> dict[str, Any]:
    """An image (a PIL image or a file path) as a chat content part."""
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "JPEG", quality=JPEG_QUALITY)
    data = base64.b64encode(buffer.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + data}}


@dataclass
class Reply:
    answer: str
    reasoning: str
    finish_reason: str | None
    prompt_tokens: int
    completion_tokens: int
    seconds: float


@dataclass
class ChatClient:
    base_url: str
    model: str
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 1.0
    top_p: float = 0.95
    max_tokens: int | None = None
    vllm: bool = True  # send vLLM's chat_template_kwargs (thinking on and preserved), as PEAR's station does
    timeout_s: float = 600.0
    _client: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        from openai import OpenAI

        self._client = OpenAI(base_url=self.base_url, api_key=os.environ.get(self.api_key_env) or "unused",
                              timeout=self.timeout_s, max_retries=2)

    def chat(self, messages: list[dict[str, Any]]) -> Reply:
        request: dict[str, Any] = dict(model=self.model, messages=messages, temperature=self.temperature,
                                       top_p=self.top_p)
        if self.max_tokens:
            request["max_tokens"] = self.max_tokens
        if self.vllm:
            request["extra_body"] = {"top_k": -1, "repetition_penalty": 1,
                                     "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True}}
        start = time.monotonic()
        response = self._client.chat.completions.create(**request)
        choice = response.choices[0]
        message = choice.message
        # vLLM's reasoning parser returns the chain of thought apart from the answer, under one of these names
        reasoning = getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None) or ""
        usage = response.usage
        return Reply(answer=message.content or "", reasoning=reasoning, finish_reason=choice.finish_reason,
                     prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                     completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                     seconds=round(time.monotonic() - start, 2))

    @staticmethod
    def assistant_message(reply: Reply) -> dict[str, Any]:
        """The answer as it joins the history; its reasoning goes with it, as PEAR's station keeps it."""
        message: dict[str, Any] = {"role": "assistant", "content": reply.answer}
        if reply.reasoning:
            message["reasoning"] = reply.reasoning
        return message
