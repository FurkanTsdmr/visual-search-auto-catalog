"""Generate a sales-ready product title and description from predicted tags."""

from __future__ import annotations

import json
import os

DEFAULT_MODELS = {"anthropic": "claude-sonnet-5-5", "openai": "gpt-4o-mini"}

PROMPT_TEMPLATE = """You are an e-commerce catalogue copywriter.
Write in {language}. Using ONLY the attributes below, return JSON with two keys:
"title": a product title of at most 80 characters,
"description": a 2-3 sentence product description with no invented materials, sizes or brands.

Attributes:
{attributes}
"""


def build_prompt(tags: dict[str, str], language: str = "Turkish") -> str:
    attributes = "\n".join(f"- {k}: {v}" for k, v in tags.items() if v)
    return PROMPT_TEMPLATE.format(language=language, attributes=attributes)


def _parse(text: str) -> dict[str, str]:
    start, end = text.find("{"), text.rfind("}")
    try:
        return json.loads(text[start : end + 1])
    except (ValueError, json.JSONDecodeError):
        return {"title": "", "description": text.strip()}


def generate_listing(
    tags: dict[str, str], language: str = "Turkish", max_tokens: int = 400
) -> dict[str, str]:
    """Call the configured LLM provider (LLM_PROVIDER=anthropic|openai)."""
    provider = os.getenv("LLM_PROVIDER", "anthropic").lower()
    model = os.getenv("LLM_MODEL") or DEFAULT_MODELS.get(provider, "")
    prompt = build_prompt(tags, language)

    if provider == "anthropic":
        import anthropic

        client = anthropic.Anthropic()
        msg = client.messages.create(
            model=model, max_tokens=max_tokens, messages=[{"role": "user", "content": prompt}]
        )
        text = "".join(block.text for block in msg.content if block.type == "text")
    elif provider == "openai":
        from openai import OpenAI

        client = OpenAI()
        resp = client.chat.completions.create(
            model=model, max_tokens=max_tokens, messages=[{"role": "user", "content": prompt}]
        )
        text = resp.choices[0].message.content or ""
    else:
        raise ValueError(f"Unknown LLM_PROVIDER: {provider}")

    return _parse(text)
