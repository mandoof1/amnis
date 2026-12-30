"""Optional language model, used only when ``AMNIS_LLM_URL`` is set.

Any OpenAI-compatible endpoint works; a local llama.cpp, Ollama, or vLLM keeps
everything on the machine. Amnis is fully functional without one — an LLM
improves fact extraction, themes, and wiki prose.
"""

from __future__ import annotations

import json
import logging
import re
import urllib.error
import urllib.request

from .config import config

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """The model could not be reached or did not answer usefully."""


class BadAnswer(LLMError):
    """The model answered, but not in a form that can be used."""


def available() -> bool:
    return bool(config.llm_url)


_OPENING = re.compile(r"[\[{]")


def complete(system: str, user: str) -> str:
    if not config.llm_url:
        raise LLMError("No language model configured (AMNIS_LLM_URL)")
    url = config.llm_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if config.llm_api_key:
        headers["Authorization"] = f"Bearer {config.llm_api_key.get_secret_value()}"
    # No max_tokens: reasoning models spend an unpredictable amount before they
    # answer, and a cap would cut them off mid-thought.
    payload = {
        "model": config.llm_model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=config.llm_timeout) as response:
            message = json.load(response)["choices"][0]["message"]
    except urllib.error.HTTPError as exc:
        # These are about the request, for instance a prompt that is too long;
        # the next one may well be answered.
        kind = BadAnswer if exc.code in (400, 413, 422) else LLMError
        raise kind(f"{url} answered {exc.code}: {exc.read(300).decode('utf-8', 'replace')}") from exc
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise LLMError(f"{url} failed: {exc}") from exc
    text = re.sub(r"(?s)<think>.*?</think>", "", message.get("content") or "").strip()
    if not text:
        raise BadAnswer("The model returned an empty answer")
    return text


def complete_json(system: str, user: str) -> list:
    """Like ``complete``, but returns every JSON array and object in the answer.

    Models wrap JSON in prose, put one object per line, or stop halfway through
    an array. Whatever is complete is found, in order; nested values stay inside
    the value they belong to.
    """
    text = complete(system, user)
    decoder = json.JSONDecoder()
    values, position = [], 0
    while match := _OPENING.search(text, position):
        try:
            value, position = decoder.raw_decode(text, match.start())
            values.append(value)
        except ValueError:
            position = match.end()
    if not values:
        raise BadAnswer(f"Expected JSON, got: {text[:200]!r}")
    return values
