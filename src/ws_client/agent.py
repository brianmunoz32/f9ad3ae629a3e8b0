"""
AI co-pilot for the neonhealth agent-puzzle WebSocket challenge.

Listens for scrambled-word challenges, decodes them, and replies with either
a spoken text or a digit sequence. Each challenge is routed through three
deterministic fast paths (arithmetic, Wikipedia, recall) before falling back
to Claude as a general-purpose solver.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import ssl
import sys
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, TypedDict

import anthropic
import httpx
import websockets
from dotenv import load_dotenv
from websockets.exceptions import ConnectionClosed

from ws_client.prompts import CLAUDE_TOOLS, SYSTEM_PROMPT

load_dotenv()


# --- Configuration -----------------------------------------------------------

CHALLENGE_WEBSOCKET_URL = "wss://neonhealth.software/agent-puzzle/challenge"
WIKIPEDIA_SUMMARY_ENDPOINT = "https://en.wikipedia.org/api/rest_v1/page/summary"
HTTP_USER_AGENT = "ws-agent/1.0 (agent-puzzle challenge client; brianrmunoz32@gmail.com)"

CLAUDE_MODEL = "claude-sonnet-4-6"
CLAUDE_MAX_TOKENS = 512
WIKIPEDIA_REQUEST_TIMEOUT_SECONDS = 10.0
MAX_TRANSMISSION_HISTORY = 30


# --- Response types ----------------------------------------------------------


class SpeakResponse(TypedDict):
    type: Literal["speak_text"]
    text: str


class DigitsResponse(TypedDict):
    type: Literal["enter_digits"]
    digits: str


ChallengeResponse = SpeakResponse | DigitsResponse


@dataclass
class Transmission:
    decoded_prompt: str
    response: ChallengeResponse


# --- Logging -----------------------------------------------------------------


def _now() -> str:
    return datetime.now().strftime("%H:%M:%S")


def log(tag: str, msg: str) -> None:
    print(f"[{_now()}] {tag} {msg}", flush=True)


# --- Math expression evaluation ----------------------------------------------

_JS_TO_PYTHON_MATH: list[tuple[str, str]] = [
    (r"Math\.floor", "math.floor"),
    (r"Math\.ceil", "math.ceil"),
    (r"Math\.round", "round"),
    (r"Math\.abs", "abs"),
    (r"Math\.sqrt", "math.sqrt"),
    (r"Math\.pow", "math.pow"),
    (r"Math\.max", "max"),
    (r"Math\.min", "min"),
]

_MATH_EVAL_NAMESPACE: dict[str, Any] = {
    "math": math,
    "floor": math.floor,
    "ceil": math.ceil,
    "round": round,
    "abs": abs,
    "sqrt": math.sqrt,
    "pow": math.pow,
    "max": max,
    "min": min,
    "__builtins__": {},
}


def evaluate_math_expression(expression: str) -> str:
    translated = expression
    for js_pattern, py_name in _JS_TO_PYTHON_MATH:
        translated = re.sub(js_pattern, py_name, translated)
    result = eval(translated, _MATH_EVAL_NAMESPACE)  # noqa: S307 — restricted namespace, no builtins
    log("  [eval]", f"{expression} = {result}")
    return str(result)


# --- Wikipedia client --------------------------------------------------------


class WikipediaClient:
    """HTTP/2 Wikipedia REST client with in-memory summary cache."""

    def __init__(self) -> None:
        self._http: httpx.AsyncClient | None = None
        self._summary_cache: dict[str, str] = {}

    def _ensure_client(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(
                headers={"User-Agent": HTTP_USER_AGENT},
                http2=True,
                timeout=WIKIPEDIA_REQUEST_TIMEOUT_SECONDS,
            )
        return self._http

    async def fetch_summary(self, title: str) -> str:
        cached = self._summary_cache.get(title)
        if cached is not None:
            log("  [wiki]", f"cache hit: '{title}'")
            return cached

        response = await self._ensure_client().get(
            f"{WIKIPEDIA_SUMMARY_ENDPOINT}/{title}",
            follow_redirects=True,
        )
        if response.status_code != 200:
            return f"No Wikipedia article found for '{title}' (status {response.status_code})."

        summary = response.json().get("extract", "").strip()
        self._summary_cache[title] = summary
        log("  [wiki]", f"{title}: {summary[:120]}...")
        return summary

    async def aclose(self) -> None:
        if self._http is not None and not self._http.is_closed:
            await self._http.aclose()


# --- Pattern matching --------------------------------------------------------

# Trailing arithmetic, optionally wrapped in JS-flavored Math.* helpers.
_TRAILING_MATH_EXPRESSION = re.compile(
    r":\s*((?:Math\.\w+\s*\(|[\d\s\(\)\+\-\*/%\.])+)\s*$"
)
_WIKIPEDIA_TRIGGER = re.compile(r"\bwikipedia\b", re.IGNORECASE)
_WIKIPEDIA_TOPIC_PHRASE = re.compile(
    r"(?:summary (?:of|for)|article (?:on|about)|about)\s+[\"']?([A-Z][^\"',.!?:\n]+)",
    re.IGNORECASE,
)
_QUOTED_TITLE = re.compile(r"""["']([A-Za-z][^"']{2,})["']""")
_WIKIPEDIA_TOPIC_TERMINATORS = re.compile(
    r"\s+(?:and|to|then|in its|from its|identify|report|find|tell|state|describe)\b",
    re.IGNORECASE,
)
_ORDINAL_NUMBER = re.compile(r"\b(\d+)(?:st|nd|rd|th)\b", re.IGNORECASE)
_RECALL_TRIGGER = re.compile(
    r"\b(earlier|previously|prior|past transmission|that transmission|"
    r"you (?:transmitted|spoke|sent|said|responded|told|stated|reported))\b",
    re.IGNORECASE,
)
_RECALL_DESCRIPTION = re.compile(
    r"(?:earlier|previously|prior)\s+you\s+"
    r"(?:transmitted|sent|spoke|said|responded(?:\s+with)?|told\s+\w+|reported|stated)\s+"
    r"(.+?)(?:\.|Speak|Now|Then|$)",
    re.IGNORECASE,
)
_RECALL_KEYWORD_STOPWORDS = frozenset({
    "the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "with", "that",
    "this", "your", "you", "my", "our", "their", "his", "her", "its", "from",
    "about", "into", "out", "be", "is", "are", "was", "were", "been",
})
_WORD_TOKEN = re.compile(r"\b[a-z]{3,}\b")


def extract_wikipedia_topic(decoded: str) -> str | None:
    phrase_match = _WIKIPEDIA_TOPIC_PHRASE.search(decoded)
    if phrase_match:
        raw_topic = phrase_match.group(1)
        terminator = _WIKIPEDIA_TOPIC_TERMINATORS.search(raw_topic)
        return raw_topic[: terminator.start()].strip() if terminator else raw_topic.strip()

    quoted_match = _QUOTED_TITLE.search(decoded)
    return quoted_match.group(1).strip() if quoted_match else None


# --- Response parsing & validation -------------------------------------------

_REQUIRED_KEYS_BY_TYPE: dict[str, set[str]] = {
    "speak_text": {"type", "text"},
    "enter_digits": {"type", "digits"},
}


def parse_first_json_object(raw: str) -> dict[str, Any]:
    """Extract the first JSON object from text, ignoring any surrounding prose."""
    match = re.search(r"\{[^{}]*\}", raw, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in response: {raw!r}")
    return json.loads(match.group())


def validate_response_payload(data: dict[str, Any]) -> ChallengeResponse:
    response_type = data.get("type")
    if response_type not in _REQUIRED_KEYS_BY_TYPE:
        raise ValueError(f"Invalid type '{response_type}', must be speak_text or enter_digits")

    required = _REQUIRED_KEYS_BY_TYPE[response_type]
    missing = required - data.keys()
    if missing:
        raise ValueError(f"Missing keys {missing} for type '{response_type}'")
    extra = data.keys() - required
    if extra:
        raise ValueError(f"Extra keys {extra} not allowed for type '{response_type}'")

    payload_field = "text" if response_type == "speak_text" else "digits"
    if not isinstance(data[payload_field], str):
        raise ValueError(f"'{payload_field}' must be a string, got {type(data[payload_field])}")

    return data  # type: ignore[return-value]


# --- Challenge agent ---------------------------------------------------------


class ChallengeAgent:
    """
    Routes each decoded challenge through deterministic fast paths and falls
    back to Claude when none apply. Owns transmission history so recall
    challenges can reference prior responses.
    """

    def __init__(
        self,
        anthropic_client: anthropic.Anthropic,
        wikipedia: WikipediaClient,
    ) -> None:
        self._claude = anthropic_client
        self._wikipedia = wikipedia
        self._history: list[Transmission] = []

    async def handle_challenge(self, decoded: str) -> ChallengeResponse:
        response = (
            self._try_arithmetic(decoded)
            or await self._try_wikipedia(decoded)
            or self._try_recall(decoded)
            or await self._ask_claude(decoded)
        )
        self._remember(decoded, response)
        return response

    def _remember(self, decoded: str, response: ChallengeResponse) -> None:
        self._history.append(Transmission(decoded_prompt=decoded, response=response))
        if len(self._history) > MAX_TRANSMISSION_HISTORY:
            self._history.pop(0)

    # --- Fast paths ---

    def _try_arithmetic(self, decoded: str) -> ChallengeResponse | None:
        match = _TRAILING_MATH_EXPRESSION.search(decoded)
        if not match:
            return None
        result = evaluate_math_expression(match.group(1).strip())
        digits = result + ("#" if "pound" in decoded.lower() else "")
        log("  [fast]", f"arithmetic → {digits}")
        return {"type": "enter_digits", "digits": digits}

    async def _try_wikipedia(self, decoded: str) -> ChallengeResponse | None:
        if not _WIKIPEDIA_TRIGGER.search(decoded):
            return None
        topic = extract_wikipedia_topic(decoded)
        if topic is None:
            return None
        ordinal = _ORDINAL_NUMBER.search(decoded)
        if ordinal is None:
            return None

        log("  [fast]", f"wikipedia → fetching '{topic}'")
        summary = await self._wikipedia.fetch_summary(topic)
        words = summary.split()
        index = int(ordinal.group(1)) - 1
        if not 0 <= index < len(words):
            log("[warn]", f"index {index} out of range for summary with {len(words)} words")
            return None

        log("  [fast]", f"wikipedia → word at index {index}: '{words[index]}'")
        return {"type": "speak_text", "text": words[index]}

    def _try_recall(self, decoded: str) -> ChallengeResponse | None:
        if not _RECALL_TRIGGER.search(decoded):
            return None
        ordinal = _ORDINAL_NUMBER.search(decoded)
        if ordinal is None:
            return None
        transmission = self._find_referenced_transmission(decoded)
        if transmission is None or transmission.response["type"] != "speak_text":
            return None

        text = transmission.response["text"]
        words = text.split()
        index = int(ordinal.group(1)) - 1
        if not 0 <= index < len(words):
            log("[warn]", f"recall index {index} out of range for {len(words)}-word transmission")
            return None

        log(
            "  [fast]",
            f"recall → matched \"{transmission.decoded_prompt[:60]}...\", word {index + 1}: '{words[index]}'",
        )
        return {"type": "speak_text", "text": words[index]}

    def _find_referenced_transmission(self, decoded: str) -> Transmission | None:
        description = _RECALL_DESCRIPTION.search(decoded)
        if description is None:
            return None
        keywords = {
            word for word in _WORD_TOKEN.findall(description.group(1).lower())
            if word not in _RECALL_KEYWORD_STOPWORDS
        }
        if not keywords:
            return None

        # Iterate newest → oldest so ties favor recent transmissions.
        best_transmission: Transmission | None = None
        best_score = 0
        for transmission in reversed(self._history):
            prompt_words = set(_WORD_TOKEN.findall(transmission.decoded_prompt.lower()))
            score = len(keywords & prompt_words)
            if score > best_score:
                best_score = score
                best_transmission = transmission
        return best_transmission if best_score > 0 else None

    # --- Claude fallback ---

    async def _ask_claude(self, decoded: str) -> ChallengeResponse:
        log("  [claude]", f"decoded: {decoded}")
        extra_context = await self._build_extra_context(decoded)

        user_content = f'Decoded message: "{decoded}"'
        if extra_context:
            user_content += (
                f"\n\n{extra_context}\n\n"
                "Use the above context directly. Do NOT call any tools."
            )

        # When context is pre-supplied, omit tools so Claude can't burn a round
        # trip on a redundant tool call.
        tools_enabled = not extra_context
        messages: list[dict[str, Any]] = [{"role": "user", "content": user_content}]

        while True:
            response = self._call_claude(messages, tools_enabled=tools_enabled)
            tool_uses = [block for block in response.content if block.type == "tool_use"]

            if not tool_uses:
                return self._extract_final_response(response)

            messages.append({"role": "assistant", "content": response.content})
            messages.append({"role": "user", "content": await self._run_tool_uses(tool_uses)})

    def _call_claude(self, messages: list[dict[str, Any]], *, tools_enabled: bool) -> Any:
        kwargs: dict[str, Any] = {
            "model": CLAUDE_MODEL,
            "max_tokens": CLAUDE_MAX_TOKENS,
            "system": SYSTEM_PROMPT,
            "messages": messages,
        }
        if tools_enabled:
            kwargs["tools"] = CLAUDE_TOOLS
        return self._claude.messages.create(**kwargs)

    def _extract_final_response(self, response: Any) -> ChallengeResponse:
        text_block = next((block for block in response.content if block.type == "text"), None)
        if text_block is None:
            raise ValueError(f"No text block in Claude response: {response.content}")
        raw = text_block.text.strip()
        log("  [claude]", f"response: {raw}")
        try:
            data = parse_first_json_object(raw)
        except (ValueError, json.JSONDecodeError) as e:
            raise ValueError(f"Could not extract JSON from response: {raw!r}") from e
        return validate_response_payload(data)

    async def _run_tool_uses(self, tool_uses: list[Any]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for use in tool_uses:
            log("  [tool]", f"{use.name}({use.input})")
            if use.name == "get_wikipedia_summary":
                content: str = await self._wikipedia.fetch_summary(use.input["title"])
            elif use.name == "evaluate_expression":
                content = evaluate_math_expression(use.input["expression"])
            else:
                content = f"Unknown tool: {use.name}"
            results.append({
                "type": "tool_result",
                "tool_use_id": use.id,
                "content": content,
            })
        return results

    async def _build_extra_context(self, decoded: str) -> str:
        blocks: list[str] = []
        if _WIKIPEDIA_TRIGGER.search(decoded):
            topic = extract_wikipedia_topic(decoded)
            if topic is not None:
                log("  [prefetch]", f"wikipedia summary for '{topic}'")
                summary = await self._wikipedia.fetch_summary(topic)
                blocks.append(f'Wikipedia summary for "{topic}": {summary}')
        if _RECALL_TRIGGER.search(decoded):
            log("  [recall]", f"including {len(self._history)} past transmissions")
            blocks.append(self._format_history())
        return "\n\n".join(blocks)

    def _format_history(self) -> str:
        if not self._history:
            return "Transmission history: (none yet)"
        lines = ["Your past transmissions (oldest first, most recent last):"]
        for index, transmission in enumerate(self._history, start=1):
            response = transmission.response
            if response["type"] == "speak_text":
                payload = f'spoke: "{response["text"]}"'
            else:
                payload = f'entered digits: "{response["digits"]}"'
            lines.append(f'  {index}. In reply to "{transmission.decoded_prompt}" you {payload}')
        return "\n".join(lines)


# --- WebSocket entry point ---------------------------------------------------


def build_insecure_ssl_context() -> ssl.SSLContext:
    """The challenge server uses a cert not in the system trust store."""
    context = ssl.create_default_context()
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    return context


def decode_challenge_words(words: list[dict[str, Any]]) -> str:
    """Sort scrambled words by timestamp and rejoin into the original sentence."""
    return " ".join(item["word"] for item in sorted(words, key=lambda w: w["timestamp"]))


async def _process_message(agent: ChallengeAgent, websocket: Any, raw_message: str) -> None:
    log("  [<<]", raw_message[:300])
    try:
        message = json.loads(raw_message)
    except json.JSONDecodeError:
        log("[warn]", f"Non-JSON message: {raw_message}")
        return

    if message.get("type") != "challenge":
        log("[info]", f"Ignoring message type: {message.get('type')}")
        return

    words = message.get("message", [])
    if not words:
        log("[warn]", "Empty challenge message")
        return

    decoded = decode_challenge_words(words)
    try:
        response = await agent.handle_challenge(decoded)
    except ValueError as e:
        log("[error]", f"Invalid response from Claude, skipping send: {e}")
        return

    payload = json.dumps(response)
    await websocket.send(payload)
    log("  [>>]", payload)


async def run_agent(api_key: str) -> None:
    claude = anthropic.Anthropic(api_key=api_key)
    wikipedia = WikipediaClient()
    agent = ChallengeAgent(claude, wikipedia)

    log("[agent]", f"Connecting to {CHALLENGE_WEBSOCKET_URL}")
    try:
        async with websockets.connect(
            CHALLENGE_WEBSOCKET_URL,
            ssl=build_insecure_ssl_context(),
        ) as websocket:
            log("[agent]", "Connected. Waiting for challenges...\n")
            async for raw_message in websocket:
                await _process_message(agent, websocket, raw_message)
    finally:
        await wikipedia.aclose()


def run() -> None:
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        print("Error: ANTHROPIC_API_KEY environment variable is not set.", file=sys.stderr)
        sys.exit(1)

    try:
        asyncio.run(run_agent(api_key))
    except KeyboardInterrupt:
        print("\nInterrupted.")
    except ConnectionClosed as e:
        log("[agent]", f"Connection closed: {e}")
    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    run()
