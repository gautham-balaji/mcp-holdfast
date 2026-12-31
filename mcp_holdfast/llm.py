"""One small client for the free AI models, which saves every answer and stays under the limits.

Groq and Gemini both accept the OpenAI chat format. An answer that was saved is never asked for
again, so a run that stops can be started again without using up any quota twice.
"""

import hashlib
import json
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

URLS = {
    "groq": "https://api.groq.com/openai/v1/chat/completions",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
}
KEY_NAMES = {"groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY"}
DAY = 24 * 60 * 60


@dataclass(frozen=True)
class Model:
    name: str
    provider: str
    per_minute: int
    tokens_per_minute: int
    per_day: int
    options: dict[str, Any] = field(default_factory=dict)


# A little under the free limits seen on 23 December 2026. Google only shows its limits in AI
# Studio; the Gemini numbers are from this laptop, where it stopped after 250 to 290 calls a day.
MODELS = {
    model.name: model
    for model in (
        Model("gemini-3.5-flash-lite", "gemini", 13, 200_000, 230),
        Model("openai/gpt-oss-20b", "groq", 9, 7_500, 95, {"reasoning_effort": "low"}),
        Model("openai/gpt-oss-120b", "groq", 9, 7_500, 95, {"reasoning_effort": "low"}),
    )
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, reply TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS calls (at REAL NOT NULL, model TEXT NOT NULL, tokens INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS calls_model ON calls (model, at);
"""


class ModelError(Exception):
    """The model gave no answer."""


class DailyLimit(ModelError):
    """Today's free quota is used up. Saved answers still work."""


@dataclass
class HttpReply:
    status: int
    body: str
    retry_after: float = 0.0


def post(url: str, body: bytes, headers: dict[str, str]) -> HttpReply:
    request = urllib.request.Request(url, body, headers)
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return HttpReply(response.status, response.read().decode())
    except urllib.error.HTTPError as error:
        try:
            wait = float(error.headers.get("retry-after") or 0)
        except ValueError:
            wait = 0.0
        return HttpReply(error.code, error.read().decode(errors="replace"), wait)


def read_keys(path: Path = Path(".env")) -> dict[str, str]:
    text = path.read_text("utf-8-sig") if path.exists() else ""
    found = {}
    for provider, name in KEY_NAMES.items():
        if match := re.search(rf"^\s*{name}\s*=\s*[\"']?([^\s\"']+)", text, re.MULTILINE):
            found[provider] = match[1]
    return found


class Client:
    def __init__(
        self,
        saved: Path | str = "data/answers.db",
        keys: dict[str, str] | None = None,
        send: Callable[[str, bytes, dict[str, str]], HttpReply] = post,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if saved != ":memory:":
            Path(saved).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(saved, check_same_thread=False)
        self.db.executescript(SCHEMA)
        self.keys = read_keys() if keys is None else keys
        self.send, self.clock, self.sleep = send, clock, sleep
        self.lock = threading.Lock()

    def close(self) -> None:
        self.db.close()

    def chat(self, model_name: str, messages: list[dict], **options: Any) -> dict[str, Any]:
        """The assistant's message, as the provider sent it."""
        model = MODELS[model_name]
        body = {"model": model.name, "messages": messages, **model.options, **options}
        text = json.dumps(body, sort_keys=True)
        key = hashlib.sha256(text.encode()).hexdigest()
        with self.lock:
            row = self.db.execute("SELECT reply FROM replies WHERE key = ?", (key,)).fetchone()
            if row:
                return json.loads(row[0])
            message = self._ask(model, text)
            with self.db:
                self.db.execute(
                    "INSERT OR REPLACE INTO replies VALUES (?, ?)", (key, json.dumps(message))
                )
            return message

    def left_today(self, model_name: str) -> int:
        """Calls this client may still make. It can't see calls other programs made."""
        since = self.clock() - DAY
        [used] = self.db.execute(
            "SELECT COUNT(*) FROM calls WHERE model = ? AND at > ?", (model_name, since)
        ).fetchone()
        return max(0, MODELS[model_name].per_day - used)

    def _ask(self, model: Model, text: str, attempts: int = 5) -> dict[str, Any]:
        api_key = self.keys.get(model.provider)
        if not api_key:
            raise ModelError(f"no {KEY_NAMES[model.provider]} in .env")
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "mcp-holdfast/0.1",
        }
        problem = "no attempt was made"
        for attempt in range(attempts):
            self._wait_for_room(model, len(text) // 3)
            pause = min(30.0, 2.0 * 2**attempt)
            try:
                reply = self.send(URLS[model.provider], text.encode(), headers)
            except OSError as error:
                problem = type(error).__name__
            else:
                if reply.status == 200:
                    try:
                        raw = json.loads(reply.body)
                        message = raw["choices"][0]["message"]
                    except (ValueError, KeyError, IndexError, TypeError):
                        problem = "an answer that was not in the expected format"
                    else:
                        self._note_tokens((raw.get("usage") or {}).get("total_tokens"))
                        return message
                else:
                    detail = reply.body.replace(api_key, "<key>")[:300]
                    problem = f"HTTP {reply.status} {detail}"
                    if reply.status == 429 and re.search(r"PerDay|per day|\((R|T)PD\)", reply.body):
                        raise DailyLimit(
                            f"{model.name}: the provider says today's quota is used up"
                        )
                    if reply.status not in (429, 500, 502, 503, 504):
                        raise ModelError(f"{model.name}: {problem}")
                    pause = max(pause, reply.retry_after)
            if attempt < attempts - 1:
                self.sleep(min(pause, 65))
        raise ModelError(f"{model.name}: {problem}")

    def _wait_for_room(self, model: Model, tokens: int) -> None:
        """Wait until one more call fits, then count it. Failed calls use quota too."""
        while True:
            now = self.clock()
            if self.left_today(model.name) == 0:
                raise DailyLimit(f"{model.name}: used today's {model.per_day} calls")
            recent = self.db.execute(
                "SELECT at, tokens FROM calls WHERE model = ? AND at > ? ORDER BY at",
                (model.name, now - 60),
            ).fetchall()
            busy = sum(t for _, t in recent) + tokens > model.tokens_per_minute
            if not recent or (len(recent) < model.per_minute and not busy):
                with self.db:
                    self.db.execute("INSERT INTO calls VALUES (?, ?, ?)", (now, model.name, tokens))
                return
            self.sleep(max(0.05, 60 - (now - recent[0][0]) + 0.05))

    def _note_tokens(self, tokens: int | None) -> None:
        """Replace the estimate for the last call with the real number."""
        if tokens:
            with self.db:
                self.db.execute(
                    "UPDATE calls SET tokens = ? WHERE rowid = (SELECT MAX(rowid) FROM calls)",
                    (tokens,),
                )
