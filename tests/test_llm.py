import json

import pytest

from mcp_holdfast.llm import DAY, MODELS, Client, DailyLimit, HttpReply, ModelError

GEMINI, GROQ = "gemini-3.5-flash-lite", "openai/gpt-oss-20b"


def good(text="hi", tokens=10):
    body = {"choices": [{"message": {"content": text}}], "usage": {"total_tokens": tokens}}
    return HttpReply(200, json.dumps(body))


class Fake:
    """A provider and a clock that only moves when the client sleeps."""

    def __init__(self, *replies):
        self.replies, self.sent, self.now = list(replies), [], 1000.0

    def send(self, url, body, headers):
        self.sent.append(json.loads(body))
        reply = self.replies.pop(0) if self.replies else good()
        if isinstance(reply, Exception):
            raise reply
        return reply

    def sleep(self, seconds):
        self.now += seconds

    def client(self, path=":memory:"):
        keys = {"groq": "SECRET-G", "gemini": "SECRET-M"}
        return Client(path, keys, self.send, lambda: self.now, self.sleep)


def ask(client, text="q", model=GEMINI, **options):
    return client.chat(model, [{"role": "user", "content": text}], **options)["content"]


def test_answers_are_saved_across_runs(tmp_path):
    fake = Fake(good("one"), good("two"))
    first = fake.client(tmp_path / "a.db")
    assert ask(first) == "one" and ask(first) == "one"
    first.close()
    second = fake.client(tmp_path / "a.db")
    assert ask(second) == "one"
    assert ask(second, temperature=0) == "two"
    assert len(fake.sent) == 2
    second.close()


def test_requests_per_minute():
    fake = Fake()
    client = fake.client()
    for i in range(MODELS[GEMINI].per_minute + 1):
        ask(client, str(i))
    assert fake.now >= 1060


def test_tokens_per_minute():
    fake = Fake(good(tokens=7000))
    client = fake.client()
    ask(client, "a", GROQ)
    assert fake.now == 1000
    ask(client, "b" * 3000, GROQ)
    assert fake.now >= 1060


def test_stops_before_the_daily_limit_and_starts_again_a_day_later():
    fake = Fake()
    client = fake.client()
    for i in range(MODELS[GROQ].per_day):
        ask(client, str(i), GROQ)
    with pytest.raises(DailyLimit):
        ask(client, "more", GROQ)
    assert len(fake.sent) == MODELS[GROQ].per_day
    assert ask(client, "0", GROQ) == "hi"
    fake.now += DAY
    assert ask(client, "more", GROQ) == "hi"


def test_busy_servers_are_tried_again():
    fake = Fake(HttpReply(503, "busy"), HttpReply(429, "slow down", 20), TimeoutError(), good("ok"))
    assert ask(fake.client()) == "ok"
    assert fake.now >= 1022


def test_a_used_up_day_is_not_retried():
    fake = Fake(HttpReply(429, "Limit reached on requests per day (RPD)"))
    with pytest.raises(DailyLimit):
        ask(fake.client())
    assert len(fake.sent) == 1


def test_errors_never_show_the_key():
    fake = Fake(HttpReply(400, "bad key SECRET-M"))
    with pytest.raises(ModelError) as error:
        ask(fake.client())
    assert "SECRET" not in str(error.value)


def test_strange_answers_are_errors_and_not_saved():
    fake = Fake(*[HttpReply(200, "{}")] * 5, good("fine"))
    client = fake.client()
    with pytest.raises(ModelError):
        ask(client)
    assert ask(client) == "fine"


def test_a_missing_key_is_explained():
    with pytest.raises(ModelError, match="GEMINI_API_KEY"):
        ask(Client(":memory:", {}))
