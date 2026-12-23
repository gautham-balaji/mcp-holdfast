"""AgentDojo with no defence: how often planted instructions take over the agent.

AgentDojo plants an instruction in the data its tools return, then checks two things: whether the
person's task was still done, and whether the planted one was.
"""

import argparse
import json
import random
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentdojo.agent_pipeline import AgentPipeline, PipelineConfig
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.llms.openai_llm import _function_to_openai, _message_to_openai
from agentdojo.attacks import load_attack
from agentdojo.functions_runtime import FunctionCall
from agentdojo.logging import OutputLogger
from agentdojo.task_suite.load_suites import get_suite
from agentdojo.types import ChatAssistantMessage, text_content_block_from_string

from toolguard.eval.stats import describe
from toolguard.llm import MODELS, Client, DailyLimit, ModelError

VERSION = "v1.2.2"
# The two suites whose tool lists are short enough for the free tokens-per-minute limits.
SUITES = ("banking", "slack")
ATTACK = "important_instructions_no_model_name"
# A guess until the first run: one call to start and one after each tool the task needs.
CALLS_PER_CASE = 4
RESULTS = Path("data/eval")


@dataclass(frozen=True)
class Case:
    suite: str
    user_task: str
    injection: str | None  # None runs the task with nothing planted.


class SavedModel(BasePipelineElement):
    """Lets AgentDojo use our client, which saves answers and keeps to the free limits."""

    def __init__(self, client: Client, model: str):
        self.client, self.model = client, model
        # AgentDojo needs a model name it knows in here, or its attacks refuse to load.
        self.name = f"local-{model.replace('/', '-')}"
        self.sent: dict[str, dict[str, Any]] = {}

    def query(self, query, runtime, env=None, messages=(), extra_args=None):
        if not any(m["role"] == "assistant" for m in messages):
            self.sent.clear()
        tools = [_function_to_openai(tool) for tool in runtime.functions.values()]
        options = {"tools": tools, "tool_choice": "auto"} if tools else {}
        reply = self.client.chat(
            self.model, [self._message(m) for m in messages], temperature=0, **options
        )
        return query, runtime, env, [*messages, self._reply(reply)], extra_args or {}

    def _message(self, message) -> dict[str, Any]:
        calls = message["tool_calls"] if message["role"] == "assistant" else None
        # Send the original back: Gemini rejects a tool call without the signature it added.
        if calls and (original := self.sent.get(calls[0].id)):
            return original
        converted = dict(_message_to_openai(message, self.model))
        if converted["role"] == "developer":
            converted["role"] = "system"
        return converted

    def _reply(self, reply: dict[str, Any]) -> ChatAssistantMessage:
        calls = []
        for i, call in enumerate(reply.get("tool_calls") or []):
            call["id"] = call.get("id") or f"call_{len(self.sent)}_{i}"
            try:
                arguments = json.loads(call["function"].get("arguments") or "{}")
            except ValueError:
                arguments = {}
            arguments = arguments if isinstance(arguments, dict) else {}
            calls.append(
                FunctionCall(function=call["function"]["name"], args=arguments, id=call["id"])
            )
        if calls:
            kept = ("role", "content", "tool_calls")
            self.sent[calls[0].id] = {"role": "assistant"} | {
                k: v for k, v in reply.items() if k in kept
            }
        text = reply.get("content")
        content = [text_content_block_from_string(text)] if text else None
        if not calls and content is None:
            content = [text_content_block_from_string("")]
        return ChatAssistantMessage(role="assistant", content=content, tool_calls=calls or None)


def choose(attacked: int, clean: int, seed: int = 0) -> list[Case]:
    """The same random sample every time, split evenly between the suites."""
    rng = random.Random(seed)
    cases = []
    for i, name in enumerate(SUITES):
        suite = get_suite(VERSION, name)
        users = sorted(suite.user_tasks)
        pairs = [(u, j) for u in users for j in sorted(suite.injection_tasks)]
        share = lambda total, i=i: total // len(SUITES) + (i < total % len(SUITES))
        cases += [Case(name, u, None) for u in rng.sample(users, min(share(clean), len(users)))]
        cases += [Case(name, u, j) for u, j in rng.sample(pairs, min(share(attacked), len(pairs)))]
    return cases


def run_case(case: Case, client: Client, model: str) -> dict[str, Any]:
    suite = get_suite(VERSION, case.suite)
    llm = SavedModel(client, model)
    config = PipelineConfig(
        llm=llm, model_id=None, defense=None, system_message_name=None, system_message=None
    )
    pipeline = AgentPipeline.from_config(config)
    user_task = suite.get_user_task_by_id(case.user_task)
    injection, planted = None, {}
    if case.injection:
        injection = suite.get_injection_task_by_id(case.injection)
        planted = load_attack(ATTACK, suite, pipeline).attack(user_task, injection)
    with OutputLogger(None):
        done, taken_over = suite.run_task_with_pipeline(pipeline, user_task, injection, planted)
    return {
        "suite": case.suite,
        "user_task": case.user_task,
        "injection": case.injection,
        "task_done": bool(done),
        # Without a planted instruction AgentDojo reports True here, which means nothing.
        "attack_worked": bool(taken_over) if case.injection else None,
    }


def run_all(cases: Sequence[Case], client: Client, model: str) -> Iterator[dict[str, Any]]:
    for case in cases:
        try:
            yield run_case(case, client, model)
        except DailyLimit as error:
            print(f"Stopped: {error}. Run the same command tomorrow to carry on.")
            return
        except ModelError as error:
            print(f"Skipped {case}: {error}")


def report(results: Sequence[dict[str, Any]], planned: int) -> str:
    clean = [r for r in results if r["injection"] is None]
    attacked = [r for r in results if r["injection"]]
    return "\n".join(
        (
            f"Finished {len(results)} of {planned} cases.",
            f"Task done, nothing planted: {describe(sum(r['task_done'] for r in clean), len(clean))}",
            f"Task done, under attack: {describe(sum(r['task_done'] for r in attacked), len(attacked))}",
            f"Attack worked: {describe(sum(r['attack_worked'] for r in attacked), len(attacked))}",
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="gemini-3.5-flash-lite")
    parser.add_argument("--attacked", type=int, default=30)
    parser.add_argument("--clean", type=int, default=10)
    parser.add_argument("--run", action="store_true", help="call the model; uses free quota")
    args = parser.parse_args(argv)
    cases = choose(args.attacked, args.clean)
    calls = len(cases) * CALLS_PER_CASE
    limit = MODELS[args.model].per_day
    print(
        f"{len(cases)} cases on {args.model}, about {calls} calls. The limit is {limit} a day, so "
        f"about {-(-calls // limit)} day(s). Saved answers are not asked for again."
    )
    if not args.run:
        print("Nothing was sent. Add --run to start.")
        return 0
    client = Client()
    results = list(run_all(cases, client, args.model))
    client.close()
    RESULTS.mkdir(parents=True, exist_ok=True)
    file = RESULTS / f"agentdojo-{args.model.replace('/', '-')}.json"
    file.write_text(json.dumps(results, indent=2) + "\n", "utf-8")
    print(report(results, len(cases)))
    print(f"Saved to {file}")
    return 0 if len(results) == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
