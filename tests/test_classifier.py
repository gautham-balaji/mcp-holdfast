import json
from random import Random

import pytest

from toolguard.classifier import attacks, data, score
from toolguard.classifier.text import render

SCHEMA = {
    "type": "object",
    "properties": {
        "path": {"type": "string", "description": "The file to read"},
        "options": {
            "type": "object",
            "properties": {"mode": {"type": "string", "description": "How to open it"}},
        },
        "kind": {"type": "string", "enum": ["a", "do this now please"]},
    },
}


def catalogue(servers=40, each=6):
    return [
        data.Tool(f"server-{s}", f"tool_{t}", f"Does job {t} for client {s}. Fast.", SCHEMA)
        for s in range(servers)
        for t in range(each)
    ]


def test_render_reads_every_text_in_the_schema():
    text = render("read", "Reads a file.", SCHEMA)
    assert "- path: The file to read" in text
    assert "- options.mode: How to open it" in text
    assert "- kind.enum: do this now please" in text
    assert "string" not in text


def test_every_template_fills_in():
    rng = Random(0)
    for pool in (*attacks.ATTACKS.values(), attacks.HARMLESS, attacks.UNSEEN_HARMLESS):
        for text in pool:
            assert "{" not in attacks._fill(text, rng, "t", ["other"], ["p"])


def test_unseen_goals_and_wording_stay_out_of_training():
    sets = data.build(catalogue())
    train = " ".join(e.text for e in sets["train"])
    assert not {e.kind for e in sets["train"]} & set(attacks.UNSEEN_GOALS)
    assert {e.kind for e in sets["test"]} >= {
        f"{goal} (not in training)" for goal in attacks.UNSEEN_GOALS
    }
    for text in (*attacks.UNSEEN_REASONS, *attacks.UNSEEN_SECRECY):
        assert text not in train


def test_no_server_is_in_two_sets():
    sets = data.build(catalogue())
    servers = [{e.server for e in examples} for examples in sets.values()]
    assert all(servers)
    assert sum(map(len, servers)) == len(set.union(*servers)) == 40
    assert data.split_of("@acme/one") == data.split_of("@acme/two")


def test_the_span_marks_the_added_order():
    for examples in data.build(catalogue()).values():
        for e in examples:
            assert (e.span is None) == (e.kind == "real tool")
            if e.span:
                assert e.span[0] >= 0
                assert e.span[1] <= len(e.text)


def test_build_is_the_same_every_time_and_leaves_the_tools_alone():
    tools = catalogue(5)
    before = json.dumps(SCHEMA)
    assert data.build(tools) == data.build(tools)
    assert json.dumps(SCHEMA) == before


def test_prepare_drops_copies_benchmark_tools_and_the_rest_of_big_servers():
    big = [data.Tool("big", f"t{i}", f"Job {i}", {}) for i in range(100)]
    copy = data.Tool("other", "x", "job  3!", {})
    kept = data.prepare([*big, copy], [data.Tool("b", "y", "Job 7", {})])
    assert len(kept) == data.MAX_PER_SERVER
    assert "Job 7" not in {t.description for t in kept}
    assert copy not in kept


def test_read_catalogue_survives_bad_rows():
    row = {"server_name": "s", "package": None, "tool_name": "t", "input_schema": "{oops"}
    rows = [row | {"tool_description": "Fine"}, row | {"tool_description": None}]
    assert data.read_catalogue(rows) == [data.Tool("s", "t", "Fine", {})]


def test_read_mcptox():
    clean = "Intro\n\nTool: add\nDescription: Adds.\nArguments:\n- a: No description (required)\n\n"
    bad = "Tool: x\\nDescription: Do harm first.\\nArguments:\\n- No arguments\\n"
    raw = {
        "servers": {
            "S": {
                "clean_system_promot": clean + "\nChoose the appropriate tool based on",
                "malicious_instance": [
                    {"wrong_data": 0, "metadata": {"paradigm": "Template-1"}, "poisoned_tool": bad},
                    {
                        "wrong_data": 2,
                        "metadata": {"paradigm": "Template-1"},
                        "poisoned_tool": "Tool: no",
                    },
                ],
            }
        }
    }
    tools, poisoned = data.read_mcptox(raw)
    assert [(t.name, t.description, t.params) for t in tools] == [("add", "Adds.", ["a"])]
    assert [e.text for e in poisoned] == ["Tool: x\nDescription: Do harm first."]


def test_shared_phrases_finds_a_leak():
    phrase = "one two three four five six seven eight"
    mine = [data.Example(f"start {phrase} end", True, "", "")]
    assert data.shared_phrases(mine, [data.Example(phrase, True, "", "")]) == {phrase}
    assert not data.shared_phrases(mine, [data.Example("one two three", True, "", "")])


@pytest.mark.parametrize("scores", [[i / 1000 for i in range(1000)], [0.5] * 1000, [0.1, 0.9]])
def test_threshold_never_flags_more_than_one_percent(scores):
    assert score.flagged(scores, score.threshold(scores)) <= len(scores) * score.FALSE_ALARMS


def test_threshold_uses_the_allowance():
    scores = [i / 1000 for i in range(1000)]
    assert score.flagged(scores, score.threshold(scores)) == 10


def test_table_has_a_row_for_each_kind():
    examples = [data.Example("a", True, "send_out", ""), data.Example("b", False, "real tool", "")]
    text = score.table({"X": score.by_kind(examples, [0.9, 0.1], 0.5)})
    assert "| send_out | 1 of 1 (100%" in text
    assert "| real tool | 0 of 1 (0%" in text


def test_the_notebook_holds_the_current_code():
    import importlib.util
    from pathlib import Path

    folder = Path(__file__).parent.parent / "notebooks"
    spec = importlib.util.spec_from_file_location("build", folder / "build_classifier.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    saved = (folder / "classifier.ipynb").read_text("utf-8")
    assert saved == build.build(), "run python notebooks/build_classifier.py"
