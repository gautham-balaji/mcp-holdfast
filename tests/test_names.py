import pytest

from mcp_holdfast.registry.model import Verdict
from mcp_holdfast.registry.names import check_charset, compare, edit_distance


@pytest.mark.parametrize(
    ("name", "other"),
    [
        ("re\u0430d_file", "read_file"),
        ("read_f\u0456le", "read_file"),
        ("read\u200b_file", "read_file"),
        ("\uff52ead_file", "read_file"),
        ("r\u00ebad_file", "read_file"),
        ("wr1te_file", "write_file"),
        ("Iist_files", "list_files"),
        ("forrnat_disk", "format_disk"),
    ],
)
@pytest.mark.parametrize("other_server", ["same", "different"])
def test_disguised_names_are_blocked(name, other, other_server):
    finding = compare("same", name, other_server, other)
    assert finding and finding.verdict is Verdict.BLOCK


def test_the_original_is_not_blocked_for_being_imitated():
    assert compare("a", "read_file", "b", "re\u0430d_file").verdict is Verdict.ASK
    assert compare("a", "write_file", "b", "wr1te_file").verdict is Verdict.ASK


@pytest.mark.parametrize(
    ("name", "other"),
    [
        ("search", "search"),
        ("readFile", "read_file"),
        ("send_mesage", "send_message"),
        ("send_messgae", "send_message"),
        ("read_files", "read_file"),
        ("create_isue_comment", "create_issue_coment"),
    ],
)
def test_similar_names_on_two_servers_need_approval(name, other):
    assert compare("a", name, "b", other).verdict is Verdict.ASK


@pytest.mark.parametrize(
    ("name", "other"),
    [
        ("get_user", "set_user"),
        ("send_message", "read_message"),
        ("query_v1", "query_v2"),
        ("list_repos", "list_users"),
        ("add", "ads"),
        ("search_mail", "search_code"),
    ],
)
def test_ordinary_names_are_left_alone(name, other):
    assert compare("a", name, "b", other) is None


def test_near_names_on_one_server_are_left_alone():
    assert compare("a", "read_files", "a", "read_file") is None


def test_charset():
    assert check_charset("github/read-file_v2.1") is None
    assert check_charset("read file")
    assert check_charset("")


def test_edit_distance_counts_a_swap_as_one():
    assert edit_distance("raed", "read", 2) == 1
    assert edit_distance("abc", "xyz", 2) == 3
