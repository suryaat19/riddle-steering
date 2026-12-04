
from riddle_steering.io_utils import (
    JsonlAppender,
    done_keys,
    read_json,
    read_jsonl,
    write_json,
    write_jsonl,
)


def test_jsonl_roundtrip_preserves_unicode(tmp_path):
    path = tmp_path / "a.jsonl"
    rows = [{"id": "1", "text": "దీపం"}, {"id": "2", "text": "नक्शा"}]
    write_jsonl(path, rows)
    assert list(read_jsonl(path)) == rows


def test_read_jsonl_skips_malformed_lines(tmp_path):
    path = tmp_path / "b.jsonl"
    path.write_text('{"id": 1}\nnot json\n{"id": 2}\n', encoding="utf-8")
    assert [r["id"] for r in read_jsonl(path)] == [1, 2]


def test_read_jsonl_on_missing_file_is_empty(tmp_path):
    assert list(read_jsonl(tmp_path / "nope.jsonl")) == []


def test_appender_flushes_each_row(tmp_path):
    path = tmp_path / "c.jsonl"
    with JsonlAppender(path) as sink:
        sink.write({"id": "x"})
        assert path.read_text(encoding="utf-8").count("\n") == 1
        sink.write({"id": "y"})
    assert len(list(read_jsonl(path))) == 2


def test_appender_adds_to_existing_file(tmp_path):
    path = tmp_path / "d.jsonl"
    write_jsonl(path, [{"id": "a"}])
    with JsonlAppender(path) as sink:
        sink.write({"id": "b"})
    assert [r["id"] for r in read_jsonl(path)] == ["a", "b"]


def test_done_keys_supports_resume(tmp_path):
    path = tmp_path / "e.jsonl"
    write_jsonl(path, [{"cid": "a", "alpha": 0.0}, {"cid": "b", "alpha": 1.0}])
    keys = done_keys(path, lambda r: (r["cid"], r["alpha"]))
    assert keys == {("a", 0.0), ("b", 1.0)}


def test_done_keys_ignores_rows_missing_the_key(tmp_path):
    path = tmp_path / "f.jsonl"
    write_jsonl(path, [{"cid": "a"}, {"other": 1}])
    assert done_keys(path, lambda r: r["cid"]) == {"a"}


def test_json_roundtrip(tmp_path):
    path = tmp_path / "g" / "h.json"
    write_json(path, {"telugu": "దీపం"})
    assert read_json(path) == {"telugu": "దీపం"}
