import json

import pandas as pd
import pytest

from riddle_steering.data import (
    LANGUAGE_CODES,
    file_matches_language,
    load_riddles,
    parse_reconstructed,
    pick_columns,
    sample_split,
)


def make_pool(n_original=96, n_reconstructed=384):
    rows = [{"riddle": f"original riddle number {i}", "answer": f"a{i}", "source": "original"}
            for i in range(n_original)]
    rows += [{"riddle": f"variant riddle number {i}", "answer": f"b{i}",
              "source": "reconstructed"} for i in range(n_reconstructed)]
    return pd.DataFrame(rows)


def test_sample_split_sizes_and_ids():
    sel = sample_split(make_pool(), "telugu", n_riddles=240, n_heldout=60, seed=1337)
    assert len(sel) == 240
    assert sel["id"].is_unique
    assert sel["id"].iloc[0].startswith("telugu_")
    assert dict(sel["split"].value_counts()) == {"extract": 180, "heldout": 60}


def test_sample_split_keeps_every_original():
    sel = sample_split(make_pool(), "hindi", n_riddles=240, n_heldout=60, seed=1337)
    assert int((sel["source"] == "original").sum()) == 96


def test_heldout_contains_both_sources():
    sel = sample_split(make_pool(), "hindi", n_riddles=240, n_heldout=60, seed=1337)
    held = sel[sel["split"] == "heldout"]
    assert set(held["source"]) == {"original", "reconstructed"}


def test_sample_split_is_deterministic():
    a = sample_split(make_pool(), "tamil", 240, 60, seed=7)
    b = sample_split(make_pool(), "tamil", 240, 60, seed=7)
    assert a["riddle"].tolist() == b["riddle"].tolist()
    assert a["split"].tolist() == b["split"].tolist()


def test_sample_split_handles_small_pool():
    sel = sample_split(make_pool(10, 5), "hindi", n_riddles=240, n_heldout=60, seed=1337)
    assert len(sel) == 15


def test_file_matches_both_naming_conventions(tmp_path):
    assert file_matches_language(tmp_path / "te_96_riddles.tsv", "telugu")
    assert file_matches_language(tmp_path / "telugu_best_riddles.json", "telugu")
    assert not file_matches_language(tmp_path / "hi_96_riddles.tsv", "telugu")
    assert not file_matches_language(tmp_path / "hindi_best_riddles.json", "telugu")


def test_language_code_prefix_does_not_match_mid_name(tmp_path):
    assert not file_matches_language(tmp_path / "unrelated_te_file.tsv", "telugu")


def test_every_language_has_a_code():
    assert set(LANGUAGE_CODES) == {"bengali", "gujarati", "hindi", "kannada",
                                   "malayalam", "tamil", "telugu"}


def test_pick_columns_ignores_an_id_column_named_riddle():
    """The real TSVs have an identifier column called ml_riddle in every language."""
    df = pd.DataFrame({
        "ml_riddle": ["ml_1", "ml_2"],
        "originalriddle": ["a much longer actual riddle text here", "another long riddle text"],
        "originalriddleanswer": ["ans", "ans2"],
    })
    riddle, answer = pick_columns(df)
    assert riddle == "originalriddle"
    assert answer == "originalriddleanswer"


def test_pick_columns_falls_back_to_last_column_for_answer():
    df = pd.DataFrame({"q": ["a long riddle text goes here"], "sol": ["x"]})
    riddle, answer = pick_columns(df)
    assert riddle == "q" and answer == "sol"


def test_pick_columns_rejects_single_column():
    with pytest.raises(ValueError):
        pick_columns(pd.DataFrame({"only": ["x"]}))


def test_parse_reconstructed_handles_the_published_schema():
    obj = {"riddles": [
        {"original_riddle": "O1", "original_answer": "A1",
         "context_riddles": [{"new_riddle": "V1", "new_answer": "B1"},
                             {"new_riddle": "V2", "new_answer": "B2"}]},
        {"original_riddle": "O2", "original_answer": "A2",
         "context_riddles": [{"new_riddle": "V3", "new_answer": "B3"}]},
    ]}
    originals, variants = parse_reconstructed(obj)
    assert originals == [("O1", "A1"), ("O2", "A2")]
    assert variants == [("V1", "B1"), ("V2", "B2"), ("V3", "B3")]


def test_parse_reconstructed_tolerates_missing_variants():
    obj = {"riddles": [{"original_riddle": "O1", "original_answer": "A1"}]}
    originals, variants = parse_reconstructed(obj)
    assert originals == [("O1", "A1")] and variants == []


def test_parse_reconstructed_falls_back_on_unknown_schema():
    obj = {"items": [{"riddle": "R", "answer": "A"}]}
    originals, variants = parse_reconstructed(obj)
    assert originals == []
    assert ("R", "A") in variants


def _write_fake_repo(root, language="telugu", code="te", n_original=96, n_variants=4):
    tsv_dir = root / "data" / "96_riddles"
    json_dir = root / "data" / "context_reconstructed_riddles"
    sem_dir = root / "data" / "semantic_similar_riddles"
    for d in (tsv_dir, json_dir, sem_dir):
        d.mkdir(parents=True, exist_ok=True)

    rows = ["ml_riddle\toriginalriddle\toriginalriddleanswer"]
    entries = []
    for i in range(n_original):
        question = f"original riddle text number {i}"
        answer = f"answer {i}"
        rows.append(f"ml_{i}\t{question}\t{answer}")
        entries.append({
            "original_riddle": question, "original_answer": answer,
            "context_riddles": [{"new_riddle": f"variant {i} number {j}",
                                 "new_answer": f"variant answer {i} {j}"}
                                for j in range(n_variants)],
        })
    (tsv_dir / f"{code}_96_riddles.tsv").write_text("\n".join(rows), encoding="utf-8")
    (json_dir / f"{language}_best_riddles.json").write_text(
        json.dumps({"riddles": entries}), encoding="utf-8")
    (sem_dir / f"{code}_semantically_similar_exemplars.json").write_text(
        json.dumps({"riddles": [{"original_riddle": "SHOULD NOT LOAD",
                                 "original_answer": "x"}]}), encoding="utf-8")
    return root


def test_load_riddles_against_the_real_layout(tmp_path):
    root = _write_fake_repo(tmp_path / "repo")
    df = load_riddles(root, "telugu")
    counts = dict(df["source"].value_counts())
    assert counts["original"] == 96
    assert counts["reconstructed"] == 96 * 4
    assert not df["riddle"].duplicated().any()
    assert "SHOULD NOT LOAD" not in set(df["riddle"])


def test_load_riddles_prefers_the_original_tag_on_duplicates(tmp_path):
    root = _write_fake_repo(tmp_path / "repo")
    df = load_riddles(root, "telugu")
    first = df[df["riddle"] == "original riddle text number 0"]
    assert len(first) == 1
    assert first["source"].iloc[0] == "original"


def test_load_riddles_raises_a_helpful_error_when_absent(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(RuntimeError, match="no riddles found"):
        load_riddles(tmp_path / "empty", "telugu")


def test_load_riddles_skips_the_prompts_tree(tmp_path):
    root = _write_fake_repo(tmp_path / "repo")
    prompts = root / "prompts" / "telugu"
    prompts.mkdir(parents=True)
    (prompts / "telugu_prompt.json").write_text(
        json.dumps({"riddles": [{"original_riddle": "PROMPT LEAK",
                                 "original_answer": "x"}]}), encoding="utf-8")
    df = load_riddles(root, "telugu")
    assert "PROMPT LEAK" not in set(df["riddle"])
