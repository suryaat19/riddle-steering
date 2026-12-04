from riddle_steering.parsing import (
    behaviour_fraction,
    char_label_map,
    normalise_answer,
    parse_generation,
    parse_segments,
    repetition_rate,
    score_answer,
    script_ratios,
    segment_coverage,
)

TELUGU = (0xC00, 0xC7F)
DEVANAGARI = (0x900, 0x97F)


def test_normalise_strips_danda_and_case():
    assert normalise_answer("नक्शा।") == normalise_answer("नक्शा")
    assert normalise_answer("  Map. ") == "map"
    assert normalise_answer("A  B") == "a b"


def test_score_answer_strict_and_lenient():
    assert score_answer("नक्शा", "नक्शा।") == (1, 1)
    assert score_answer("तस्वीर", "एक तस्वीर") == (0, 1)
    assert score_answer("कण", "विजय") == (0, 0)
    assert score_answer("map", "") == (0, 0)


def test_single_character_gold_does_not_match_everything():
    strict, lenient = score_answer("a", "zzz")
    assert (strict, lenient) == (0, 0)


def test_script_ratios_are_exact_for_distinct_blocks():
    latin, native, other = script_ratios("abc", TELUGU)
    assert (latin, native, other) == (1.0, 0.0, 0.0)
    latin, native, _ = script_ratios("దీపం", TELUGU)
    assert native == 1.0 and latin == 0.0
    latin, native, _ = script_ratios("దీపం", DEVANAGARI)
    assert native == 0.0


def test_english_internal_flag():
    mostly_english = "The riddle says " + "word " * 20 + "దీపం"
    parsed = parse_generation(mostly_english + "</think>\nANSWER: x", TELUGU)
    assert parsed["english_internal"] is True


def test_parse_generation_closed_and_open():
    good = parse_generation("thinking</think>\nANSWER: దీపం", TELUGU)
    assert good["closed"] and good["has_answer"] and good["pred"] == "దీపం"

    truncated = parse_generation("still reasoning with no end", TELUGU)
    assert not truncated["closed"] and not truncated["has_answer"]

    no_answer = parse_generation("thinking</think>\nI think it is a lamp.", TELUGU)
    assert no_answer["closed"] and not no_answer["has_answer"]


def test_answer_takes_only_the_first_line():
    parsed = parse_generation("x</think>\nANSWER: lamp\nextra commentary", TELUGU)
    assert parsed["pred"] == "lamp"


def test_repetition_rate_detects_loops():
    assert repetition_rate("a b c d e f g h") == 0.0
    assert repetition_rate("the same phrase again and again forever " * 10) > 0.8


def test_parse_segments_accepts_valid_rejects_invented():
    text = ('["initializing"]Start.["end-section"]'
            '["backtracking"]Try again.["end-section"]'
            '["invented"]nope["end-section"]')
    segments, rejected = parse_segments(text, {"initializing", "backtracking"})
    assert [s[0] for s in segments] == ["initializing", "backtracking"]
    assert rejected == ["invented"]


def test_parse_segments_tolerates_whitespace_in_label():
    segments, _ = parse_segments('[" backtracking "]x.["end-section"]', {"backtracking"})
    assert segments == [["backtracking", "x."]]


def test_parse_segments_drops_empty_bodies():
    segments, _ = parse_segments('["deduction"]   ["end-section"]', {"deduction"})
    assert segments == []


def test_adding_a_label_changes_what_parses():
    text = '["language-switching"]mixed text["end-section"]'
    without, rejected = parse_segments(text, {"deduction"})
    assert without == [] and rejected == ["language-switching"]
    with_label, rejected2 = parse_segments(text, {"deduction", "language-switching"})
    assert with_label == [["language-switching", "mixed text"]] and rejected2 == []


def test_behaviour_fraction_is_character_weighted():
    segments = [["deduction", "abcdefghij"], ["backtracking", "klmno"], ["initializing", "pq"]]
    assert abs(behaviour_fraction(segments, "backtracking") - 5 / 17) < 1e-9
    assert behaviour_fraction(segments, "missing") == 0.0


def test_behaviour_fraction_on_empty_segments():
    assert behaviour_fraction([], "deduction") == 0.0


def test_segment_coverage_is_capped_at_one():
    assert segment_coverage([["deduction", "abcd"]], "abcd") == 1.0
    assert segment_coverage([["deduction", "abcd"]], "abcdefgh") == 0.5


def test_char_label_map_marks_the_right_spans():
    chain = "Start. Try again."
    mapped = char_label_map([["initializing", "Start."], ["backtracking", "Try again."]], chain)
    assert mapped[0] == "initializing"
    assert mapped[-1] == "backtracking"
    assert sum(1 for x in mapped if x is None) == 1
