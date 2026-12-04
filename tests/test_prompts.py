from riddle_steering.config import DEFAULT_LABELS
from riddle_steering.prompts import (
    annotation_prompt_template,
    riddle_user_message,
    self_eval_user_message,
)


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return f"<|user|>{messages[0]['content']}<|assistant|>"


def test_riddle_prompt_demands_a_parseable_answer():
    msg = riddle_user_message("కథ", "Telugu")
    assert "ANSWER: <answer>" in msg
    assert "Telugu" in msg


def test_native_hint_names_the_language_twice():
    msg = riddle_user_message("కథ", "Telugu", "native")
    assert msg.count("Telugu") >= 3
    assert "Think entirely in Telugu" in msg


def test_default_variant_adds_no_hint():
    assert "Think entirely" not in riddle_user_message("q", "Tamil", "default")


def test_english_variant_forces_english():
    assert "Think entirely in English" in riddle_user_message("q", "Tamil", "english")


def test_annotation_template_lists_every_label_and_numbers_them():
    template = annotation_prompt_template(DEFAULT_LABELS)
    for i, name in enumerate(DEFAULT_LABELS):
        assert f"{i}. {name}" in template
    assert "{chain}" in template
    assert "Do not translate" in template


def test_annotation_template_grows_with_the_taxonomy():
    labels = dict(DEFAULT_LABELS)
    labels["cultural-knowledge"] = "The model recalls a culture-specific referent."
    template = annotation_prompt_template(labels)
    assert "6. cultural-knowledge" in template
    assert template.rstrip().count("cultural-knowledge") >= 2


def test_self_eval_prompt_asks_for_one_word():
    msg = self_eval_user_message("riddle text", "candidate")
    assert "single word" in msg
    assert "riddle text" in msg and "candidate" in msg


def test_build_chat_prompt_opens_the_think_block():
    from riddle_steering.prompts import build_chat_prompt
    out = build_chat_prompt(FakeTokenizer(), "hello")
    assert out.endswith("<think>\n")


def test_build_self_eval_prompt_closes_the_think_block():
    from riddle_steering.prompts import build_self_eval_prompt
    out = build_self_eval_prompt(FakeTokenizer(), "riddle", "answer")
    assert out.rstrip().endswith("</think>")
