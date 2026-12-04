"""Prompt construction. The annotation prompt is generated from the label dict."""
from __future__ import annotations

REASONING_HINTS = {
    "default": "",
    "native": " Think entirely in {display}. Write every step of your reasoning in {display}.",
    "english": " Think entirely in English. Write every step of your reasoning in English.",
}


def riddle_user_message(riddle: str, display: str, reasoning_lang: str = "default") -> str:
    hint = REASONING_HINTS[reasoning_lang].format(display=display)
    return (
        f"You are an expert in solving {display} riddles.\n\n"
        f"Riddle: {riddle}\n\n"
        f"Reason through it step by step.{hint} End your reply with the final answer on its "
        f"own last line in exactly this format:\nANSWER: <answer>"
    )


def self_eval_user_message(riddle: str, candidate: str) -> str:
    return (
        "You are an expert riddle analyst.\n"
        'Your task is to evaluate if the provided "Candidate Answer" is a good and correct '
        'solution for the given "Riddle".\n'
        'Your response MUST be a single word: either "Yes" or "No".\n'
        'Respond "Yes" if the candidate answer is a correct or a very plausible solution. '
        'Respond "No" if the candidate answer is incorrect, nonsensical, or a poor fit.\n\n'
        f"Riddle: {riddle}\n"
        f"Candidate Answer: {candidate}\n\n"
        "Your single-word (Yes or No):"
    )


def annotation_prompt_template(labels: dict[str, str]) -> str:
    """Build the annotator instruction from the label taxonomy.

    Adding one entry to ``labels`` is the only change needed to add a behaviour:
    it appears here, and :func:`parsing.parse_segments` accepts it via the same dict.
    """
    numbered = "\n".join(f"{i}. {name} -> {desc}" for i, (name, desc) in enumerate(labels.items()))
    return (
        "Please split the following reasoning chain of an LLM into annotated parts using labels "
        'and the following format ["label"]...["end-section"]. A sentence should be split into '
        "multiple parts if it incorporates multiple behaviours indicated by the labels.\n\n"
        f"Available labels:\n{numbered}\n\n"
        "The chain may be written in English, in an Indian language, or a mixture. Copy the text "
        "verbatim in its original script and language. Do not translate, correct, summarise or "
        "shorten any text.\n\n"
        "The reasoning chain to analyze: {chain}\n\n"
        "Answer only with the annotated text. Use only these labels: "
        f"{', '.join(labels)}. If there is a tail that has no annotation leave it out."
    )


def build_chat_prompt(tokenizer, user_message: str, open_think: bool = True) -> str:
    """Apply the chat template and, for R1 distills, open the reasoning block."""
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_message}], tokenize=False, add_generation_prompt=True
    )
    if open_think and not text.rstrip().endswith("<think>"):
        text = text + "<think>\n"
    return text


def build_self_eval_prompt(tokenizer, riddle: str, candidate: str) -> str:
    """Self-evaluation needs a verdict, not a chain, so the think block is closed at once."""
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": self_eval_user_message(riddle, candidate)}],
        tokenize=False, add_generation_prompt=True,
    )
    if not text.rstrip().endswith("<think>"):
        text = text + "<think>"
    return text + "\n</think>\n"
