"""Load the Riddle of Reflection dataset and build the sample split.

The upstream layout, confirmed against the published repo:

    data/96_riddles/<code>_96_riddles.tsv          96 traditional riddles per language
    data/context_reconstructed_riddles/<name>_best_riddles.json
    data/semantic_similar_riddles/...              exemplars for their few-shot setting

Three things make loading fiddly, and each is handled explicitly below rather than
by a generic guess:

* The TSVs are named by ISO code (``te_96_riddles.tsv``), the JSONs by language
  name (``telugu_best_riddles.json``), so both spellings have to be matched.
* The TSV's first column is an identifier that happens to contain the word
  "riddle" (``ml_riddle``, with the same ``ml_`` prefix in every language's file),
  so columns are chosen by content length rather than by name alone.
* The JSON nests four reconstructed variants under each original, and repeats the
  original inside it. Originals come from the TSV, variants from the JSON, so the
  repeated copy is not counted twice.

A correct load yields 96 originals and up to 384 reconstructed per language.
"""
from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

TABLE_SUFFIXES = {".tsv", ".csv"}

LANGUAGE_CODES: dict[str, str] = {
    "bengali": "bn",
    "gujarati": "gu",
    "hindi": "hi",
    "kannada": "kn",
    "malayalam": "ml",
    "tamil": "ta",
    "telugu": "te",
}

EXPECTED_ORIGINALS = 96


def ensure_dataset(data_dir: str | Path, repo_url: str) -> Path:
    """Clone the dataset repo once. Returns the checkout path."""
    target = Path(data_dir) / "Riddle_of_reflection_paper"
    if target.exists():
        LOGGER.info("dataset already present at %s", target)
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.info("cloning %s", repo_url)
    subprocess.run(["git", "clone", "--depth", "1", repo_url, str(target)], check=True)
    return target


def file_matches_language(path: Path, language: str) -> bool:
    """Match both naming conventions: ``telugu_best_riddles`` and ``te_96_riddles``."""
    name = path.name.lower()
    if language in name:
        return True
    code = LANGUAGE_CODES.get(language)
    return bool(code) and name.startswith(f"{code}_")


def _read_table(path: Path) -> pd.DataFrame | None:
    for sep in ("\t", ","):
        try:
            df = pd.read_csv(path, sep=sep, dtype=str).dropna(how="all")
        except Exception:
            continue
        if df.shape[1] >= 2:
            return df
    return None


def pick_columns(df: pd.DataFrame) -> tuple[str, str]:
    """Choose the riddle and answer columns.

    The answer column is found by name. The riddle column is then the remaining
    column with the longest mean content, which avoids picking an identifier
    column that merely has "riddle" in its name.
    """
    cols = list(df.columns)
    lowered = {c: str(c).lower() for c in cols}

    answer = next((c for c in cols if "answer" in lowered[c]), None)
    if answer is None:
        answer = cols[-1]

    candidates = [c for c in cols if c != answer]
    if not candidates:
        raise ValueError(f"table needs at least two columns, got {cols}")

    def mean_length(col: str) -> float:
        series = df[col].dropna().astype(str)
        return float(series.str.len().mean()) if len(series) else 0.0

    named = [c for c in candidates if "riddle" in lowered[c] or "question" in lowered[c]]
    pool = named or candidates
    riddle = max(pool, key=mean_length)
    return riddle, answer


def _walk_json(obj: Any, out: list[tuple[str, str]]) -> None:
    """Fallback: collect any riddle/answer pair at any depth, for unexpected schemas."""
    if isinstance(obj, dict):
        keys = {str(k).lower(): k for k in obj}
        rk = next((keys[k] for k in keys if "riddle" in k or "question" in k), None)
        ak = next((keys[k] for k in keys if "answer" in k or k == "ans"), None)
        if rk and ak and isinstance(obj[rk], str) and isinstance(obj[ak], str):
            out.append((obj[rk].strip(), obj[ak].strip()))
        for value in obj.values():
            _walk_json(value, out)
    elif isinstance(obj, list):
        for value in obj:
            _walk_json(value, out)


def parse_reconstructed(obj: Any) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Split the context-reconstructed JSON into (originals, reconstructed).

    Handles the published schema directly and falls back to a generic walk if the
    expected keys are absent, so an upstream change degrades rather than crashes.
    """
    originals: list[tuple[str, str]] = []
    variants: list[tuple[str, str]] = []

    entries = obj.get("riddles") if isinstance(obj, dict) else obj
    if isinstance(entries, list) and entries and isinstance(entries[0], dict) \
            and "original_riddle" in entries[0]:
        for entry in entries:
            orig_q = str(entry.get("original_riddle", "")).strip()
            orig_a = str(entry.get("original_answer", "")).strip()
            if orig_q and orig_a:
                originals.append((orig_q, orig_a))
            for variant in entry.get("context_riddles", []) or []:
                new_q = str(variant.get("new_riddle", "")).strip()
                new_a = str(variant.get("new_answer", "")).strip()
                if new_q and new_a:
                    variants.append((new_q, new_a))
        return originals, variants

    LOGGER.warning("unexpected reconstructed-riddle schema; falling back to a generic walk")
    found: list[tuple[str, str]] = []
    _walk_json(obj, found)
    return [], found


def load_riddles(repo_path: str | Path, language: str) -> pd.DataFrame:
    """Return every riddle for one language, tagged original or reconstructed."""
    repo_path = Path(repo_path)
    rows: list[dict[str, str]] = []
    seen_files: list[str] = []

    for path in sorted(repo_path.rglob("*")):
        if not path.is_file() or not file_matches_language(path, language):
            continue
        if "semantic" in str(path).lower() or "prompts" in path.parts:
            continue

        if path.suffix.lower() in TABLE_SUFFIXES:
            df = _read_table(path)
            if df is None:
                LOGGER.warning("could not read %s", path)
                continue
            riddle_col, answer_col = pick_columns(df)
            LOGGER.debug("%s -> riddle=%r answer=%r", path.name, riddle_col, answer_col)
            for _, row in df.iterrows():
                question, answer = row[riddle_col], row[answer_col]
                if isinstance(question, str) and isinstance(answer, str):
                    rows.append({"riddle": question.strip(), "answer": answer.strip(),
                                 "source": "original"})
            seen_files.append(path.name)

        elif path.suffix.lower() == ".json":
            try:
                obj = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                LOGGER.warning("could not parse %s", path)
                continue
            embedded, variants = parse_reconstructed(obj)
            rows.extend({"riddle": q, "answer": a, "source": "original"}
                        for q, a in embedded)
            rows.extend({"riddle": q, "answer": a, "source": "reconstructed"}
                        for q, a in variants)
            seen_files.append(path.name)

    if not rows:
        raise RuntimeError(
            f"no riddles found for {language} under {repo_path}. Expected files named "
            f"{LANGUAGE_CODES.get(language, '??')}_96_riddles.tsv and "
            f"{language}_best_riddles.json")

    df = pd.DataFrame(rows)
    df = df[(df["riddle"].str.len() > 5) & (df["answer"].str.len() > 0)]

    # Originals are listed in both the TSV and inside the JSON; keep one copy, and
    # prefer the "original" tag when the same text appears under both sources.
    df["_rank"] = (df["source"] == "original").astype(int)
    df = (df.sort_values("_rank", ascending=False)
            .drop_duplicates(subset=["riddle"], keep="first")
            .drop(columns="_rank")
            .reset_index(drop=True))

    counts = dict(df["source"].value_counts())
    LOGGER.info("%s: %d riddles %s from %s", language, len(df), counts, seen_files)

    n_original = int((df["source"] == "original").sum())
    if n_original != EXPECTED_ORIGINALS:
        LOGGER.warning("expected %d original riddles for %s but found %d — check the "
                       "dataset layout", EXPECTED_ORIGINALS, language, n_original)
    if not (df["source"] == "reconstructed").any():
        LOGGER.warning("no reconstructed variants loaded for %s; the contamination-"
                       "controlled half of the benchmark is missing", language)
    return df


def sample_split(df: pd.DataFrame, language: str, n_riddles: int, n_heldout: int,
                 seed: int) -> pd.DataFrame:
    """Keep every original, top up with reconstructed, then hold out a stratified slice.

    Originals are public and may be contaminated; reconstructed variants were
    generated and curated after mid-2025. Both appear in the held-out set so the
    steering evaluation is not run only on the contaminated half.
    """
    originals = df[df["source"] == "original"].sample(frac=1.0, random_state=seed)
    reconstructed = df[df["source"] == "reconstructed"].sample(frac=1.0, random_state=seed)
    selected = pd.concat([originals.head(n_riddles),
                          reconstructed.head(max(0, n_riddles - len(originals)))])
    selected = selected.head(n_riddles).reset_index(drop=True)
    selected["id"] = [f"{language}_{i:04d}" for i in range(len(selected))]

    held: list[str] = []
    for _, group in selected.groupby("source"):
        k = int(round(n_heldout * len(group) / len(selected)))
        held += list(group.sample(n=min(k, len(group)), random_state=seed)["id"])
    selected["split"] = np.where(selected["id"].isin(held), "heldout", "extract")
    return selected
