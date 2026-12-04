"""Configuration: YAML file, overridden by CLI ``--set key=value`` pairs."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

# display name, language family, script name, and the Unicode block used to tell
# native-script characters from Latin ones when measuring how the model reasons.
LANGUAGES: dict[str, dict[str, Any]] = {
    "bengali":   {"display": "Bengali",   "family": "Indo-Aryan",
                  "script": "Bengali",    "range": (0x980, 0x9FF)},
    "gujarati":  {"display": "Gujarati",  "family": "Indo-Aryan",
                  "script": "Gujarati",   "range": (0xA80, 0xAFF)},
    "hindi":     {"display": "Hindi",     "family": "Indo-Aryan",
                  "script": "Devanagari", "range": (0x900, 0x97F)},
    "kannada":   {"display": "Kannada",   "family": "Dravidian",
                  "script": "Kannada",    "range": (0xC80, 0xCFF)},
    "malayalam": {"display": "Malayalam", "family": "Dravidian",
                  "script": "Malayalam",  "range": (0xD00, 0xD7F)},
    "tamil":     {"display": "Tamil",     "family": "Dravidian",
                  "script": "Tamil",      "range": (0xB80, 0xBFF)},
    "telugu":    {"display": "Telugu",    "family": "Dravidian",
                  "script": "Telugu",     "range": (0xC00, 0xC7F)},
}

DEFAULT_LABELS: dict[str, str] = {
    "initializing": "The model is rephrasing the given task and states initial thoughts.",
    "deduction": "The model is performing a deduction step based on its current approach and assumptions.",
    "adding-knowledge": "The model is enriching the current approach with recalled facts.",
    "example-testing": "The model generates examples to test its current approach.",
    "uncertainty-estimation": "The model is stating its own uncertainty.",
    "backtracking": "The model decides to change its approach.",
}


BACKENDS = {"auto", "cuda", "tpu", "cpu"}
QUANTIZATIONS = {"none", "4bit", "8bit", "auto"}


@dataclass
class Config:
    language: str = "telugu"
    reasoning_lang: str = "default"

    model_id: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
    backend: str = "auto"            # auto | cuda | tpu | cpu
    dtype: str = "auto"              # auto | float16 | bfloat16 | float32
    quantization: str = "none"       # none | 4bit | 8bit | auto (CUDA only)
    attn_implementation: str = "sdpa"
    device_map: str = "auto"
    trust_remote_code: bool = True
    tpu_pad_multiple: int = 128      # TPU: prompts are padded to a multiple of this so XLA
                                     # compiles a handful of shapes, not one per prompt

    seed: int = 1337
    n_riddles: int = 240
    n_heldout: int = 60
    n_samples: int = 1

    max_model_len: int = 4096
    max_new_tokens: int = 2048
    gen_batch_size: int = 4
    temperature: float = 0.6
    top_p: float = 0.95

    target: str = "all"         # one label, or "all" to steer every label in turn
    labels: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_LABELS))
    min_chains_for_vector: int = 20
    early_layer_skip: float = 0.25

    patch_n: int = 20
    patch_window: int = 512

    alphas: list[float] = field(default_factory=lambda: [-1.5, -0.75, 0.0, 0.75, 1.5])
    n_steer: int = 60
    max_new_tokens_steer: int = 1280
    steer_batch_size: int = 4

    # The annotator runs locally, exactly like the reasoning model. "openrouter" is kept
    # as an opt-in alternative for machines with internet but without the memory.
    annot_backend: str = "local"      # local | openrouter
    annot_model: str = "google/gemma-4-31b-it"
    annot_quantization: str = "auto"  # none | 4bit | 8bit | auto: 4bit only if it will not fit
    annot_batch_size: int = 2
    annot_repeat_temperature: float = 0.5   # local only: the repeat pass must sample to measure noise
    annot_fallback_model: str = "google/gemma-4-26b-it:free"   # openrouter only
    annot_rpm: int = 15                                         # openrouter only
    annot_concurrency: int = 3
    annot_max_chars: int = 9000
    annot_max_tokens: int = 4000
    annot_retries: int = 4
    n_repeat_annotations: int = 25
    n_spotcheck: int = 40

    data_dir: str = "data"
    out_dir: str = "runs"
    repo_url: str = "https://github.com/ltrc/Riddle_of_reflection_paper"

    gate_well_formed: float = 0.80
    gate_prevalence: float = 0.30
    gate_split_half: float = 0.60
    gate_min_delta: float = 0.03
    gate_max_p: float = 0.05
    gate_max_rep_increase: float = 0.15
    gate_max_length_drop: float = 0.50

    def __post_init__(self) -> None:
        if self.language not in LANGUAGES:
            raise ValueError(f"language must be one of {sorted(LANGUAGES)}")
        if self.reasoning_lang not in {"default", "native", "english"}:
            raise ValueError("reasoning_lang must be default, native or english")
        if self.backend not in BACKENDS:
            raise ValueError(f"backend must be one of {sorted(BACKENDS)}")
        if self.dtype not in {"auto", "float16", "bfloat16", "float32"}:
            raise ValueError("dtype must be auto, float16, bfloat16 or float32")
        for name in ("quantization", "annot_quantization"):
            if getattr(self, name) not in QUANTIZATIONS:
                raise ValueError(f"{name} must be one of {sorted(QUANTIZATIONS)}")
        if self.annot_backend not in {"local", "openrouter"}:
            raise ValueError("annot_backend must be local or openrouter")
        if self.target != "all" and self.target not in self.labels:
            raise ValueError(f"target {self.target!r} is neither 'all' nor in labels "
                             f"{sorted(self.labels)}")
        if 0.0 not in self.alphas:
            raise ValueError("alphas must include 0.0 — it is the control condition")

    @property
    def tag(self) -> str:
        return f"{self.language}_{self.reasoning_lang}"

    @property
    def display(self) -> str:
        return LANGUAGES[self.language]["display"]

    @property
    def script_range(self) -> tuple[int, int]:
        return LANGUAGES[self.language]["range"]

    @property
    def family(self) -> str:
        return LANGUAGES[self.language]["family"]

    @property
    def behaviors(self) -> list[str]:
        return list(self.labels)

    @property
    def targets(self) -> list[str]:
        """Behaviours to steer: every label when ``target`` is "all"."""
        return self.behaviors if self.target == "all" else [self.target]

    def for_target(self, target: str) -> "Config":
        """A copy pinned to one behaviour, for code that handles a single target."""
        return dataclasses.replace(self, target=target)

    @property
    def run_dir(self) -> Path:
        return Path(self.out_dir) / self.tag

    def path(self, name: str) -> Path:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        return self.run_dir / name

    def target_path(self, target: str, name: str) -> Path:
        """Per-behaviour outputs live in ``<run_dir>/targets/<behaviour>/``."""
        directory = self.run_dir / "targets" / target
        directory.mkdir(parents=True, exist_ok=True)
        return directory / name

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _coerce(value: str) -> Any:
    try:
        return yaml.safe_load(value)
    except yaml.YAMLError:
        return value


def load_config(path: str | Path | list[str | Path] | None = None,
                overrides: list[str] | None = None) -> Config:
    """Merge one or more YAML files (later ones win), then ``--set`` overrides.

    Several files are how a hardware profile (``configs/kaggle/tpu_v5e8.yaml``) is laid
    over a language config without either knowing about the other.
    """
    raw: dict[str, Any] = {}
    paths = [] if path is None else path if isinstance(path, list) else [path]
    for item in paths:
        loaded = yaml.safe_load(Path(item).read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"{item} must contain a YAML mapping")
        raw.update(loaded)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got {item!r}")
        key, value = item.split("=", 1)
        raw[key.strip()] = _coerce(value.strip())

    known = {f.name for f in fields(Config)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    return Config(**raw)


def add_config_args(parser) -> None:
    parser.add_argument("--config", type=str, action="append", default=None,
                        help="path to a YAML config file; repeat to layer files, later ones win")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="KEY=VALUE", help="override a config key; repeatable")
    parser.add_argument("--log-level", type=str, default="INFO")
