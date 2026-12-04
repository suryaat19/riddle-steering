import pytest
import yaml

from riddle_steering.config import Config, load_config


def test_defaults_are_consistent():
    cfg = Config()
    assert set(cfg.targets) <= set(cfg.labels)
    assert 0.0 in cfg.alphas
    assert cfg.tag == f"{cfg.language}_{cfg.reasoning_lang}"


def test_target_all_steers_every_label():
    assert Config(target="all").targets == list(Config().labels)
    assert Config(target="deduction").targets == ["deduction"]
    assert Config().for_target("backtracking").target == "backtracking"


def test_every_shipped_config_loads():
    from pathlib import Path
    configs = sorted(Path(__file__).resolve().parents[1].glob("configs/**/*.yaml"))
    assert configs
    for path in configs:
        load_config(path)


def test_rejects_unknown_language():
    with pytest.raises(ValueError):
        Config(language="klingon")


def test_rejects_target_outside_labels():
    with pytest.raises(ValueError):
        Config(target="not-a-label")


def test_rejects_alphas_without_control():
    with pytest.raises(ValueError):
        Config(alphas=[-1.0, 1.0])


def test_script_range_differs_per_language():
    assert Config(language="telugu").script_range != Config(language="hindi").script_range
    assert Config(language="tamil").family == "Dravidian"
    assert Config(language="hindi").family == "Indo-Aryan"


def test_cli_overrides_parse_yaml_types(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({"language": "tamil"}), encoding="utf-8")
    cfg = load_config(path, ["n_riddles=12", "alphas=[-1.0, 0.0, 1.0]", "temperature=0.3"])
    assert cfg.language == "tamil"
    assert cfg.n_riddles == 12
    assert cfg.alphas == [-1.0, 0.0, 1.0]
    assert cfg.temperature == 0.3


def test_unknown_key_is_rejected(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({"typo_key": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown config keys"):
        load_config(path)


def test_adding_a_label_is_the_only_change_needed():
    labels = dict(Config().labels)
    labels["language-switching"] = "The model shifts between languages mid-reasoning."
    cfg = Config(labels=labels, target="language-switching")
    assert "language-switching" in cfg.behaviors

    from riddle_steering.prompts import annotation_prompt_template
    template = annotation_prompt_template(cfg.labels)
    assert "language-switching" in template
    assert "6. language-switching" in template
