from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from logclf.config import PlatformConfig
from logclf.config.schemas import TrainingConfig
from logclf.core.labels import TRAINING_LABELS, Label
from training.generate_dataset import (
    GeneratedDataset,
    generate_dataset,
    read_split,
    save_dataset,
    split_families,
)
from training.templates import UNKNOWN_SOURCES, families_by_label


def _training(**overrides: object) -> TrainingConfig:
    values: dict[str, object] = {
        "seed": 11,
        "samples_per_label": 60,
        "other_samples": 40,
        "unknown_source_ratio": 0.2,
        "test_template_fraction": 0.25,
    }
    values.update(overrides)
    return TrainingConfig.model_validate(values)


@pytest.fixture
def dataset(platform_config: PlatformConfig) -> GeneratedDataset:
    return generate_dataset(_training(), platform_config.sources, platform_config.regex)


def test_generation_is_deterministic(platform_config: PlatformConfig) -> None:
    first = generate_dataset(_training(), platform_config.sources)
    second = generate_dataset(_training(), platform_config.sources)
    pd.testing.assert_frame_equal(first.frame, second.frame)


def test_different_seeds_give_different_data(platform_config: PlatformConfig) -> None:
    first = generate_dataset(_training(seed=1), platform_config.sources)
    second = generate_dataset(_training(seed=2), platform_config.sources)
    assert not first.frame["message"].equals(second.frame["message"])


def test_classes_are_balanced(dataset: GeneratedDataset) -> None:
    counts = dataset.frame["label"].value_counts()
    for label in TRAINING_LABELS:
        expected = 40 if label is Label.OTHER else 60
        assert counts[label.value] == expected


def test_split_is_by_family_with_no_leakage(dataset: GeneratedDataset) -> None:
    train_families = set(dataset.train["family"])
    test_families = set(dataset.test["family"])
    assert train_families.isdisjoint(test_families)
    assert set(dataset.train["template_id"]).isdisjoint(set(dataset.test["template_id"]))
    assert dataset.stats["cross_split_message_overlap"] == 0


def test_every_label_appears_in_both_splits(dataset: GeneratedDataset) -> None:
    for label in TRAINING_LABELS:
        assert (dataset.train["label"] == label.value).any(), label
        assert (dataset.test["label"] == label.value).any(), label


def test_split_families_respects_fraction_and_keeps_training_data() -> None:
    import random

    grouped = families_by_label()
    for fraction in (0.01, 0.25, 0.99):
        assignment = split_families(grouped, fraction, random.Random(0))
        for families in grouped.values():
            splits = [assignment[f.family_id] for f in families]
            assert "train" in splits
            assert "test" in splits


def test_unknown_sources_ratio(dataset: GeneratedDataset) -> None:
    unknown = dataset.frame[dataset.frame["unknown_source"]]
    assert set(unknown["source"]) <= set(UNKNOWN_SOURCES)
    assert 0.1 < dataset.stats["unknown_source_share"] < 0.3


def test_stats_contents(dataset: GeneratedDataset) -> None:
    stats = dataset.stats
    assert stats["total_samples"] == len(dataset.frame)
    assert stats["splits"]["train"] + stats["splits"]["test"] == len(dataset.frame)
    assert set(stats["labels"]) == {label.value for label in TRAINING_LABELS}
    assert sum(stats["sources"].values()) == len(dataset.frame)
    assert stats["template_counts"]["families"] == (
        stats["template_counts"]["train_families"] + stats["template_counts"]["test_families"]
    )
    assert stats["balance"]["imbalance_ratio"] == pytest.approx(60 / 40)


def test_regex_rules_never_contradict_template_labels(dataset: GeneratedDataset) -> None:
    regex = dataset.stats["regex"]
    assert regex["matches"] > 0
    assert regex["precision"] == 1.0, regex["mismatches"]


def test_save_and_read_round_trip(
    dataset: GeneratedDataset, platform_config: PlatformConfig, tmp_path: Path
) -> None:
    training = _training()
    save_dataset(dataset, training, tmp_path)
    train = read_split(tmp_path / training.train_path)
    assert len(train) == len(dataset.train)
    assert (tmp_path / training.stats_path).is_file()
    assert (tmp_path / training.raw_dataset_path).is_file()


def test_read_split_keeps_literal_null_strings(tmp_path: Path) -> None:
    path = tmp_path / "split.csv"
    pd.DataFrame({"message": ["null", "NaN", "None"], "label": ["Other"] * 3}).to_csv(
        path, index=False
    )
    assert read_split(path)["message"].tolist() == ["null", "NaN", "None"]
