"""Generate the synthetic, labelled log dataset with a template-family train/test split.

Usage::

    python -m training.generate_dataset            # uses configs/model.yaml -> training
    python -m training.generate_dataset --seed 7   # different but reproducible dataset

Outputs (paths from configs/model.yaml):

* ``data/raw/synthetic_logs.csv``      all rows, with ``split`` column
* ``data/processed/train.csv`` / ``test.csv``
* ``data/processed/dataset_stats.json``
"""

from __future__ import annotations

import argparse
import json
import random
import string
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from logclf.config import PlatformConfig, load_config
from logclf.config.schemas import RegexRulesConfig, SourcesConfig, TrainingConfig
from logclf.core.labels import TRAINING_LABELS, Label
from training.slots import SLOTS
from training.templates import LABEL_SOURCES, UNKNOWN_SOURCES, TemplateFamily, families_by_label

GENERATOR_VERSION = 1
COLUMNS = ("message", "source", "label", "family", "template_id", "split", "unknown_source")
_FORMATTER = string.Formatter()
_MAX_UNIQUE_ATTEMPTS = 12


@dataclass(frozen=True)
class GeneratedDataset:
    frame: pd.DataFrame
    stats: dict[str, Any]

    @property
    def train(self) -> pd.DataFrame:
        return self.frame[self.frame["split"] == "train"].reset_index(drop=True)

    @property
    def test(self) -> pd.DataFrame:
        return self.frame[self.frame["split"] == "test"].reset_index(drop=True)


# -----------------------------------------------------------------------------
# Rendering
# -----------------------------------------------------------------------------
def template_slots(template: str) -> set[str]:
    return {field for _, field, _, _ in _FORMATTER.parse(template) if field}


def render(template: str, rng: random.Random) -> str:
    """Fill every ``{slot}``; a slot used twice gets the same value."""
    values = {name: SLOTS[name](rng) for name in sorted(template_slots(template))}
    return template.format(**values)


# -----------------------------------------------------------------------------
# Splitting & generation
# -----------------------------------------------------------------------------
def split_families(
    grouped: dict[Label, list[TemplateFamily]], test_fraction: float, rng: random.Random
) -> dict[str, str]:
    """Assign whole families to train or test, per label (stratified)."""
    assignment: dict[str, str] = {}
    for label in TRAINING_LABELS:
        families = list(grouped[label])
        if len(families) < 2:
            raise ValueError(f"{label}: need at least 2 template families to split")
        rng.shuffle(families)
        n_test = min(len(families) - 1, max(1, round(len(families) * test_fraction)))
        for index, family in enumerate(families):
            assignment[family.family_id] = "test" if index < n_test else "train"
    return assignment


def _even_counts(total: int, buckets: int) -> list[int]:
    base, remainder = divmod(total, buckets)
    return [base + (1 if i < remainder else 0) for i in range(buckets)]


def generate_dataset(
    training: TrainingConfig,
    sources: SourcesConfig,
    regex_rules: RegexRulesConfig | None = None,
) -> GeneratedDataset:
    """Build the full dataset in memory (no files written)."""
    rng = random.Random(training.seed)
    grouped = families_by_label()
    _check_sources(sources)
    split_of = split_families(grouped, training.test_template_fraction, rng)

    rows: list[dict[str, Any]] = []
    duplicates = 0
    for label in TRAINING_LABELS:
        target = training.other_samples if label is Label.OTHER else training.samples_per_label
        families = grouped[label]
        seen: set[str] = set()
        for family, n_family in zip(families, _even_counts(target, len(families)), strict=True):
            for slot_index in range(n_family):
                variant = slot_index % len(family.variants)
                template = family.variants[variant]
                message = render(template, rng)
                attempts = 1
                while message in seen and attempts < _MAX_UNIQUE_ATTEMPTS:
                    message = render(template, rng)
                    attempts += 1
                if message in seen:
                    duplicates += 1
                seen.add(message)

                unknown = rng.random() < training.unknown_source_ratio
                source = rng.choice(UNKNOWN_SOURCES if unknown else LABEL_SOURCES[label])
                rows.append(
                    {
                        "message": message,
                        "source": source,
                        "label": label.value,
                        "family": family.family_id,
                        "template_id": family.template_id(variant),
                        "split": split_of[family.family_id],
                        "unknown_source": unknown,
                    }
                )

    rng.shuffle(rows)
    frame = pd.DataFrame(rows, columns=list(COLUMNS))
    stats = compute_stats(frame, training, sources, regex_rules, duplicates)
    return GeneratedDataset(frame=frame, stats=stats)


def _check_sources(sources: SourcesConfig) -> None:
    leaked = [s for s in UNKNOWN_SOURCES if sources.is_known(s)]
    if leaked:
        raise ValueError(f"UNKNOWN_SOURCES must not be in sources.yaml: {leaked}")
    missing = sorted({s for v in LABEL_SOURCES.values() for s in v if not sources.is_known(s)})
    if missing:
        raise ValueError(f"LABEL_SOURCES uses sources missing from sources.yaml: {missing}")


# -----------------------------------------------------------------------------
# Statistics
# -----------------------------------------------------------------------------
def compute_stats(
    frame: pd.DataFrame,
    training: TrainingConfig,
    sources: SourcesConfig,
    regex_rules: RegexRulesConfig | None,
    duplicates: int,
) -> dict[str, Any]:
    per_label: dict[str, Any] = {}
    for label in TRAINING_LABELS:
        part = frame[frame["label"] == label.value]
        per_label[label.value] = {
            "total": len(part),
            "train": int((part["split"] == "train").sum()),
            "test": int((part["split"] == "test").sum()),
            "families_train": part.loc[part["split"] == "train", "family"].nunique(),
            "families_test": part.loc[part["split"] == "test", "family"].nunique(),
            "templates": part["template_id"].nunique(),
        }

    label_counts = frame["label"].value_counts()
    train_messages = set(frame.loc[frame["split"] == "train", "message"])
    test_messages = set(frame.loc[frame["split"] == "test", "message"])

    stats: dict[str, Any] = {
        "generator_version": GENERATOR_VERSION,
        "seed": training.seed,
        "split_strategy": "template_family",
        "test_family_fraction": training.test_template_fraction,
        "total_samples": len(frame),
        "splits": {
            "train": int((frame["split"] == "train").sum()),
            "test": int((frame["split"] == "test").sum()),
        },
        "unique_messages": int(frame["message"].nunique()),
        "duplicate_messages_within_label": duplicates,
        "cross_split_message_overlap": len(train_messages & test_messages),
        "template_counts": {
            "families": int(frame["family"].nunique()),
            "templates": int(frame["template_id"].nunique()),
            "train_families": int(frame.loc[frame["split"] == "train", "family"].nunique()),
            "test_families": int(frame.loc[frame["split"] == "test", "family"].nunique()),
        },
        "balance": {
            "min_label_count": int(label_counts.min()),
            "max_label_count": int(label_counts.max()),
            "imbalance_ratio": round(float(label_counts.max() / label_counts.min()), 3),
        },
        "labels": per_label,
        "sources": {k: int(v) for k, v in frame["source"].value_counts().sort_index().items()},
        "unknown_source_share": round(float(frame["unknown_source"].mean()), 4),
        "known_sources_unused": sorted(
            set(sources.known_sources) - set(frame["source"].str.casefold())
        ),
    }
    if regex_rules is not None:
        stats["regex"] = _regex_stats(frame, regex_rules)
    return stats


def _regex_stats(frame: pd.DataFrame, regex_rules: RegexRulesConfig) -> dict[str, Any]:
    """How much of the dataset the regex stage would catch, and how precisely."""
    compiled = [(rule, rule.compile()) for rule in regex_rules.rules if rule.enabled]
    matched = 0
    correct = 0
    by_rule: Counter[str] = Counter()
    wrong_examples: list[dict[str, str]] = []
    matched_by_label: defaultdict[str, int] = defaultdict(int)
    for message, label in zip(frame["message"], frame["label"], strict=True):
        for rule, pattern in compiled:
            if pattern.search(message):
                matched += 1
                by_rule[rule.id] += 1
                matched_by_label[label] += 1
                if rule.label.value == label:
                    correct += 1
                elif len(wrong_examples) < 10:
                    wrong_examples.append(
                        {
                            "message": message,
                            "true": label,
                            "rule": rule.id,
                            "rule_label": str(rule.label),
                        }
                    )
                break
    return {
        "match_rate": round(matched / len(frame), 4) if len(frame) else 0.0,
        "precision": round(correct / matched, 4) if matched else None,
        "matches": matched,
        "matches_by_rule": dict(sorted(by_rule.items())),
        "matches_by_label": dict(sorted(matched_by_label.items())),
        "rules_never_matched": sorted({r.id for r, _ in compiled} - set(by_rule)),
        "mismatches": wrong_examples,
    }


# -----------------------------------------------------------------------------
# Persistence
# -----------------------------------------------------------------------------
def save_dataset(dataset: GeneratedDataset, training: TrainingConfig, base_dir: Path) -> None:
    for relative in (training.raw_dataset_path, training.train_path, training.test_path):
        (base_dir / relative).parent.mkdir(parents=True, exist_ok=True)
    dataset.frame.to_csv(base_dir / training.raw_dataset_path, index=False)
    dataset.train.to_csv(base_dir / training.train_path, index=False)
    dataset.test.to_csv(base_dir / training.test_path, index=False)
    stats_path = base_dir / training.stats_path
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(dataset.stats, indent=2) + "\n", encoding="utf-8")


def read_split(path: Path) -> pd.DataFrame:
    """Read a split CSV exactly as written (no 'null'/'NaN' -> NaN conversion)."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def generate_and_save(config: PlatformConfig, base_dir: Path = Path()) -> GeneratedDataset:
    dataset = generate_dataset(config.model.training, config.sources, config.regex)
    save_dataset(dataset, config.model.training, base_dir)
    return dataset


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, help="override training.seed from model.yaml")
    args = parser.parse_args(argv)

    config = load_config()
    if args.seed is not None:
        training = config.model.training.model_copy(update={"seed": args.seed})
        dataset = generate_dataset(training, config.sources, config.regex)
        save_dataset(dataset, training, Path())
    else:
        dataset = generate_and_save(config)

    stats = dataset.stats
    print(
        f"Generated {stats['total_samples']} samples "
        f"(train={stats['splits']['train']}, test={stats['splits']['test']}) from "
        f"{stats['template_counts']['families']} families / "
        f"{stats['template_counts']['templates']} templates"
    )
    print(f"Stats written to {config.model.training.stats_path}")


if __name__ == "__main__":
    main()
