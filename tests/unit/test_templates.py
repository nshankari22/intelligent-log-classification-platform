from __future__ import annotations

import random
import re
from collections import Counter

import pytest

from logclf.config import PlatformConfig
from logclf.core.labels import TRAINING_LABELS
from training.generate_dataset import render, template_slots
from training.slots import SLOTS
from training.templates import ALL_FAMILIES, LABEL_SOURCES, UNKNOWN_SOURCES, families_by_label

MIN_FAMILIES_PER_LABEL = 8


def test_every_training_label_has_enough_families() -> None:
    grouped = families_by_label()
    assert set(grouped) == set(TRAINING_LABELS)
    for label, families in grouped.items():
        assert len(families) >= MIN_FAMILIES_PER_LABEL, label


def test_family_ids_are_unique() -> None:
    counts = Counter(f.family_id for f in ALL_FAMILIES)
    assert [fid for fid, n in counts.items() if n > 1] == []


def test_every_family_has_multiple_phrasings() -> None:
    assert all(len(f.variants) >= 2 for f in ALL_FAMILIES)
    assert all(len(set(f.variants)) == len(f.variants) for f in ALL_FAMILIES)


def test_templates_are_not_reused_across_labels() -> None:
    counts = Counter(v for f in ALL_FAMILIES for v in f.variants)
    assert [v for v, n in counts.items() if n > 1] == []


def test_every_slot_used_has_a_generator_and_every_generator_is_used() -> None:
    used = {slot for f in ALL_FAMILIES for v in f.variants for slot in template_slots(v)}
    assert used - set(SLOTS) == set(), "templates use undefined slots"
    assert set(SLOTS) - used == set(), "unused slot generators"


@pytest.mark.parametrize("family", ALL_FAMILIES, ids=lambda f: f.family_id)
def test_every_variant_renders_cleanly(family: object) -> None:
    rng = random.Random(0)
    for variant in family.variants:  # type: ignore[attr-defined]
        message = render(variant, rng)
        assert message.strip()
        assert not re.search(r"\{\w+\}", message), message


def test_repeated_slot_gets_the_same_value() -> None:
    message = render("{small}/{small}", random.Random(3))
    left, right = message.split("/")
    assert left == right


def test_sources_are_consistent_with_config(platform_config: PlatformConfig) -> None:
    sources = platform_config.sources
    assert all(sources.is_known(s) for v in LABEL_SOURCES.values() for s in v)
    assert not any(sources.is_known(s) for s in UNKNOWN_SOURCES)
    assert set(LABEL_SOURCES) == set(TRAINING_LABELS)
