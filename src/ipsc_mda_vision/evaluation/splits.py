"""Hierarchical Leave-One-Donor-Out (LODO) and Leave-One-Batch-Out (LOBO) cross-validation splits."""

from __future__ import annotations

from typing import Iterator, Literal, Sequence

from ipsc_mda_vision.data.dataset import WellSample


def assert_no_hierarchical_leakage(
    train_samples: Sequence[WellSample],
    test_samples: Sequence[WellSample],
    strategy: Literal["lodo", "lobo"] = "lodo",
) -> None:
    """Assert zero donor/clone or plate/batch overlap across train and test splits."""
    train_clones = {s.clone_id for s in train_samples}
    test_clones = {s.clone_id for s in test_samples}
    shared_clones = train_clones & test_clones
    if shared_clones and strategy == "lodo":
        raise AssertionError(f"Hierarchical clone leakage detected across LODO fold: {shared_clones}")

    if strategy == "lodo":
        train_donors = {s.donor_id for s in train_samples}
        test_donors = {s.donor_id for s in test_samples}
        shared = train_donors & test_donors
        if shared:
            raise AssertionError(f"Donor leakage detected across LODO fold: {shared}")
    elif strategy == "lobo":
        train_batches = {s.batch_id for s in train_samples}
        test_batches = {s.batch_id for s in test_samples}
        shared = train_batches & test_batches
        if shared:
            raise AssertionError(f"Batch leakage detected across LOBO fold: {shared}")
    else:
        raise ValueError(f"Unsupported split strategy: {strategy}")


class LeaveOneDonorOutSplitter:
    """Strict Leave-One-Donor-Out (LODO) splitter preventing donor/clone memorization."""

    def split(self, samples: Sequence[WellSample]) -> Iterator[tuple[str, list[WellSample], list[WellSample]]]:
        donors = sorted({s.donor_id for s in samples})
        for held_out in donors:
            train = [s for s in samples if s.donor_id != held_out]
            test = [s for s in samples if s.donor_id == held_out]
            assert_no_hierarchical_leakage(train, test, strategy="lodo")
            yield held_out, train, test


class LeaveOneBatchOutSplitter:
    """Strict Leave-One-Batch-Out (LOBO) splitter testing cross-plate generalization."""

    def split(self, samples: Sequence[WellSample]) -> Iterator[tuple[str, list[WellSample], list[WellSample]]]:
        batches = sorted({s.batch_id for s in samples})
        for held_out in batches:
            train = [s for s in samples if s.batch_id != held_out]
            test = [s for s in samples if s.batch_id == held_out]
            assert_no_hierarchical_leakage(train, test, strategy="lobo")
            yield held_out, train, test
