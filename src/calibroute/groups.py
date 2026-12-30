"""Assign related records to the groups that risk is counted over."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence

from .models import PredictionRecord


def check_group_by(group_by: object) -> None:
    if not isinstance(group_by, str) or not group_by or group_by != group_by.strip():
        raise ValueError("group_by must be a nonempty column name without outer whitespace")


def group_keys(rows: Sequence[PredictionRecord], group_by: str) -> list[str]:
    """Return each record's group, read from the metadata column ``group_by``."""
    check_group_by(group_by)
    keys = []
    for row in rows:
        value = row.metadata.get(group_by)
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            key = ""
        else:
            key = str(value).strip()
        if isinstance(value, float) and math.isnan(value):
            key = ""
        if not key:
            raise ValueError(
                f"record {row.record_id!r} needs a text or number in group column {group_by!r}"
            )
        keys.append(key)
    return keys


def count_groups(keys: Iterable[str], wrong: Iterable[bool]) -> tuple[Counter[str], Counter[str]]:
    """Count records and wrong records per group. Groups with none are absent."""
    records: Counter[str] = Counter()
    errors: Counter[str] = Counter()
    for key, is_wrong in zip(keys, wrong, strict=True):
        records[key] += 1
        if is_wrong:
            errors[key] += 1
    return records, errors
