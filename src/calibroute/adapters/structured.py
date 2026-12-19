"""Score structured JSON outputs against a reference object."""

import json

from ..io import _unique_object
from ..models import PredictionRecord


def _object(raw: str) -> dict[str, str]:
    data = json.loads(raw, object_pairs_hook=_unique_object)
    if not isinstance(data, dict):
        raise TypeError("expected a JSON object")
    return {key: json.dumps(value, sort_keys=True, allow_nan=False) for key, value in data.items()}


def structured_record(
    record_id: str, confidence: float, prediction: str, reference: str, *, domain: str = "default"
) -> PredictionRecord:
    """Label one object by exact match, with diagnostics for top-level fields."""
    if isinstance(confidence, bool):
        raise TypeError("confidence must be numeric")
    expected = _object(reference)
    try:
        actual = _object(prediction)
    except (TypeError, ValueError):
        return PredictionRecord(record_id, confidence, False, domain, {"invalid_output": True})
    return PredictionRecord(
        record_id,
        confidence,
        actual == expected,
        domain,
        {
            "invalid_output": False,
            "field_correct": {key: actual.get(key) == value for key, value in expected.items()},
            "missing_fields": sorted(expected.keys() - actual.keys()),
            "extra_fields": sorted(actual.keys() - expected.keys()),
        },
    )
