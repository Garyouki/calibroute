"""Adapters from task-specific prediction logs to CalibRoute records."""

from .financial_ner import (
    read_financial_ner_entity_records,
    read_financial_ner_records,
    write_records_csv,
)
from .shiftguard import read_shiftguard_records, write_shiftguard_csv
from .structured import structured_record

__all__ = [
    "read_financial_ner_entity_records",
    "read_financial_ner_records",
    "read_shiftguard_records",
    "structured_record",
    "write_records_csv",
    "write_shiftguard_csv",
]
