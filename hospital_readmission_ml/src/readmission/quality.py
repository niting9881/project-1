"""Declarative data-quality expectations (same spirit as Lakeflow pipeline expectations).

Each expectation is a SQL boolean expression that every row should satisfy. A row whose
expression is false *or null* counts as a failure. All expectations are evaluated in a
single aggregation pass over the DataFrame.
"""

from typing import Dict, List

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

SILVER_PATIENT_EXPECTATIONS = {
    "patient_id_not_null": "patient_id IS NOT NULL",
    "valid_gender": "gender IN ('M', 'F', 'U')",
    "plausible_birth_date": "birth_date BETWEEN DATE'1900-01-01' AND current_date()",
}

SILVER_ENCOUNTER_EXPECTATIONS = {
    "encounter_id_not_null": "encounter_id IS NOT NULL",
    "patient_id_not_null": "patient_id IS NOT NULL",
    "discharge_after_admit": "discharge_date >= admit_date",
    "los_non_negative": "los_days >= 0",
    "valid_admission_type": "admission_type IN ('Emergency', 'Urgent', 'Elective')",
}


class DataQualityError(Exception):
    """Raised when expectations fail beyond the allowed threshold."""


def evaluate_expectations(df: DataFrame, expectations: Dict[str, str]) -> List[dict]:
    """Return one result dict per expectation: name, rule, failed_rows, total_rows, failure_rate."""
    aggs = [F.count(F.lit(1)).alias("__total")]
    for name, rule in expectations.items():
        passed = F.coalesce(F.expr(rule), F.lit(False))
        aggs.append(F.sum(F.when(passed, 0).otherwise(1)).alias(name))
    row = df.agg(*aggs).collect()[0]
    total = int(row["__total"])
    results = []
    for name, rule in expectations.items():
        failed = int(row[name] or 0)
        results.append(
            {
                "expectation": name,
                "rule": rule,
                "failed_rows": failed,
                "total_rows": total,
                "failure_rate": (failed / total) if total else 0.0,
            }
        )
    return results


def assert_expectations(results: List[dict], max_failure_rate: float = 0.0) -> None:
    """Raise DataQualityError if any expectation exceeds ``max_failure_rate``."""
    failures = [r for r in results if r["failure_rate"] > max_failure_rate]
    if failures:
        details = ", ".join(f"{r['expectation']}={r['failed_rows']}/{r['total_rows']}" for r in failures)
        raise DataQualityError(f"Data quality expectations failed: {details}")
