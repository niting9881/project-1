"""Unit tests for data-quality expectations."""

import pytest

from readmission.quality import DataQualityError, assert_expectations, evaluate_expectations


def test_evaluate_counts_false_and_null_as_failures(spark):
    df = spark.createDataFrame([(1, 5), (2, -1), (None, 3), (4, None)], "id int, los int")
    res = {r["expectation"]: r for r in evaluate_expectations(df, {"id_not_null": "id IS NOT NULL", "los_ok": "los >= 0"})}
    assert res["id_not_null"]["failed_rows"] == 1
    assert res["los_ok"]["failed_rows"] == 2  # -1 and NULL
    assert res["los_ok"]["total_rows"] == 4
    assert res["los_ok"]["failure_rate"] == pytest.approx(0.5)


def test_assert_expectations_raises_above_threshold():
    results = [{"expectation": "x", "failed_rows": 2, "total_rows": 100, "failure_rate": 0.02}]
    with pytest.raises(DataQualityError, match="x=2/100"):
        assert_expectations(results, max_failure_rate=0.01)
    assert_expectations(results, max_failure_rate=0.05)  # within tolerance: no error


def test_empty_dataframe_passes(spark):
    df = spark.createDataFrame([], "id int")
    res = evaluate_expectations(df, {"id_not_null": "id IS NOT NULL"})
    assert res[0]["total_rows"] == 0 and res[0]["failure_rate"] == 0.0
