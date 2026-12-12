"""Unit tests for the synthetic EHR generator."""

from pyspark.sql import functions as F

from readmission.data_generator import generate_encounters, generate_patients, inject_data_quality_issues


def test_patients_shape_and_domains(spark):
    p = generate_patients(spark, n_patients=200, seed=7)
    assert p.count() == 200
    assert p.select("patient_id").distinct().count() == 200
    genders = {r[0] for r in p.select("gender").distinct().collect()}
    assert genders <= {"M", "F", "U"}


def test_encounters_are_valid_and_in_window(spark):
    p = generate_patients(spark, n_patients=200, seed=7)
    e = generate_encounters(spark, p, seed=7, start_date="2024-01-01", end_date="2025-12-31")
    assert e.count() > 0
    assert e.filter(F.col("discharge_date") < F.col("admit_date")).count() == 0
    assert e.filter(F.col("discharge_date") > F.lit("2025-12-31").cast("date")).count() == 0
    assert e.select("encounter_id").distinct().count() == e.count()


def test_injected_issues_are_present(spark):
    p = generate_patients(spark, n_patients=500, seed=7)
    e = generate_encounters(spark, p, seed=7)
    _, messy = inject_data_quality_issues(p, e, seed=7)
    assert messy.count() > e.count()  # duplicates were added
    assert messy.filter(F.col("patient_id").isNull()).count() > 0
