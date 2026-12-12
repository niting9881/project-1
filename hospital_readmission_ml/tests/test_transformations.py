"""Unit tests for Bronze -> Silver transformations."""

import datetime as dt

from pyspark.sql import functions as F

from readmission.transformations import clean_encounters, clean_patients, standardize_gender

ENC_COLS = [
    "encounter_id", "patient_id", "admit_date", "discharge_date", "admission_type",
    "discharge_disposition", "primary_dx_category", "num_diagnoses", "num_procedures",
    "num_medications", "hba1c_result",
]


def _enc(eid, pid, admit, discharge, adm_type="Emergency"):
    return (eid, pid, admit, discharge, adm_type, "Home", "Circulatory", 3, 1, 8, None)


def test_standardize_gender_maps_variants(spark):
    df = spark.createDataFrame([("M",), ("male",), (" f ",), ("Female",), ("x",), (None,)], "g string")
    out = [r[0] for r in df.select(standardize_gender(F.col("g"))).collect()]
    assert out == ["M", "M", "F", "F", "U", "U"]


def test_clean_patients_dedupes_and_drops_null_ids(spark):
    rows = [
        ("P1", "1950-01-01", "male", "medicare", 1, 0, 0, 0),
        ("P1", "1950-01-01", "M", "Medicare", 1, 0, 0, 0),
        (None, "1960-01-01", "F", "Commercial", 0, 0, 0, 0),
        ("P2", "1980-05-05", "Female", None, None, 0, 1, 0),
    ]
    schema = "patient_id string, birth_date string, gender string, insurance_type string, has_diabetes int, has_chf int, has_copd int, has_ckd int"
    out = {r.patient_id: r for r in clean_patients(spark.createDataFrame(rows, schema)).collect()}
    assert set(out) == {"P1", "P2"}
    assert out["P1"].gender == "M"
    assert out["P2"].insurance_type == "Unknown"
    assert out["P2"].has_diabetes == 0
    assert out["P2"].birth_date == dt.date(1980, 5, 5)


def test_clean_encounters_removes_invalid_rows_and_computes_los(spark):
    rows = [
        _enc("E1", "P1", "2025-01-01", "2025-01-05"),
        _enc("E1", "P1", "2025-01-01", "2025-01-05"),  # duplicate message
        _enc("E2", None, "2025-02-01", "2025-02-03"),   # missing patient
        _enc("E3", "P1", "2025-03-10", "2025-03-08"),   # discharge before admit
        _enc("E4", "P2", "2025-04-01", "2025-04-01", " elective "),
    ]
    schema = (
        "encounter_id string, patient_id string, admit_date string, discharge_date string, admission_type string, "
        "discharge_disposition string, primary_dx_category string, num_diagnoses int, num_procedures int, "
        "num_medications int, hba1c_result double"
    )
    out = {r.encounter_id: r for r in clean_encounters(spark.createDataFrame(rows, schema)).collect()}
    assert set(out) == {"E1", "E4"}
    assert out["E1"].los_days == 4
    assert out["E4"].los_days == 0
    assert out["E4"].admission_type == "Elective"
