"""Unit tests for the readmission label and point-in-time features."""

import datetime as dt

import pytest

from readmission.features import FEATURE_COLUMNS, add_readmission_label, build_encounter_features

SCHEMA = (
    "encounter_id string, patient_id string, admit_date date, discharge_date date, admission_type string, "
    "discharge_disposition string, primary_dx_category string, num_diagnoses int, num_procedures int, "
    "num_medications int, hba1c_result double, los_days int"
)


def d(s):
    return dt.date.fromisoformat(s)


def _enc(eid, pid, admit, discharge, adm_type="Emergency", dispo="Home"):
    return (eid, pid, d(admit), d(discharge), adm_type, dispo, "Circulatory", 3, 1, 8, None, (d(discharge) - d(admit)).days)


@pytest.fixture
def encounters(spark):
    rows = [
        # P1: E1 -> unplanned readmission 15 days later (label 1); E2 -> next is 45 days later (0)
        _enc("E1", "P1", "2025-01-01", "2025-01-10"),
        _enc("E2", "P1", "2025-01-25", "2025-01-28"),
        _enc("E3", "P1", "2025-03-14", "2025-03-16"),
        # P2: E4 -> next admission 10 days later but Elective (planned) -> 0
        _enc("E4", "P2", "2025-02-01", "2025-02-05"),
        _enc("E5", "P2", "2025-02-15", "2025-02-16", adm_type="Elective"),
        # P3: died during stay -> not eligible
        _enc("E6", "P3", "2025-02-01", "2025-02-03", dispo="Expired"),
        # P4: discharged near end of data -> censored, not eligible
        _enc("E7", "P4", "2025-12-01", "2025-12-20"),
    ]
    return spark.createDataFrame(rows, SCHEMA)


@pytest.fixture
def patients(spark):
    rows = [(p, d("1950-06-15"), "F", "Medicare", 1, 1, 0, 0) for p in ["P1", "P2", "P3", "P4"]]
    return spark.createDataFrame(
        rows,
        "patient_id string, birth_date date, gender string, insurance_type string, has_diabetes int, has_chf int, has_copd int, has_ckd int",
    )


def test_readmission_label_rules(encounters):
    out = {r.encounter_id: r for r in add_readmission_label(encounters, data_end_date="2025-12-31").collect()}
    assert out["E1"].readmitted_30d == 1 and out["E1"].days_to_next_admit == 15
    assert out["E2"].readmitted_30d == 0  # 45 days later
    assert out["E3"].readmitted_30d == 0  # no next admission
    assert out["E4"].readmitted_30d == 0  # planned (elective) readmission excluded
    assert out["E1"].is_index_eligible is True
    assert out["E6"].is_index_eligible is False  # expired
    assert out["E7"].is_index_eligible is False  # censored (< 30 days follow-up)


def test_label_end_date_defaults_to_max_discharge(encounters):
    out = {r.encounter_id: r for r in add_readmission_label(encounters).collect()}
    assert out["E7"].is_index_eligible is False
    assert out["E1"].is_index_eligible is True


def test_history_features_are_point_in_time(encounters, patients):
    out = {r.encounter_id: r for r in build_encounter_features(encounters, patients).collect()}
    # The current encounter never counts in its own history
    assert out["E1"].prior_admits_365d == 0
    assert out["E2"].prior_admits_365d == 1
    assert out["E3"].prior_admits_365d == 2
    assert out["E3"].prior_emergency_admits_365d == 2
    assert out["E1"].days_since_last_discharge is None
    assert out["E2"].days_since_last_discharge == 15


def test_feature_values_and_schema(encounters, patients):
    df = build_encounter_features(encounters, patients)
    assert set(FEATURE_COLUMNS).issubset(df.columns)
    assert df.count() == encounters.count()
    e1 = df.filter("encounter_id = 'E1'").collect()[0]
    assert e1.age_at_admit == 74
    assert e1.comorbidity_count == 2
    assert e1.los_days == 9
