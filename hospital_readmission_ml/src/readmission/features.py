"""Gold layer: 30-day readmission label and point-in-time correct encounter features.

Prediction time is the moment of discharge. Every feature uses only information
available at or before discharge of the index encounter; the label looks forward.
"""

from typing import Optional

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

READMISSION_WINDOW_DAYS = 30

NUMERIC_FEATURES = [
    "age_at_admit",
    "los_days",
    "num_diagnoses",
    "num_procedures",
    "num_medications",
    "hba1c_result",
    "comorbidity_count",
    "has_diabetes",
    "has_chf",
    "has_copd",
    "has_ckd",
    "prior_admits_365d",
    "prior_emergency_admits_365d",
    "days_since_last_discharge",
    "is_weekend_discharge",
]
CATEGORICAL_FEATURES = [
    "gender",
    "insurance_type",
    "admission_type",
    "discharge_disposition",
    "primary_dx_category",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
LABEL_COLUMN = "readmitted_30d"


def add_readmission_label(
    encounters: DataFrame,
    window_days: int = READMISSION_WINDOW_DAYS,
    data_end_date: Optional[str] = None,
) -> DataFrame:
    """Label each index encounter with an unplanned readmission within ``window_days``.

    Rules (inspired by the CMS Hospital-Wide Readmission measure):
    * a readmission is the next admission for the same patient whose admit date is
      0..window_days after the index discharge, and that is not ``Elective`` (planned);
    * index stays ending in death (``Expired``) are not eligible;
    * index stays discharged within ``window_days`` of the end of the data are
      right-censored (follow-up incomplete) and not eligible.
    """
    w = Window.partitionBy("patient_id").orderBy("admit_date", "encounter_id")
    df = (
        encounters.withColumn("next_admit_date", F.lead("admit_date").over(w))
        .withColumn("next_admission_type", F.lead("admission_type").over(w))
        .withColumn("days_to_next_admit", F.datediff("next_admit_date", "discharge_date"))
    )
    is_readmit = (
        F.col("days_to_next_admit").between(0, window_days)
        & (F.col("next_admission_type") != F.lit("Elective"))
    )
    df = df.withColumn(LABEL_COLUMN, F.when(is_readmit, 1).otherwise(0))

    if data_end_date is None:
        end_col = F.max("discharge_date").over(Window.partitionBy())
    else:
        end_col = F.lit(data_end_date).cast("date")
    df = df.withColumn(
        "is_index_eligible",
        (F.col("discharge_disposition") != F.lit("Expired"))
        & (F.col("discharge_date") <= F.date_sub(end_col, window_days)),
    )
    return df.select(
        "encounter_id",
        "patient_id",
        "discharge_date",
        "days_to_next_admit",
        LABEL_COLUMN,
        "is_index_eligible",
    )


def build_encounter_features(encounters: DataFrame, patients: DataFrame) -> DataFrame:
    """One row per encounter with demographic, clinical and utilization-history features.

    Look-back windows end strictly *before* the current admission so the row's own
    encounter never leaks into its history features.
    """
    df = encounters.join(patients, on="patient_id", how="inner")
    day_num = F.datediff(F.col("admit_date"), F.lit("1970-01-01").cast("date"))
    hist = Window.partitionBy("patient_id").orderBy(day_num).rangeBetween(-365, -1)
    seq = Window.partitionBy("patient_id").orderBy("admit_date", "encounter_id")

    df = (
        df.withColumn("age_at_admit", F.floor(F.months_between("admit_date", "birth_date") / 12).cast("int"))
        .withColumn("comorbidity_count", F.col("has_diabetes") + F.col("has_chf") + F.col("has_copd") + F.col("has_ckd"))
        .withColumn("prior_admits_365d", F.count(F.lit(1)).over(hist).cast("int"))
        .withColumn(
            "prior_emergency_admits_365d",
            F.coalesce(F.sum(F.when(F.col("admission_type") == "Emergency", 1).otherwise(0)).over(hist), F.lit(0)).cast("int"),
        )
        .withColumn("days_since_last_discharge", F.datediff("admit_date", F.lag("discharge_date").over(seq)))
        .withColumn("is_weekend_discharge", F.dayofweek("discharge_date").isin(1, 7).cast("int"))
    )
    return df.select("encounter_id", "patient_id", "admit_date", "discharge_date", *FEATURE_COLUMNS)
