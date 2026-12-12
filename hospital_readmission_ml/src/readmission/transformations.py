"""Bronze -> Silver transformations: typing, standardization, de-duplication, validity."""

from pyspark.sql import Column, DataFrame, Window
from pyspark.sql import functions as F

VALID_ADMISSION_TYPES = ["Emergency", "Urgent", "Elective"]


def standardize_gender(col: Column) -> Column:
    """Map free-text gender codes to M / F / U."""
    g = F.upper(F.trim(col))
    return F.when(g.isin("M", "MALE"), "M").when(g.isin("F", "FEMALE"), "F").otherwise("U")


def _latest_per_key(df: DataFrame, key: str, order_col: str = "_ingested_at") -> DataFrame:
    """Keep the most recently ingested record per business key."""
    if order_col not in df.columns:
        return df.dropDuplicates([key])
    w = Window.partitionBy(key).orderBy(F.col(order_col).desc())
    return df.withColumn("_rn", F.row_number().over(w)).filter("_rn = 1").drop("_rn")


def clean_patients(df: DataFrame) -> DataFrame:
    """Silver patients: typed columns, standardized gender, one row per patient_id."""
    typed = df.filter(F.col("patient_id").isNotNull()).select(
        F.trim(F.col("patient_id")).alias("patient_id"),
        F.to_date(F.col("birth_date")).alias("birth_date"),
        standardize_gender(F.col("gender")).alias("gender"),
        F.coalesce(F.initcap(F.trim(F.col("insurance_type"))), F.lit("Unknown")).alias("insurance_type"),
        *[F.coalesce(F.col(c).cast("int"), F.lit(0)).alias(c) for c in ["has_diabetes", "has_chf", "has_copd", "has_ckd"]],
        *([F.col("_ingested_at")] if "_ingested_at" in df.columns else []),
    )
    return _latest_per_key(typed, "patient_id").drop("_ingested_at")


def clean_encounters(df: DataFrame) -> DataFrame:
    """Silver encounters.

    Drops rows with missing keys and impossible dates, removes duplicate messages,
    standardizes categorical codes and recomputes length of stay from the dates.
    """
    typed = df.select(
        F.trim(F.col("encounter_id")).alias("encounter_id"),
        F.trim(F.col("patient_id")).alias("patient_id"),
        F.to_date(F.col("admit_date")).alias("admit_date"),
        F.to_date(F.col("discharge_date")).alias("discharge_date"),
        F.initcap(F.trim(F.col("admission_type"))).alias("admission_type"),
        F.trim(F.col("discharge_disposition")).alias("discharge_disposition"),
        F.coalesce(F.trim(F.col("primary_dx_category")), F.lit("Other")).alias("primary_dx_category"),
        F.greatest(F.coalesce(F.col("num_diagnoses").cast("int"), F.lit(0)), F.lit(0)).alias("num_diagnoses"),
        F.greatest(F.coalesce(F.col("num_procedures").cast("int"), F.lit(0)), F.lit(0)).alias("num_procedures"),
        F.greatest(F.coalesce(F.col("num_medications").cast("int"), F.lit(0)), F.lit(0)).alias("num_medications"),
        F.col("hba1c_result").cast("double").alias("hba1c_result"),
        *([F.col("_ingested_at")] if "_ingested_at" in df.columns else []),
    )
    valid = typed.filter(
        F.col("encounter_id").isNotNull()
        & F.col("patient_id").isNotNull()
        & F.col("admit_date").isNotNull()
        & F.col("discharge_date").isNotNull()
        & (F.col("discharge_date") >= F.col("admit_date"))
    ).withColumn(
        "admission_type",
        F.when(F.col("admission_type").isin(*VALID_ADMISSION_TYPES), F.col("admission_type")).otherwise("Urgent"),
    )
    deduped = _latest_per_key(valid, "encounter_id").drop("_ingested_at")
    return deduped.withColumn("los_days", F.datediff("discharge_date", "admit_date"))
