"""Synthetic EHR data generator.

Produces realistic, *de-identified by construction* patient and inpatient-encounter
records so the project can be shared publicly (no PHI). The generator is Spark-native
(no Python UDFs) and deterministic for a given seed.

A latent ``frailty`` score (age + chronic conditions) drives the number of encounters,
length of stay and the gap until the next admission, so the readmission label carries
real, learnable signal.
"""

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

REFERENCE_DATE = "2024-01-01"  # ages are drawn relative to the start of the data window (adults 18-92)
DEFAULT_START_DATE = "2024-01-01"
DEFAULT_END_DATE = "2025-12-31"

DX_CATEGORIES = [
    "Circulatory",
    "Respiratory",
    "Digestive",
    "Injury",
    "Musculoskeletal",
    "Genitourinary",
    "Neoplasms",
    "Endocrine",
    "Other",
]


def generate_patients(spark: SparkSession, n_patients: int = 20000, seed: int = 42) -> DataFrame:
    """Generate a synthetic patient demographics + chronic-condition table."""
    age = (F.lit(18) + F.floor(F.rand(seed + 1) * 75)).cast("int")
    df = (
        spark.range(n_patients)
        .withColumn("patient_id", F.concat(F.lit("P"), F.lpad(F.col("id").cast("string"), 7, "0")))
        .withColumn("_age", age)
        .withColumn(
            "birth_date",
            F.date_sub(
                F.lit(REFERENCE_DATE).cast("date"),
                (F.col("_age") * 365 + F.floor(F.rand(seed + 2) * 365)).cast("int"),
            ),
        )
        .withColumn("_g", F.rand(seed + 3))
        .withColumn(
            "gender",
            F.when(F.col("_g") < 0.48, "M").when(F.col("_g") < 0.98, "F").otherwise("U"),
        )
        .withColumn("_i", F.rand(seed + 4))
        .withColumn(
            "insurance_type",
            F.when((F.col("_age") >= 65) & (F.col("_i") < 0.85), "Medicare")
            .when(F.col("_i") < 0.25, "Medicaid")
            .when(F.col("_i") < 0.92, "Commercial")
            .otherwise("Self-Pay"),
        )
        .withColumn("has_diabetes", (F.rand(seed + 5) < 0.05 + F.col("_age") * 0.003).cast("int"))
        .withColumn("has_chf", (F.rand(seed + 6) < 0.01 + F.col("_age") * 0.002).cast("int"))
        .withColumn("has_copd", (F.rand(seed + 7) < 0.02 + F.col("_age") * 0.0015).cast("int"))
        .withColumn("has_ckd", (F.rand(seed + 8) < 0.01 + F.col("_age") * 0.002).cast("int"))
    )
    return df.select(
        "patient_id",
        "birth_date",
        "gender",
        "insurance_type",
        "has_diabetes",
        "has_chf",
        "has_copd",
        "has_ckd",
    )


def generate_encounters(
    spark: SparkSession,
    patients: DataFrame,
    seed: int = 42,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
) -> DataFrame:
    """Generate inpatient encounters for each patient.

    The gap between a discharge and the next admission is exponential with a mean that
    shrinks with frailty, long stays, high medication burden and leaving against medical
    advice -- i.e. the same drivers clinicians associate with readmission.
    """
    age = F.floor(F.months_between(F.lit(start_date).cast("date"), F.col("birth_date")) / 12)
    frailty = (
        (age - 18) / 75
        + 0.6 * F.col("has_chf")
        + 0.4 * F.col("has_ckd")
        + 0.3 * F.col("has_copd")
        + 0.25 * F.col("has_diabetes")
    )
    base = (
        patients.withColumn("_frailty", frailty)
        .withColumn(
            "_n_enc",
            F.least(F.lit(8), (F.lit(1) + F.floor(F.rand(seed + 11) * (2 + 3 * F.col("_frailty"))))).cast("int"),
        )
        .withColumn("enc_seq", F.explode(F.sequence(F.lit(1), F.col("_n_enc"))))
    )

    dx_array = F.array(*[F.lit(c) for c in DX_CATEGORIES])
    enc = (
        base.withColumn(
            "los_days",
            F.least(
                F.lit(30),
                F.greatest(F.lit(1), F.round(-F.log(F.rand(seed + 12)) * (2.5 + 1.5 * F.col("_frailty")))),
            ).cast("int"),
        )
        .withColumn("_a", F.rand(seed + 13))
        .withColumn(
            "admission_type",
            F.when(F.col("_a") < 0.55, "Emergency").when(F.col("_a") < 0.80, "Urgent").otherwise("Elective"),
        )
        .withColumn("_d", F.rand(seed + 14))
        .withColumn(
            "discharge_disposition",
            F.when((F.col("enc_seq") == F.col("_n_enc")) & (F.col("_d") > 0.985), "Expired")
            .when(F.col("_d") < 0.60, "Home")
            .when(F.col("_d") < 0.78, "Home Health")
            .when(F.col("_d") < 0.93, "Skilled Nursing Facility")
            .otherwise("Left AMA"),
        )
        .withColumn(
            "num_diagnoses",
            F.least(F.lit(16), F.lit(1) + F.floor(F.rand(seed + 15) * (4 + 4 * F.col("_frailty")))).cast("int"),
        )
        .withColumn("num_procedures", F.floor(F.rand(seed + 16) * 6).cast("int"))
        .withColumn(
            "num_medications",
            (F.lit(3) + F.floor(F.rand(seed + 17) * (8 + 10 * F.col("_frailty")))).cast("int"),
        )
        .withColumn(
            "hba1c_result",
            F.when(F.rand(seed + 18) < 0.25, F.lit(None).cast("double"))
            .when(F.col("has_diabetes") == 1, F.round(6.5 + F.rand(seed + 19) * 4, 1))
            .otherwise(F.round(4.8 + F.rand(seed + 19) * 1.2, 1)),
        )
        .withColumn(
            "primary_dx_category",
            F.when((F.col("has_chf") == 1) & (F.rand(seed + 20) < 0.5), F.lit("Circulatory")).otherwise(
                F.element_at(dx_array, (F.floor(F.rand(seed + 21) * len(DX_CATEGORIES)) + 1).cast("int"))
            ),
        )
    )

    # Mean days until the *next* admission, driven by this encounter's risk factors.
    mean_gap = (
        F.lit(260.0)
        / (1 + 1.6 * F.col("_frailty"))
        * F.when(F.col("discharge_disposition") == "Left AMA", 0.35).otherwise(1.0)
        * F.when(F.col("los_days") > 7, 0.7).otherwise(1.0)
        * F.when(F.col("num_medications") >= 15, 0.8).otherwise(1.0)
        * F.when(F.col("admission_type") == "Elective", 1.6).otherwise(1.0)
    )
    enc = enc.withColumn("_gap_after", F.ceil(-F.log(F.rand(seed + 22)) * mean_gap).cast("int"))

    w = Window.partitionBy("patient_id").orderBy("enc_seq").rowsBetween(Window.unboundedPreceding, -1)
    enc = (
        enc.withColumn("_first_offset", F.floor(F.rand(seed + 23) * 365).cast("int"))
        .withColumn("_cum", F.coalesce(F.sum(F.col("los_days") + F.col("_gap_after")).over(w), F.lit(0)))
        .withColumn(
            "admit_date",
            F.date_add(
                F.lit(start_date).cast("date"),
                (F.first("_first_offset").over(Window.partitionBy("patient_id")) + F.col("_cum")).cast("int"),
            ),
        )
        .withColumn("discharge_date", F.date_add(F.col("admit_date"), F.col("los_days")))
        .filter(F.col("discharge_date") <= F.lit(end_date).cast("date"))
        .withColumn(
            "encounter_id",
            F.concat(F.lit("E"), F.substring(F.col("patient_id"), 2, 7), F.lit("-"), F.lpad(F.col("enc_seq").cast("string"), 2, "0")),
        )
    )
    return enc.select(
        "encounter_id",
        "patient_id",
        "admit_date",
        "discharge_date",
        "admission_type",
        "discharge_disposition",
        "primary_dx_category",
        "num_diagnoses",
        "num_procedures",
        "num_medications",
        "hba1c_result",
    )


def inject_data_quality_issues(patients: DataFrame, encounters: DataFrame, seed: int = 42):
    """Simulate messy source-system extracts so the Silver layer has real work to do.

    * inconsistent gender coding (``male`` / ``Female`` / ``f``)
    * ~1% duplicated encounter rows (re-sent HL7 messages)
    * ~0.5% encounters with a missing patient_id
    * ~0.3% encounters whose discharge precedes admission (data-entry error)
    """
    messy_patients = patients.withColumn("_r", F.rand(seed + 31)).withColumn(
        "gender",
        F.when((F.col("_r") < 0.05) & (F.col("gender") == "M"), "male")
        .when((F.col("_r") < 0.05) & (F.col("gender") == "F"), "Female")
        .when((F.col("_r") < 0.08) & (F.col("gender") == "F"), " f ")
        .otherwise(F.col("gender")),
    ).drop("_r")

    enc = encounters.withColumn("_r", F.rand(seed + 32))
    enc = enc.withColumn(
        "patient_id", F.when(F.col("_r") < 0.005, F.lit(None).cast("string")).otherwise(F.col("patient_id"))
    ).withColumn(
        "discharge_date",
        F.when((F.col("_r") >= 0.005) & (F.col("_r") < 0.008), F.date_sub(F.col("admit_date"), 2)).otherwise(
            F.col("discharge_date")
        ),
    )
    duplicates = enc.filter(F.col("_r") > 0.99)
    messy_encounters = enc.unionByName(duplicates).drop("_r")
    return messy_patients, messy_encounters
