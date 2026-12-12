# Hospital 30-Day Readmission Risk Prediction on Databricks

End-to-end data engineering, ML and MLOps portfolio project: synthetic EHR data -> Delta Lake medallion architecture -> point-in-time features -> MLflow-tracked model registered in Unity Catalog -> champion/challenger promotion -> batch risk scores -> drift and fairness monitoring. Every module is covered by pytest unit tests and deployed with Declarative Automation Bundles and GitHub Actions.

> All data is synthetic (no PHI). Metrics show the method, not clinical performance.

## Problem
Unplanned 30-day readmissions are costly for patients and hospitals (CMS HRRP penalties). The model predicts, at discharge, each patient's probability of an unplanned readmission within 30 days and assigns High / Medium / Low tiers so care-transition teams can prioritize follow-up.

## Architecture
```
Synthetic EHR JSON -> UC Volume -> Auto Loader -> Bronze -> Silver (+ data-quality gate) -> Gold features (PK) + labels
  -> MLflow training (logreg vs gradient boosting, temporal split) -> UC model registry (@challenger / @champion)
  -> batch scoring -> gold_readmission_risk_scores -> monitoring (PSI drift, subgroup AUC)
CI/CD: GitHub PR -> ruff + pytest -> bundle validate/deploy/run (staging) -> merge -> bundle deploy (prod)
```

## Tech stack
Delta Lake, Unity Catalog (volumes, tables, PK constraints, model registry), Auto Loader, PySpark on serverless, scikit-learn, MLflow 3, Lakeflow Jobs, Declarative Automation Bundles, Databricks CLI, pytest, pytest-cov, ruff, GitHub Actions.

## Repository layout
```
.github/workflows/ci-cd.yml        CI/CD pipeline
hospital_readmission_ml/
  databricks.yml                   bundle: variables + dev / staging / prod targets
  resources/*.job.yml              Lakeflow Job: unit_tests -> train_and_score
  notebooks/readmission_end_to_end documented pipeline (11 phases)
  notebooks/run_unit_tests         pytest runner (job gate)
  src/readmission/                 data_generator, transformations, quality, features, model
  tests/                           pytest suite (22 tests)
  pyproject.toml, requirements-dev.txt
```

## Run it
```bash
cd hospital_readmission_ml
pip install -r requirements-dev.txt && pytest -v          # unit tests (local Spark, needs Java 17)
databricks bundle validate -t dev
databricks bundle deploy -t dev
databricks bundle run readmission_ml_pipeline -t dev
```
Set the `catalog` variable in `databricks.yml` to a catalog you can write to.

## CI/CD setup
Add GitHub secrets `DATABRICKS_HOST`, `DATABRICKS_CLIENT_ID`, `DATABRICKS_CLIENT_SECRET` (service principal OAuth M2M) and optionally GitHub Environments `staging` / `production` with required reviewers.

## Results (synthetic data, 20,000 patients)
| Metric | Value |
| --- | --- |
| Encounters (bronze -> silver) | 49,135 -> 48,278 |
| Eligible index stays / readmission rate | 47,558 / 13.55% |
| Selected model | Logistic regression (gradient boosting was within 0.002 AUC) |
| Holdout ROC-AUC / PR-AUC / Brier | 0.710 / 0.233 / 0.094 |
| Recall in top 10% riskiest | 23.7% |
