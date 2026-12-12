"""Hospital 30-day readmission risk prediction package.

Modules
-------
data_generator   Synthetic, deterministic EHR data (patients and inpatient encounters).
transformations  Bronze -> Silver cleaning and standardization.
quality          Declarative data-quality expectations.
features         Gold layer: readmission label + point-in-time correct features.
model            scikit-learn pipeline, evaluation metrics, drift and promotion logic.
"""

__version__ = "1.0.0"
