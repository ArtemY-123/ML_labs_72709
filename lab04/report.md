# Lab 04 - Data Validation and Feature Engineering

## 1. Objective and dataset

The goal was to build a reproducible pipeline that predicts whether a person's annual income exceeds $50,000. The UCI Adult dataset, loaded through OpenML (Adult, version 2), contains 48,842 records, 14 input features, and one binary target. The experiment compared two logistic regression pipelines using accuracy and the F1-score of the `>50K` class.

## 2. Data quality

Column types passed validation. The checked numerical ranges and categorical levels had zero violations. Missing values appeared in three columns.

| Column | Missing values |
|---|---:|
| Workclass | 2,799 |
| Occupation | 2,809 |
| Native country | 857 |

The raw dataset contained 52 exact duplicate rows and five groups with identical input features but conflicting income labels, covering ten records. Automated checks found zero issues in the 50-row review sample. Manual verification of that sample remains pending. [Validation report](results/validation_report.json) · [Review sample](results/sample_review.csv)

## 3. Preprocessing and modeling

The raw dataset was split 70/30 using stratification and seed 42. Removing 24 exact duplicates from the training partition left 34,165 training rows. The test partition kept all 14,653 rows.

Both pipelines fitted preprocessing on the training data. Numerical columns used median imputation, clipping at the 1st and 99th percentiles, and standardization. Categorical columns used most-frequent imputation and one-hot encoding, with unseen categories ignored during transformation. The engineered pipeline also added `capital_net = capital-gain - capital-loss` and `hours_per_age = hours-per-week / (age - 16)`.

## 4. Test results

| Logistic regression pipeline | Accuracy | F1 for `>50K` |
|---|---:|---:|
| Baseline | 85.40% | 0.6601 |
| Engineered features | 85.78% | 0.6696 |

The two derived features increased test accuracy by 0.38 percentage points and F1 by 0.0095 on this split. The result is specific to this split. Exact duplicates were removed within the training partition, so duplicate records can still cross the split and affect the estimate. The evaluation reports overall performance, leaving subgroup performance unmeasured. [Saved metrics](results/metrics.json)

## 5. Reproducibility

Run these commands from the repository root.

```bash
cd lab04/src
python lab04.py
```

The run writes the fitted [preprocessor](results/preprocessor.joblib), [model pipeline](results/model_pipeline.joblib), and [processed dataset](results/processed_data.joblib). The [generated configuration](results/config.yaml) records the settings and the SHA-256 hash of the processed dataset. The [data card](results/data_card.md) describes the source and dataset limitations.
