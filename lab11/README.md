# Lab 11 · Robust, secure and responsible AI

Artem Yuhai · 72709

## Run the experiments

From the repository root, use Python 3.11 and run the following commands. The first Adult run downloads the public CSV. To use an offline copy, add `--adult path/to/adult-census.csv`. The football script reads the data, model and reference predictions in [individual_project](../individual_project).

```sh
python -m pip install -r lab11/requirements.txt
python lab11/digits.py
python lab11/fairness.py
python lab11/football.py
```

## 1. Image corruption

A multiclass logistic regression learned to classify 8 × 8 grayscale digits. Pixel intensities were divided by 16. A stratified split with seed 42 provided 1,347 training and 450 test images. The same test images and noise draws were used at every severity. Blur uses a Gaussian kernel with reflected edges and its standard deviation in pixels as the radius parameter.

![Accuracy by corruption severity](robustness.png)

Clean accuracy was 96.22%. With noise at 0.20 it fell to 91.78%. A blur radius of two pixels reduced accuracy to 21.56%. Two pixels cover a large part of each stroke at this resolution. Halving brightness reduced accuracy to 78.44%. The small increase at noise 0.05 represents three additional correct predictions on this particular test set. [All severity levels](corruptions.csv)

## 2. Clean and certified robust accuracy

This section covers a defensive alternative. The manual's empirical FGSM evaluation and 50/50 adversarial-training experiment are incomplete.

Both fits use clean training images. The baseline uses L2 regularization and the second classifier uses L1 regularization. For each test digit, we lower-bound its true class's logit margin over each competitor by subtracting the perturbation radius multiplied by the L1 distance between the two weight vectors. A digit counts as certified correct if every lower bound stays positive. The denominator includes all 450 test digits. This conservative bound allows the full perturbation box, including values outside the valid pixel range.

| Maximum pixel change | Baseline certified | Sparse certified |
|---:|---:|---:|
| 0.00 | 96.22% | 96.22% |
| 0.01 | 94.67% | 94.67% |
| 0.02 | 92.44% | 93.11% |
| 0.05 | 81.11% | 83.33% |
| 0.10 | 46.22% | 51.11% |

At radius 0.10, the sparse fit certified 230 digits compared with 208 for the baseline. Both classified 433 clean digits correctly. [Certificate measurements](certificates.csv)

## 3. Adult income fairness

The positive class is annual income above $50,000. Sex and race were held out of the features and used to audit validation and test predictions. We fitted imputation, scaling and category encoding on the training partition. Of the 48,842 records, 14,653 were reserved for testing. Of the remainder, 20% were reserved for validation. Both splits were stratified by outcome with seed 42.

The mitigation reweights the positive income class at training time. We compared six weights on validation, retaining candidates within two percentage points of baseline accuracy. We selected the smallest worst gap across both attributes and metrics, breaking ties by validation accuracy. A weight of 1.25 won. All groups use the same prediction threshold.

| Test metric | Baseline | Reweighted |
|---|---:|---:|
| Overall accuracy | 85.47% | 85.22% |
| Sex demographic parity difference | 17.05 pp | 19.21 pp |
| Sex equalized odds difference | 8.93 pp | 9.47 pp |
| Race demographic parity difference | 16.40 pp | 19.74 pp |
| Race equalized odds difference | 24.14 pp | 32.00 pp |

Demographic parity difference is the range of group positive prediction rates. Equalized odds difference is the larger of the ranges of true-positive rates and false-positive rates. Each comparison is within one attribute. The baseline's worst validation gap fell from 27.78 to 25.00 percentage points under reweighting, but the corresponding test gap rose from 24.14 to 32.00 points. For the race category labelled “Other,” only 14 test records had a positive label, so one additional correct positive changes its TPR by 7.14 percentage points. The held-out evidence does not support adopting this mitigation.

[Per-group counts, accuracy, positive rate, TPR and FPR](fairness_groups.csv) · [Test gaps](fairness_gaps.csv) · [Validation results](weight_selection.csv)

## 4–6. Documentation and individual project

The [model card](model_card.md) describes intended use, data and ethical limitations. The [football hardening notes](project_hardening.md) cover corruption tests, error slices, the applied fix and simulated bit flips in the individual project's quantized tree leaves.
