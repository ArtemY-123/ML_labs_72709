# Hardening the football transfer fee model

## Baseline and change

The [individual project](../individual_project) predicts a fee by multiplying the previous market valuation by a learned gradient-boosting adjustment. Its largest clean errors were on transfers above €10M. It also depends on a valid valuation to return a fee. The script checks the original prediction for every one of the 4,537 held-out transfers against the repository's published predictions to within half a cent.

For players valued at €10M or more before their transfer, the hardened predictor blends the original model with the last valuation. The known valuation determines eligibility. The realized fee is used only for scoring. We fitted a copy of the original pipeline on transfers before July 2022 and compared 11 blend weights on July 2022–June 2024 transfers with high prior valuations. A weight of 60% on the valuation and 40% on the model minimized validation MAE (€7.83M). The final evaluation uses the repository's fitted pipeline. If a valuation is absent or invalid, a second gradient-boosting model estimates the log fee directly from the remaining features. This fallback was fitted on pre-July 2024 data.

## Held-out error slices

| Realized fee | Deals | Original MAE | Hardened MAE |
|---|---:|---:|---:|
| Up to €1M | 2,017 | €374,158 | €375,255 |
| Above €1M through €10M | 1,934 | €1,733,679 | €1,794,398 |
| Above €10M | 586 | €8,239,890 | €7,238,488 |
| All transfers | 4,537 | €1,969,625 | €1,866,654 |

The most expensive slice improved by €1.00M per transfer (12.2%), while both lower fee bands worsened. Mean signed error on expensive deals moved from −€4.93M to −€4.29M, so substantial underprediction remains. Overall MAE improved 5.2%. The last valuation alone had a published MAE of €1.95M.

## Corrupted valuations

Seed 42 determines a nested set of affected rows at 10% and 30%. One scenario removes the valuation. A second halves it, simulating a stale or misreported input. Targets remain fixed.

| Input scenario | Original coverage | Original MAE on covered rows | Hardened coverage | Hardened MAE |
|---|---:|---:|---:|---:|
| Clean | 4,537 | €1.970M | 4,537 | €1.867M |
| 10% missing | 4,083 | €1.987M | 4,537 | €2.009M |
| 30% missing | 3,176 | €1.915M | 4,537 | €2.318M |
| 10% halved | 4,537 | €2.059M | 4,537 | €1.959M |
| 30% halved | 4,537 | €2.252M | 4,537 | €2.175M |

Under 30% missingness, the fallback produced estimates for all 1,361 affected transfers with MAE of €3.49M. The original model had zero coverage on those rows. The missing-input MAEs in the table therefore have different denominators. A fallback estimate should be identified as such when used.

## Quantized-weight fault simulation

On a copy of the original football model, we quantized the fitted tree leaf outputs to signed 8-bit integers using one symmetric scale. Split rules and the intercept were held fixed. For each of 20 seeds, we selected 22 leaf outputs (about 1%), then simulated each bit position on the same leaves in independent trials. Each trial starts from the clean quantized values. Two metrics capture different effects: MAE in euros and the fraction of estimates within 25% of the recorded fee.

| Condition | Mean MAE | Within 25% |
|---|---:|---:|
| Clean int8 | €1,969,664 | 28.72% |
| Flip bit 0 | €1,969,632 | 28.75% |
| Flip bit 6 | €1,987,975 | 28.57% |
| Flip bit 7 (sign) | €1,992,347 | 28.67% |

Bit 7 increased mean absolute error the most, by about €22,683. Bit 6 produced the lowest within-tolerance rate. The difference illustrates how a few large fee misses can move the euro metric even when few additional deals cross the 25% tolerance boundary.

[Error and coverage by scenario and slice](football_errors.csv) · [Blend-weight selection](football_validation.csv) · [All eight bits and 20 seeds](football_bit_flips.csv)
