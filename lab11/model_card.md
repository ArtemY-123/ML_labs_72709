# Model card

| Model | Intended use | Data and evaluation | Measured performance |
|---|---|---|---|
| Digit classifiers | Study image corruption and input stability in a classroom setting | Scikit-learn handwritten digits, 1,797 grayscale images, 10 labels. A seeded stratified split held out 450 images. | Both fits achieved 96.22% clean accuracy. A two-pixel Gaussian blur reduced baseline accuracy to 21.56%. |
| Adult income classifier | Audit differences in predictions and error rates across recorded demographic groups | 48,842 historical Adult records in the scikit-learn MOOC distribution. Models use numerical and categorical features and exclude sex and race. The target is recorded income above $50,000. | Baseline test accuracy was 85.47%. Reweighting reduced accuracy to 85.22% and increased the race equalized odds gap to 32.00 points. |
| Football fee estimator | Estimate the historical fee for a disclosed, paid move given information available before the transfer | Transfermarkt-derived transfer records. The project keeps positive fees with a recent historical valuation. Test dates span July 2024 through June 2026. | Hardened clean MAE was €1.87M over 4,537 transfers and €7.24M for the 586 deals above €10M. |

## Limitations and ethical considerations

Digit results depend on the resolution, writer population and corruption settings. A certificate describes a bounded change to a fixed digit. It gives no guarantee for a different camera, handwriting population or a transformed label.

Adult encodes historical disparities and coarse demographic categories. Occupation and relationship can carry information correlated with excluded attributes. Aggregate accuracy hides group errors, and a group with few positive examples has an uncertain TPR. These results cover sex and race separately. Intersectional groups and present-day income distributions would require additional evaluation. The model is suitable for a classroom audit. Individual employment, credit or eligibility decisions lie outside its intended use. The repository publishes aggregate audit outputs.

Football fees reflect negotiations, contract terms, add-ons and selective disclosure. The fallback was evaluated by masking valuations among deals that originally had one. Naturally missing valuations may follow a different pattern. A point estimate has no per-player uncertainty interval. The test period had already been analysed in the original project, so a later season would provide a stronger independent check. A transfer fee estimates the price of a recorded transaction and should never be interpreted as a person's intrinsic worth.

## Data sources

- [Scikit-learn digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)
- [UCI Adult](https://doi.org/10.24432/C5XW20) and [the CSV used for this audit](https://github.com/INRIA/scikit-learn-mooc/blob/main/datasets/adult-census.csv)
- [Individual project and data preparation](../individual_project) and [Transfermarkt dataset documentation](https://github.com/dcaribou/transfermarkt-datasets)
