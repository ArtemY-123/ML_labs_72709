# Football player transfer fee prediction

**Artem Yuhai · 72709**

The project estimates the fee for a proposed paid move when the date and clubs are known. It uses actual recorded fees in euros as labels. The main question is whether a learned adjustment can improve on the player's most recent Transfermarkt valuation.

## Open the project

Unzip the project and open `football_transfer_value.ipynb` in Jupyter or PyCharm. The notebook already contains the tables, figures, conclusions and a worked example. The last cell lets you enter a hypothetical player's age, past valuation and recent performance to obtain a fee estimate.

To rerun locally, use Python 3.14 for the tested package versions. From the extracted folder run:

```sh
python -m pip install -r requirements.txt
python -m pip install jupyterlab
python -m jupyterlab football_transfer_value.ipynb
```

In Google Colab, upload the notebook using **File → Upload notebook**. Upload `paid_transfers.csv.gz` into the session's Files pane and select **Runtime → Run all**. With internet access, the notebook can also fetch the original 211 MB database and build the table if the CSV is absent. The packaged CSV allows training offline once dependencies are installed. Rerunning writes new outputs to `results/`.

## Dataset and experiment

The July 2026 snapshot contains 16,478 positive-fee transfer records in the study period. The project keeps 15,389 transfers involving 9,223 players with a positive valuation published in the 365 days before the move. The source transfer table does not identify loan status, so positive-fee loan moves may be included. Free transfers and undisclosed fees fall outside the evaluation.

| Period | Dates | Transfers | Use |
| --- | --- | ---: | --- |
| Training | July 2013–June 2022 | 7,172 | Fit candidate models |
| Validation | July 2022–June 2024 | 3,680 | Select by lowest MAE in euros |
| Test | July 2024–June 2026 | 4,537 | Evaluate the selected model and benchmarks |

Inputs cover the last published valuation, its age in days, player age, selling and buying clubs, transfer date, and recorded minutes, appearances, goals and assists in the previous 365 days. The notebook contains the SQL that constructs these inputs from four source tables. Matches on the transfer date and later valuations are excluded. Zero appearances can reflect incomplete competition coverage.

[Original dataset and coverage notes](https://github.com/dcaribou/transfermarkt-datasets)

## Results

Gradient boosting had the lowest validation MAE at €2.052m. Random forest followed at €2.067m. The previous valuation benchmark scored €2.149m. The selected model was then refitted on training and validation together.

| Method | Test MAE | Test RMSE | Test R² |
| --- | ---: | ---: | ---: |
| Historical median fee | €4.384m | €10.223m | −0.118 |
| Previous market value | €1.952m | €4.097m | 0.820 |
| Gradient boosting | €1.970m | €4.454m | 0.788 |

The valuation benchmark had the smallest test error. The learned adjustment improved validation MAE, but its test MAE was about €17,900 higher per deal. For the 586 test transfers above €10m, gradient boosting underestimated the recorded fee by €4.93m on average. These results apply to the historical, disclosed-fee cohort. A single deal can differ substantially from the estimate.

## Project files

| File | Contents |
| --- | --- |
| `football_transfer_value.ipynb` | Executed analysis, model comparison and editable prediction example |
| `paid_transfers.csv.gz` | Prepared modeling table, one row per eligible transfer |
| `requirements.txt` | Package versions used for the run and saved model |
| `results/fee_model.joblib` | Fitted estimator and preprocessing, used by the notebook's prediction function |
| `results/*metrics.csv` | Validation and test metrics |
| `results/test_predictions.csv` | Recorded fee, previous valuation, prediction and error for every test transfer |
| `results/fee_band_errors.csv` | Prediction errors by realized fee group |
| `results/*.png` | Training fee distribution and held-out predictions |
