# Credit Risk Scorecard: Probability of Default & Expected Loss

A bank-style credit scorecard that predicts the probability of default (PD), converts it into a points-based credit score, benchmarks it against XGBoost, and estimates portfolio Expected Loss.

## Key questions
- Which borrower characteristics best separate good and bad loans?
- Can a transparent WoE logistic-regression scorecard compete with a machine-learning model?
- How does Expected Loss vary across score bands, and where should the approval cut-off be?

## Methods
| Step | What it does |
|---|---|
| Feature selection | Weight of Evidence (WoE) binning and Information Value (IV); features with IV ≥ 0.02 kept |
| Scorecard | Logistic regression on WoE features, scaled to points (600 = 50:1 odds, 20 points to double the odds) |
| Benchmark | XGBoost on one-hot encoded features |
| Validation | AUC, Gini and KS on a 30% hold-out test set |
| Expected Loss | EL = PD × LGD × EAD (LGD = 45%, Basel foundation-IRB senior unsecured) |
| Cut-off | Approval rate vs default rate of approved loans |

## Results
_Add your key numbers and charts after running the notebook._

![ROC curves](results/roc_curves.png)
![Score distribution](results/score_distribution.png)

## Project structure
```
credit-risk-scorecard/
├── notebooks/credit_scorecard.ipynb   # full analysis, run top to bottom
├── src/credit_models.py               # WoE/IV, scorecard scaling, metrics, expected loss
├── results/                           # charts + scorecard points table
├── data/                              # downloaded data (not committed)
└── requirements.txt
```

## How to run
```
pip install -r requirements.txt
python -m notebook
```
Open `notebooks/credit_scorecard.ipynb` and choose **Run → Run All Cells**.

## Limitations & next steps
- Small dataset (1,000 loans); LGD is assumed rather than modelled
- No reject inference (only approved applicants are observed)
- Next: Lending Club data, PSI/CSI stability monitoring, PD calibration

## Data
German Credit dataset (UCI Machine Learning Repository / OpenML `credit-g`), loaded with `sklearn.datasets.fetch_openml`.
