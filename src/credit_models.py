"""
Credit risk scorecard toolkit.

- Weight of Evidence (WoE) / Information Value (IV) feature analysis
- WoE logistic-regression scorecard with points scaling (PDO method)
- Model metrics used in credit risk: AUC, Gini, KS
- Expected Loss: EL = PD x LGD x EAD
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def load_german_credit():
    """
    German Credit dataset (UCI / OpenML 'credit-g'): 1,000 loan applicants,
    20 features, target 'good' or 'bad' credit risk.
    Returns a DataFrame with a binary column `default` (1 = bad).
    """
    from sklearn.datasets import fetch_openml

    df = fetch_openml("credit-g", version=1, as_frame=True).frame
    df["default"] = (df["class"] == "bad").astype(int)
    df = df.drop(columns="class")
    for c in df.select_dtypes("category").columns:
        df[c] = df[c].astype(str)
    return df


# ----------------------------------------------------------------------
# Weight of Evidence / Information Value
# ----------------------------------------------------------------------
def _bin_feature(x, n_bins=5):
    """Quantile-bin numeric features; leave categorical features as they are."""
    if pd.api.types.is_numeric_dtype(x) and x.nunique() > n_bins:
        return pd.qcut(x, q=n_bins, duplicates="drop").astype(str)
    return x.astype(str)


def woe_table(df, feature, target="default", n_bins=5):
    """WoE and IV for each bin of one feature. WoE = ln(%good / %bad)."""
    binned = _bin_feature(df[feature], n_bins)
    t = pd.crosstab(binned, df[target])
    t.columns = ["good", "bad"]
    t = t + 0.5                                  # smoothing: avoid log(0)
    t["dist_good"] = t["good"] / t["good"].sum()
    t["dist_bad"] = t["bad"] / t["bad"].sum()
    t["woe"] = np.log(t["dist_good"] / t["dist_bad"])
    t["iv"] = (t["dist_good"] - t["dist_bad"]) * t["woe"]
    t["bad_rate"] = t["bad"] / (t["good"] + t["bad"])
    t.index.name = feature
    return t


def iv_summary(df, target="default", n_bins=5):
    """Information Value of every feature, with the usual strength labels."""
    rows = []
    for f in df.columns.drop(target):
        iv = woe_table(df, f, target, n_bins)["iv"].sum()
        strength = ("Useless" if iv < 0.02 else "Weak" if iv < 0.1 else
                    "Medium" if iv < 0.3 else "Strong" if iv < 0.5 else "Suspicious")
        rows.append({"Feature": f, "IV": iv, "Predictive power": strength})
    return pd.DataFrame(rows).sort_values("IV", ascending=False).reset_index(drop=True)


class WoETransformer:
    """Learn WoE values on training data and apply them to any dataset."""

    def __init__(self, features, target="default", n_bins=5):
        self.features, self.target, self.n_bins = features, target, n_bins

    def fit(self, df):
        self.maps_, self.edges_ = {}, {}
        for f in self.features:
            x = df[f]
            if pd.api.types.is_numeric_dtype(x) and x.nunique() > self.n_bins:
                _, edges = pd.qcut(x, q=self.n_bins, retbins=True, duplicates="drop")
                edges[0], edges[-1] = -np.inf, np.inf
                self.edges_[f] = edges
            tmp = pd.DataFrame({"bin": self._bin(f, x), "y": df[self.target]})
            t = pd.crosstab(tmp["bin"], tmp["y"]) + 0.5
            t.columns = ["good", "bad"]
            self.maps_[f] = np.log((t["good"] / t["good"].sum()) /
                                   (t["bad"] / t["bad"].sum()))
        return self

    def _bin(self, f, x):
        if f in self.edges_:
            return pd.cut(x, self.edges_[f]).astype(str)
        return x.astype(str)

    def transform(self, df):
        out = pd.DataFrame(index=df.index)
        for f in self.features:
            out[f] = self._bin(f, df[f]).map(self.maps_[f]).fillna(0.0)
        return out


# ----------------------------------------------------------------------
# Scorecard scaling
# ----------------------------------------------------------------------
def score_from_pd(pd_, base_score=600, base_odds=50, pdo=20):
    """
    Convert PD to a credit score.
    base_score points = good:bad odds of base_odds; every `pdo` points doubles the odds.
    """
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)
    pd_ = np.clip(pd_, 1e-6, 1 - 1e-6)
    return offset + factor * np.log((1 - pd_) / pd_)


def scorecard_points(model, woe, base_score=600, base_odds=50, pdo=20):
    """Points awarded for every bin of every feature (the 'scorecard' itself)."""
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)
    n = len(woe.features)
    b0 = model.intercept_[0]
    rows = []
    for f, beta in zip(woe.features, model.coef_[0]):
        for bin_, w in woe.maps_[f].items():
            # logit(PD) = b0 + sum(beta * woe); score = offset - factor * logit(PD)
            pts = -(beta * w + b0 / n) * factor + offset / n
            rows.append({"Feature": f, "Bin": bin_, "WoE": w, "Points": round(pts)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------
def credit_metrics(y_true, pd_pred):
    """AUC, Gini (= 2*AUC - 1) and KS statistic."""
    auc = roc_auc_score(y_true, pd_pred)
    fpr, tpr, _ = roc_curve(y_true, pd_pred)
    return {"AUC": auc, "Gini": 2 * auc - 1, "KS": np.max(tpr - fpr)}


# ----------------------------------------------------------------------
# Expected loss
# ----------------------------------------------------------------------
def expected_loss(pd_, ead, lgd=0.45):
    """EL = PD x LGD x EAD. 45% LGD is the Basel foundation-IRB value for senior unsecured loans."""
    return np.asarray(pd_) * lgd * np.asarray(ead)
