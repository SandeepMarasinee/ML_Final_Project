"""Supervised RUL models for C-MAPSS. Usage: python models.py [FD001 ...]"""
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             precision_score, r2_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, GroupKFold,
                                     RandomizedSearchCV)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fuzzy import TSKFuzzyRegressor
from import_dataset import load_dataset

OUT_DIR = Path(__file__).resolve().parent / "modeling_outputs"
OUT_DIR.mkdir(exist_ok=True)
SEED = 0

RUL_CAP = 125
FAIL_WINDOW = 30
MEAN_WINDOW = 10
SLOPE_WINDOW = 20
TUNE_STRIDE = 3
FIS_INPUTS = 8
N_FOLDS = 5

SETTINGS = ["op_setting_1", "op_setting_2", "op_setting_3"]
SENSORS = ["sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_8",
           "sensor_9", "sensor_11", "sensor_12", "sensor_13", "sensor_14",
           "sensor_15", "sensor_17", "sensor_20", "sensor_21"]

REG_MODELS = ["Linear regression", "Ridge regression", "Random forest",
              "TSK fuzzy (FIS)"]
CLF_MODELS = ["Logistic regression", "Random forest", "TSK fuzzy (FIS)"]

COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple",
          "tab:brown"]
MODEL_COLOR = {"Linear regression": COLORS[0], "Ridge regression": COLORS[3],
               "Logistic regression": COLORS[0], "Random forest": COLORS[2],
               "TSK fuzzy (FIS)": COLORS[1]}

summary_lines = []


def log(text=""):
    print(text, flush=True)
    summary_lines.append(text)


def header(text):
    log()
    log(text)


def save(fig, name):
    fig.savefig(OUT_DIR / name, dpi=130, bbox_inches="tight")
    plt.close(fig)
    log(f"saved {name}")


def regime_key(df):
    r = df[SETTINGS].round({"op_setting_1": 0, "op_setting_2": 2,
                            "op_setting_3": 0})
    return r.astype(str).agg("|".join, axis=1)


def rolling_features(df):
    """Rolling mean and least-squares slope of each sensor, per engine."""
    g = df.groupby("unit_number", sort=False)
    means = g[SENSORS].transform(
        lambda s: s.rolling(MEAN_WINDOW, min_periods=1).mean())
    means.columns = [f"mean_{s}" for s in SENSORS]

    t = df["time_in_cycles"].astype(float)
    parts = pd.DataFrame({"t": t, "tt": t * t, "one": 1.0,
                          "unit_number": df["unit_number"]})
    for s in SENSORS:
        parts[s] = df[s]
        parts[f"t*{s}"] = t * df[s]
    sums = (parts.groupby("unit_number", sort=False)
            .rolling(SLOPE_WINDOW, min_periods=2).sum()
            .reset_index(level=0, drop=True).sort_index())
    n = sums["one"]
    denom = n * sums["tt"] - sums["t"] ** 2
    slopes = pd.DataFrame({f"slope_{s}": (n * sums[f"t*{s}"] - sums["t"] * sums[s])
                           / denom for s in SENSORS}, index=df.index).fillna(0.0)
    return pd.concat([means, slopes, df[["time_in_cycles"]]], axis=1)


def build_dataset(name):
    train, test, rul = load_dataset(name)
    train, test = train.copy(), test.copy()
    tr_key, te_key = regime_key(train), regime_key(test)
    stats = train.groupby(tr_key)[SENSORS].agg(["mean", "std"])
    for df, key in ((train, tr_key), (test, te_key)):
        mu = stats.xs("mean", axis=1, level=1).loc[key].to_numpy()
        sd = stats.xs("std", axis=1, level=1).loc[key].to_numpy()
        df[SENSORS] = (df[SENSORS].to_numpy() - mu) / sd

    X_train = rolling_features(train)
    rul_train = (train.groupby("unit_number")["time_in_cycles"].transform("max")
                 - train["time_in_cycles"])
    X_test_all = rolling_features(test)
    last = test.groupby("unit_number")["time_in_cycles"].idxmax()
    X_test = X_test_all.loc[last.to_numpy()].reset_index(drop=True)
    y_test = rul["RUL"].to_numpy()

    tune_mask = (train.groupby("unit_number").cumcount() % TUNE_STRIDE == 0).to_numpy()
    return {
        "name": name,
        "X": X_train, "y_reg": rul_train.clip(upper=RUL_CAP).to_numpy(),
        "y_clf": (rul_train <= FAIL_WINDOW).astype(int).to_numpy(),
        "groups": train["unit_number"].to_numpy(), "tune": tune_mask,
        "X_test": X_test, "y_test": y_test,
        "y_test_clf": (y_test <= FAIL_WINDOW).astype(int),
    }


def nasa_score(y_true, y_pred):
    """PHM08 scoring function: late predictions are penalized more."""
    d = np.asarray(y_pred) - np.asarray(y_true)
    return float(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1).sum())


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def regression_metrics(y_true, y_pred):
    return {"RMSE": rmse(y_true, y_pred),
            "RMSE (true capped)": rmse(np.minimum(y_true, RUL_CAP), y_pred),
            "MAE": mean_absolute_error(y_true, y_pred),
            "R2": r2_score(y_true, y_pred),
            "NASA score": nasa_score(y_true, y_pred)}


def classification_metrics(y_true, label, score):
    return {"Accuracy": accuracy_score(y_true, label),
            "Precision": precision_score(y_true, label, zero_division=0),
            "Recall": recall_score(y_true, label, zero_division=0),
            "F1": f1_score(y_true, label, zero_division=0),
            "ROC-AUC": roc_auc_score(y_true, score)}


def run_dataset(name):
    header(f"{name}")
    t0 = time.time()
    d = build_dataset(name)
    X, Xt = d["X"], d["X_test"]
    cv = GroupKFold(n_splits=N_FOLDS)
    tm = d["tune"]
    Xtune, ytune_r, ytune_c, gtune = (X[tm], d["y_reg"][tm], d["y_clf"][tm],
                                      d["groups"][tm])
    log(f"  train rows {len(X):,} ({len(np.unique(d['groups']))} engines), "
        f"{X.shape[1]} features; tuning rows {tm.sum():,}; "
        f"test engines {len(Xt)} ({d['y_test_clf'].sum()} fail within "
        f"{FAIL_WINDOW} cycles)")

    corr = X.corrwith(pd.Series(d["y_reg"], index=X.index),
                      method="spearman").abs().sort_values(ascending=False)
    fis_cols = corr.index[:FIS_INPUTS].tolist()
    log(f"  FIS inputs ({FIS_INPUTS}): {fis_cols}")

    tuning = {}
    ridge = GridSearchCV(
        make_pipeline(StandardScaler(), Ridge()),
        {"ridge__alpha": np.logspace(-3, 4, 15)},
        scoring="neg_root_mean_squared_error", cv=cv, n_jobs=-1)
    ridge.fit(Xtune, ytune_r, groups=gtune)
    tuning["ridge"] = ridge

    logit = GridSearchCV(
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        {"logisticregression__C": np.logspace(-3, 2, 11),
         "logisticregression__class_weight": [None, "balanced"]},
        scoring="f1", cv=cv, n_jobs=-1)
    logit.fit(Xtune, ytune_c, groups=gtune)
    tuning["logit"] = logit

    rf_space = {"n_estimators": randint(100, 401),
                "max_depth": [None, 8, 12, 16, 24],
                "min_samples_leaf": randint(1, 31),
                "max_features": ["sqrt", 0.33, 0.5, 1.0]}
    rf_reg = RandomizedSearchCV(
        RandomForestRegressor(random_state=SEED, n_jobs=1), rf_space,
        n_iter=20, scoring="neg_root_mean_squared_error", cv=cv,
        random_state=SEED, n_jobs=-1)
    rf_reg.fit(Xtune, ytune_r, groups=gtune)
    tuning["rf_reg"] = rf_reg

    rf_clf = RandomizedSearchCV(
        RandomForestClassifier(random_state=SEED, n_jobs=1),
        {**rf_space, "class_weight": [None, "balanced", "balanced_subsample"]},
        n_iter=20, scoring="f1", cv=cv, random_state=SEED, n_jobs=-1)
    rf_clf.fit(Xtune, ytune_c, groups=gtune)
    tuning["rf_clf"] = rf_clf

    fis = GridSearchCV(
        TSKFuzzyRegressor(seed=SEED),
        {"n_rules": list(range(2, 13)), "m": [1.5, 2.0, 2.5]},
        scoring="neg_root_mean_squared_error", cv=cv, n_jobs=-1)
    fis.fit(Xtune[fis_cols], ytune_r, groups=gtune)
    tuning["fis"] = fis

    ols_cv = -np.mean([
        rmse(ytune_r[va], make_pipeline(StandardScaler(), LinearRegression())
             .fit(Xtune.iloc[tr], ytune_r[tr]).predict(Xtune.iloc[va]))
        for tr, va in cv.split(Xtune, ytune_r, gtune)])

    log("  Best hyperparameters (5-fold GroupKFold):")
    log(f"    Linear regression: CV RMSE {-ols_cv:.2f}")
    for key, label, unit in [("ridge", "Ridge regression", "RMSE"),
                             ("rf_reg", "RF regressor", "RMSE"),
                             ("fis", "TSK fuzzy (FIS)", "RMSE"),
                             ("logit", "Logistic regression", "F1"),
                             ("rf_clf", "RF classifier", "F1")]:
        s = tuning[key]
        score = -s.best_score_ if unit == "RMSE" else s.best_score_
        params = {k.split("__")[-1]: (float(round(v, 4)) if isinstance(v, float) else v)
                  for k, v in s.best_params_.items()}
        log(f"    {label:<19}: {params}; CV {unit} {score:.3f}")
        pd.DataFrame(s.cv_results_).to_csv(OUT_DIR / f"tuning_{name}_{key}.csv",
                                           index=False)

    y, yc = d["y_reg"], d["y_clf"]
    reg = {
        "Linear regression": make_pipeline(StandardScaler(), LinearRegression()).fit(X, y),
        "Ridge regression": ridge.best_estimator_.fit(X, y),
        "Random forest": rf_reg.best_estimator_.set_params(n_jobs=-1).fit(X, y),
        "TSK fuzzy (FIS)": fis.best_estimator_.fit(X[fis_cols], y),
    }
    preds = {}
    for m, model in reg.items():
        Xin = Xt[fis_cols] if m == "TSK fuzzy (FIS)" else Xt
        preds[m] = np.clip(model.predict(Xin), 0, RUL_CAP)
    clf = {"Logistic regression": logit.best_estimator_.fit(X, yc),
           "Random forest": rf_clf.best_estimator_.set_params(n_jobs=-1).fit(X, yc)}
    scores = {m: c.predict_proba(Xt)[:, 1] for m, c in clf.items()}
    labels = {m: c.predict(Xt) for m, c in clf.items()}
    scores["TSK fuzzy (FIS)"] = -preds["TSK fuzzy (FIS)"]
    labels["TSK fuzzy (FIS)"] = (preds["TSK fuzzy (FIS)"] <= FAIL_WINDOW).astype(int)

    reg_rows = [{"dataset": name, "model": m,
                 **regression_metrics(d["y_test"], preds[m])} for m in REG_MODELS]
    clf_rows = [{"dataset": name, "model": m,
                 **classification_metrics(d["y_test_clf"], labels[m], scores[m])}
                for m in CLF_MODELS]
    log("  Test set - regression (RUL):")
    log(pd.DataFrame(reg_rows).drop(columns="dataset").set_index("model")
        .round(3).to_string())
    log(f"  Test set - classification (fails within {FAIL_WINDOW} cycles):")
    log(pd.DataFrame(clf_rows).drop(columns="dataset").set_index("model")
        .round(3).to_string())

    plot_tuning(name, tuning, ols_cv)
    importances = pd.Series(reg["Random forest"].feature_importances_,
                            index=X.columns).sort_values(ascending=False)
    log("  Top random-forest features: " + ", ".join(
        f"{k} ({v:.3f})" for k, v in importances.head(6).items()))
    if name == "FD001":
        plot_importance(name, importances)
        describe_fis(name, reg["TSK fuzzy (FIS)"], X[fis_cols])
    log(f"  ({time.time() - t0:.0f} s)")
    return {"reg": reg_rows, "clf": clf_rows, "preds": preds, "scores": scores,
            "y_test": d["y_test"], "y_test_clf": d["y_test_clf"]}


def plot_tuning(name, tuning, ols_cv):
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.4))
    r = pd.DataFrame(tuning["ridge"].cv_results_)
    axes[0].plot(r.param_ridge__alpha.astype(float), -r.mean_test_score,
                 color=MODEL_COLOR["Ridge regression"], marker="o", markersize=4)
    axes[0].axhline(-ols_cv, color="gray", linestyle="--", linewidth=1,
                    label="OLS")
    axes[0].legend()
    axes[0].set_xscale("log")
    axes[0].set_xlabel("alpha")
    axes[0].set_ylabel("CV RMSE")
    axes[0].set_title("Ridge regression")

    r = pd.DataFrame(tuning["logit"].cv_results_)
    cw_col = r.param_logisticregression__class_weight
    for cw, ls in [(None, "-"), ("balanced", "--")]:
        sub = r[cw_col.isna()] if cw is None else r[cw_col == cw]
        axes[1].plot(sub.param_logisticregression__C.astype(float),
                     sub.mean_test_score, color=MODEL_COLOR["Logistic regression"],
                     linestyle=ls, marker="o", markersize=4,
                     label=f"class_weight={cw}")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("C (inverse regularization)")
    axes[1].set_ylabel("CV F1")
    axes[1].set_title("Logistic regression")
    axes[1].legend()

    r = pd.DataFrame(tuning["fis"].cv_results_)
    for mval, ls in zip([1.5, 2.0, 2.5], ["-", "--", ":"]):
        sub = r[r.param_m.astype(float) == mval]
        axes[2].plot(sub.param_n_rules.astype(int), -sub.mean_test_score,
                     color=MODEL_COLOR["TSK fuzzy (FIS)"], linestyle=ls,
                     marker="o", markersize=4, label=f"m = {mval}")
    axes[2].set_xlabel("Number of rules (FCM clusters)")
    axes[2].set_ylabel("CV RMSE")
    axes[2].set_title("TSK fuzzy system")
    axes[2].legend()

    r = pd.DataFrame(tuning["rf_reg"].cv_results_)
    axes[3].scatter(r.param_min_samples_leaf.astype(float), -r.mean_test_score,
                    c=MODEL_COLOR["Random forest"])
    axes[3].set_xlabel("min_samples_leaf")
    axes[3].set_ylabel("CV RMSE")
    axes[3].set_title("Random forest (20 random configs)")
    fig.suptitle(f"{name} hyperparameter tuning", y=1.04)
    fig.tight_layout()
    save(fig, f"M1_tuning_{name}.png")


def plot_importance(name, importances):
    top = importances.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh(top.index, top.values, color=MODEL_COLOR["Random forest"], height=0.6)
    ax.set_xlabel("Impurity-based importance")
    ax.set_title(f"{name} random forest feature importance")
    ax.grid(axis="y", visible=False)
    save(fig, f"M4_rf_importance_{name}.png")


def describe_fis(name, fis, Xf):
    """Print the rule base in words and plot the membership functions."""
    C = fis.centers_original_units()
    S = fis.sigmas_original_units()
    out = fis.rule_output_at_center()
    edges = Xf.quantile([0.2, 0.4, 0.6, 0.8])
    names = ["VERY LOW", "LOW", "MEDIUM", "HIGH", "VERY HIGH"]
    log(f"  FIS rules ({fis.n_rules} rules, m={fis.m}):")
    order = np.argsort(-out)
    for rank, i in enumerate(order, 1):
        terms = []
        for j, col in enumerate(Xf.columns):
            lvl = names[int(np.searchsorted(edges[col].to_numpy(), C[i, j]))]
            terms.append(f"{col} is {lvl}")
        log(f"    R{rank}: IF " + " AND ".join(terms))
        log(f"        THEN RUL ~ {out[i]:.0f}")

    cols = list(Xf.columns)
    ncols = 4
    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 2.6 * nrows))
    palette = plt.get_cmap("Blues")(np.linspace(0.35, 0.95, fis.n_rules))
    rank_of = {i: r for r, i in enumerate(order, 1)}
    for j, (ax, col) in enumerate(zip(axes.flat, cols)):
        xs = np.linspace(Xf[col].quantile(0.005), Xf[col].quantile(0.995), 300)
        for i in order:
            ax.plot(xs, np.exp(-0.5 * ((xs - C[i, j]) / S[i, j]) ** 2),
                    color=palette[rank_of[i] - 1], linewidth=1.6,
                    label=f"R{rank_of[i]} ({out[i]:.0f})")
        ax.set_title(col)
        ax.set_ylim(0, 1.05)
    for ax in axes.flat[len(cols):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.suptitle(f"{name} FIS membership functions", y=1.02)
    fig.tight_layout(rect=(0, 0, 0.9, 1))
    fig.legend(handles, labels, loc="center right", fontsize=8,
               title="Rule (RUL at center)", title_fontsize=8)
    save(fig, f"M5_fis_membership_{name}.png")


def plot_predictions(results):
    names = list(results)
    fig, axes = plt.subplots(len(names), len(REG_MODELS),
                             figsize=(3.4 * len(REG_MODELS), 3.1 * len(names)),
                             squeeze=False, sharex="row", sharey="row")
    for r, ds in enumerate(names):
        res = results[ds]
        lim = max(res["y_test"].max(), RUL_CAP) * 1.05
        for c, m in enumerate(REG_MODELS):
            ax = axes[r, c]
            ax.plot([0, lim], [0, lim], color="gray", linewidth=1)
            ax.axhline(RUL_CAP, color="lightgray", linewidth=1, linestyle="--")
            ax.scatter(res["y_test"], res["preds"][m], s=12, color=MODEL_COLOR[m],
                       edgecolor="white", linewidth=0.5)
            e = rmse(res["y_test"], res["preds"][m])
            ax.set_title(f"{ds} {m}\nRMSE={e:.1f}", fontsize=9)
            if r == len(names) - 1:
                ax.set_xlabel("True RUL")
            if c == 0:
                ax.set_ylabel("Predicted RUL")
    fig.suptitle("Predicted vs true RUL (test set)", y=1.0)
    fig.tight_layout()
    save(fig, "M2_pred_vs_true.png")


def plot_roc(results):
    names = list(results)
    fig, axes = plt.subplots(1, len(names), figsize=(3.8 * len(names), 3.6),
                             squeeze=False)
    for ax, ds in zip(axes[0], names):
        res = results[ds]
        ax.plot([0, 1], [0, 1], color="gray", linewidth=1)
        for m in CLF_MODELS:
            fpr, tpr, _ = roc_curve(res["y_test_clf"], res["scores"][m])
            auc = roc_auc_score(res["y_test_clf"], res["scores"][m])
            ax.plot(fpr, tpr, color=MODEL_COLOR[m], label=f"{m} ({auc:.3f})")
        ax.set_title(ds)
        ax.set_xlabel("False positive rate")
        ax.legend(loc="lower right", fontsize=7)
    axes[0, 0].set_ylabel("True positive rate")
    fig.suptitle(f"ROC curves (fail within {FAIL_WINDOW} cycles)", y=1.03)
    fig.tight_layout()
    save(fig, "M3_roc.png")


def plot_comparison(reg_df, clf_df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
    for ax, df, models, metric in [(axes[0], reg_df, REG_MODELS, "RMSE"),
                                   (axes[1], clf_df, CLF_MODELS, "F1")]:
        pivot = df.pivot(index="dataset", columns="model", values=metric)[models]
        x = np.arange(len(pivot))
        w = 0.8 / len(models)
        for i, m in enumerate(models):
            vals = pivot[m].to_numpy()
            bars = ax.bar(x + (i - (len(models) - 1) / 2) * w, vals, w * 0.9,
                          color=MODEL_COLOR[m], label=m)
            ax.bar_label(bars, fmt="%.2f" if metric == "F1" else "%.1f",
                         fontsize=6.5, padding=2)
        ax.set_xticks(x, pivot.index)
        ax.set_ylabel(f"Test {metric}")
        ax.legend(ncol=2, loc="upper left", fontsize=7)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.2)
    axes[0].set_title("Test RMSE")
    axes[1].set_title("Test F1")
    fig.tight_layout()
    save(fig, "M6_model_comparison.png")


def main(datasets):
    results = {ds: run_dataset(ds) for ds in datasets}
    reg_df = pd.DataFrame([r for v in results.values() for r in v["reg"]])
    clf_df = pd.DataFrame([r for v in results.values() for r in v["clf"]])
    reg_df.to_csv(OUT_DIR / "results_regression.csv", index=False)
    clf_df.to_csv(OUT_DIR / "results_classification.csv", index=False)

    header("Comparison (test set)")
    log("  RMSE (true RUL, uncapped):")
    log(reg_df.pivot(index="model", columns="dataset", values="RMSE")
        .loc[REG_MODELS].round(2).to_string())
    log("  NASA score:")
    log(reg_df.pivot(index="model", columns="dataset", values="NASA score")
        .loc[REG_MODELS].round(0).to_string())
    log("  F1, fails within 30 cycles:")
    log(clf_df.pivot(index="model", columns="dataset", values="F1")
        .loc[CLF_MODELS].round(3).to_string())
    log("  ROC-AUC:")
    log(clf_df.pivot(index="model", columns="dataset", values="ROC-AUC")
        .loc[CLF_MODELS].round(3).to_string())

    plot_predictions(results)
    plot_roc(results)
    plot_comparison(reg_df, clf_df)
    (OUT_DIR / "modeling_summary.txt").write_text("\n".join(summary_lines),
                                                  encoding="utf-8")
    print("outputs saved to", OUT_DIR)


if __name__ == "__main__":
    chosen = sys.argv[1:] or ["FD001", "FD002", "FD003", "FD004"]
    main(chosen)
