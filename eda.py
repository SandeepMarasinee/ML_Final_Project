"""Exploratory data analysis of the C-MAPSS dataset."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from import_dataset import load_dataset

OUT_DIR = Path(__file__).resolve().parent / "eda_outputs"
OUT_DIR.mkdir(exist_ok=True)

DATASETS = ["FD001", "FD002", "FD003", "FD004"]
DESCRIPTION = {
    "FD001": "1 operating condition, 1 fault mode (HPC)",
    "FD002": "6 operating conditions, 1 fault mode (HPC)",
    "FD003": "1 operating condition, 2 fault modes (HPC + Fan)",
    "FD004": "6 operating conditions, 2 fault modes (HPC + Fan)",
}
SETTINGS = ["op_setting_1", "op_setting_2", "op_setting_3"]
SENSORS = [f"sensor_{i}" for i in range(1, 22)]
SENSOR_NAMES = {
    "sensor_1": "T2 fan inlet temp", "sensor_2": "T24 LPC outlet temp",
    "sensor_3": "T30 HPC outlet temp", "sensor_4": "T50 LPT outlet temp",
    "sensor_5": "P2 fan inlet press", "sensor_6": "P15 bypass press",
    "sensor_7": "P30 HPC outlet press", "sensor_8": "Nf fan speed",
    "sensor_9": "Nc core speed", "sensor_10": "epr engine press ratio",
    "sensor_11": "Ps30 HPC static press", "sensor_12": "phi fuel flow/Ps30",
    "sensor_13": "NRf corr. fan speed", "sensor_14": "NRc corr. core speed",
    "sensor_15": "BPR bypass ratio", "sensor_16": "farB fuel-air ratio",
    "sensor_17": "htBleed bleed enthalpy", "sensor_18": "Nf_dmd demanded fan speed",
    "sensor_19": "PCNfR_dmd demanded corr. fan speed",
    "sensor_20": "W31 HPT coolant bleed", "sensor_21": "W32 LPT coolant bleed",
}

COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple",
          "tab:brown"]

summary_lines = []


def log(text=""):
    print(text)
    summary_lines.append(text)


def save(fig, name):
    fig.savefig(OUT_DIR / name, dpi=130, bbox_inches="tight")
    plt.close(fig)
    log(f"saved {name}")


def add_train_rul(df):
    """RUL for each training row = cycles remaining until that engine fails."""
    max_cycle = df.groupby("unit_number")["time_in_cycles"].transform("max")
    return df.assign(RUL=max_cycle - df["time_in_cycles"])


def find_conditions(df):
    """Label each row with its operating regime by rounding the settings."""
    rounded = df[SETTINGS].round({"op_setting_1": 0, "op_setting_2": 2,
                                  "op_setting_3": 0})
    return rounded.groupby(SETTINGS).ngroup().to_numpy()


data = {}
for ds in DATASETS:
    train, test, rul = load_dataset(ds)
    data[ds] = (add_train_rul(train), test, rul)

log("1. Dataset overview")
rows = []
for ds, (train, test, rul) in data.items():
    life = train.groupby("unit_number")["time_in_cycles"].max()
    test_len = test.groupby("unit_number")["time_in_cycles"].max()
    rows.append({
        "dataset": ds,
        "train_rows": len(train), "train_units": train.unit_number.nunique(),
        "test_rows": len(test), "test_units": test.unit_number.nunique(),
        "rul_rows": len(rul),
        "missing_vals": int(train.isna().sum().sum() + test.isna().sum().sum()),
        "dup_rows": int(train.duplicated().sum()),
        "life_min": life.min(), "life_median": int(life.median()),
        "life_max": life.max(),
        "test_len_min": test_len.min(), "test_len_max": test_len.max(),
        "test_RUL_min": rul.RUL.min(), "test_RUL_max": rul.RUL.max(),
    })
overview = pd.DataFrame(rows).set_index("dataset")
for ds in DATASETS:
    log(f"  {ds}: {DESCRIPTION[ds]}")
log()
log(overview.T.to_string())
overview.to_csv(OUT_DIR / "overview.csv")
log(f"  dtypes: {data['FD001'][0].dtypes.value_counts().to_dict()}")

log()
log("2. Engine lifetimes")
fig, axes = plt.subplots(1, 4, figsize=(14, 3.2), sharey=True)
bins = np.arange(100, 560, 20)
for ax, ds, color in zip(axes, DATASETS, COLORS):
    life = data[ds][0].groupby("unit_number")["time_in_cycles"].max()
    log(f"  {ds}: mean={life.mean():.1f}  std={life.std():.1f}  "
        f"skew={life.skew():.2f}")
    ax.hist(life, bins=bins, color=color, edgecolor="white", linewidth=1)
    ax.axvline(life.median(), color="black", linewidth=1, linestyle="--")
    ax.set_title(ds)
    ax.set_xlabel("Cycles until failure")
axes[0].set_ylabel("Number of engines")
fig.suptitle("Training engine lifetimes (dashed = median)", y=1.03)
save(fig, "01_train_lifetimes.png")

log()
log("3. Test set: observed cycles vs true RUL")
fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), sharey=True)
for ax, ds, color in zip(axes, DATASETS, COLORS):
    _, test, rul = data[ds]
    observed = test.groupby("unit_number")["time_in_cycles"].max().to_numpy()
    true_rul = rul.RUL.to_numpy()
    corr = np.corrcoef(observed, true_rul)[0, 1]
    log(f"  {ds}: observed cycles median={np.median(observed):.0f}, "
        f"true RUL median={np.median(true_rul):.0f}, "
        f"corr(observed, RUL)={corr:.2f}, RUL>125: {(true_rul > 125).mean():.0%}")
    ax.scatter(observed, true_rul, s=14, color=color, edgecolor="white",
               linewidth=0.6)
    ax.set_title(f"{ds}  (r = {corr:.2f})")
    ax.set_xlabel("Cycles observed before cut-off")
axes[0].set_ylabel("True remaining useful life")
fig.suptitle("Test set: observed cycles vs true RUL", y=1.03)
save(fig, "02_test_observed_vs_rul.png")

log()
log("4. Operating conditions")
for ds in DATASETS:
    train = data[ds][0]
    rounded = train[SETTINGS].round({"op_setting_1": 0, "op_setting_2": 2,
                                     "op_setting_3": 0})
    n_cond = len(rounded.drop_duplicates())
    log(f"  {ds}: distinct (rounded) operating settings = {n_cond}")
    log("        " + "  ".join(
        f"{c}: [{train[c].min():.4g}, {train[c].max():.4g}]" for c in SETTINGS))

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, ds, color in zip(axes, ["FD001", "FD002"], COLORS[:2]):
    train = data[ds][0]
    ax.scatter(train.op_setting_1, train.op_setting_2, s=4, color=color,
               alpha=0.35, linewidth=0)
    ax.set_title(f"{ds}: {DESCRIPTION[ds].split(',')[0]}")
    ax.set_xlabel("op_setting_1 (altitude-like)")
    ax.set_ylabel("op_setting_2 (Mach-like)")
fig.suptitle("Operating settings", y=1.03)
save(fig, "03_operating_settings.png")

for ds in DATASETS:
    train = data[ds][0]
    train["condition"] = find_conditions(train)
    counts = train["condition"].value_counts().sort_index()
    if len(counts) > 1:
        log(f"  {ds}: regime sizes = {counts.tolist()}")

log()
log("5. Sensor variability")
std_table = pd.DataFrame({ds: data[ds][0][SETTINGS + SENSORS].std()
                          for ds in DATASETS})
nunique = pd.DataFrame({ds: data[ds][0][SETTINGS + SENSORS].nunique()
                        for ds in DATASETS})
log("  Standard deviation per column (train):")
log(std_table.round(4).to_string())
log()
log("  Number of unique values per column (train):")
log(nunique.to_string())
std_table.to_csv(OUT_DIR / "sensor_std.csv")

within = {}
for ds in DATASETS:
    train = data[ds][0]
    within[ds] = train.groupby("condition")[SENSORS].std().mean()
within = pd.DataFrame(within)
flat = {ds: within.index[within[ds] < 1e-3].tolist() for ds in DATASETS}
log()
for ds in DATASETS:
    log(f"  {ds}: constant within regime: {flat[ds]}")

log()
log("6. Sensor correlation with RUL (Spearman, within regime)")
corr_rul = {}
for ds in DATASETS:
    train = data[ds][0]
    per_cond = []
    for _, g in train.groupby("condition"):
        per_cond.append(g[SENSORS + ["RUL"]].corr(method="spearman")["RUL"])
    corr_rul[ds] = pd.concat(per_cond, axis=1).mean(axis=1).drop("RUL")
    corr_rul[ds][flat[ds]] = np.nan
corr_rul = pd.DataFrame(corr_rul)
log(corr_rul.round(3).to_string())
corr_rul.to_csv(OUT_DIR / "sensor_rul_correlation.csv")

fig, ax = plt.subplots(figsize=(12, 4))
x = np.arange(len(SENSORS))
width = 0.2
for i, (ds, color) in enumerate(zip(DATASETS, COLORS)):
    vals = corr_rul[ds].fillna(0).to_numpy()
    ax.bar(x + (i - 1.5) * width, vals, width * 0.9, color=color, label=ds)
ax.axhline(0, color="gray", linewidth=1)
ax.set_xticks(x, [s.replace("sensor_", "s") for s in SENSORS])
ax.set_ylabel("Spearman correlation with RUL")
ax.set_title("Sensor correlation with RUL")
ax.legend(ncol=4, loc="upper left")
save(fig, "04_sensor_rul_correlation.png")

log()
log("7. Degradation trends (FD001)")
train = data["FD001"][0]
useful = [s for s in SENSORS if s not in flat["FD001"]]
log(f"  informative FD001 sensors ({len(useful)}): {useful}")
ncols = 4
nrows = int(np.ceil(len(useful) / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(14, 2.6 * nrows), sharex=True)
rng = np.random.default_rng(0)
sample_units = rng.choice(train.unit_number.unique(), 10, replace=False)
for ax, s in zip(axes.flat, useful):
    for u in sample_units:
        g = train[train.unit_number == u]
        ax.plot(g.RUL, g[s], color="gray", linewidth=0.6, alpha=0.5)
    mean = train.groupby("RUL")[s].mean().loc[:300]
    ax.plot(mean.index, mean.values, color=COLORS[0], linewidth=2)
    ax.set_title(f"{s}  ({SENSOR_NAMES[s]})", fontsize=9)
for ax in axes.flat[len(useful):]:
    ax.set_visible(False)
for ax in axes.flat:
    ax.set_xlim(300, 0)
for ax in axes[-1]:
    ax.set_xlabel("RUL (cycles to failure)")
fig.suptitle("FD001 sensor trends (10 engines and mean)", y=1.0)
fig.tight_layout()
save(fig, "05_fd001_sensor_trends.png")

log()
log("8. Sensor correlations (FD001)")
cmat = train[useful + ["RUL"]].corr()
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(cmat, cmap="coolwarm", vmin=-1, vmax=1)
labels = [c.replace("sensor_", "s") for c in cmat.columns]
ax.set_xticks(range(len(labels)), labels, rotation=90)
ax.set_yticks(range(len(labels)), labels)
ax.grid(False)
for i in range(len(labels)):
    for j in range(len(labels)):
        v = cmat.iat[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                color="white" if abs(v) > 0.6 else "black")
fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
ax.set_title("FD001 correlation matrix")
save(fig, "06_fd001_correlation_heatmap.png")
pairs = (cmat.drop(index="RUL", columns="RUL").where(
    np.triu(np.ones(cmat.shape[0] - 1, dtype=bool), 1)).stack()
    .sort_values(key=abs, ascending=False))
log("  Most correlated sensor pairs (|r|):")
for (a, b), v in pairs.head(8).items():
    log(f"    {a:>9} ~ {b:<9} r = {v:+.3f}")

log()
log("9. Operating condition effect (FD002)")
train2 = data["FD002"][0]
s = "sensor_11"
z = train2.groupby("condition")[s].transform(lambda v: (v - v.mean()) / v.std())
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
units2 = train2.unit_number.unique()[:5]
for u, color in zip(units2, COLORS):
    m = train2.unit_number == u
    axes[0].plot(train2.loc[m, "time_in_cycles"], train2.loc[m, s],
                 color=color, linewidth=0.8, label=f"unit {u}")
    roll = z[m].rolling(10, min_periods=1).mean()
    axes[1].plot(train2.loc[m, "time_in_cycles"], roll, color=color,
                 linewidth=1.5, label=f"unit {u}")
axes[0].set_title(f"Raw {s}")
axes[1].set_title(f"{s} normalized per regime")
for ax in axes:
    ax.set_xlabel("Cycle")
axes[0].set_ylabel(s)
axes[1].set_ylabel("z-score")
axes[1].legend(ncol=5, loc="upper left")
save(fig, "07_fd002_condition_normalisation.png")
raw_r = train2[[s, "RUL"]].corr(method="spearman").iat[0, 1]
norm_r = pd.concat([z, train2.RUL], axis=1).corr(method="spearman").iat[0, 1]
log(f"  {s} Spearman corr with RUL: raw = {raw_r:+.3f}, regime-normalized = {norm_r:+.3f}")

log()
log("10. RUL distribution")
fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
train = data["FD001"][0]
axes[0].hist(train.RUL, bins=60, color=COLORS[0], edgecolor="white")
axes[0].axvline(125, color="black", linestyle="--", linewidth=1)
axes[0].text(130, axes[0].get_ylim()[1] * 0.9, "cap = 125", color="black",
             fontsize=8)
axes[0].set_title("FD001 training RUL (linear label)")
axes[0].set_xlabel("RUL")
axes[0].set_ylabel("Rows")
test_rul = data["FD001"][2].RUL
axes[1].hist(test_rul, bins=20, color=COLORS[1], edgecolor="white")
axes[1].set_title("FD001 test ground-truth RUL")
axes[1].set_xlabel("RUL")
save(fig, "08_rul_distribution.png")

early = train[train.time_in_cycles <= 30][useful].mean()
late = train[train.RUL <= 30][useful].mean()
pooled_std = train[useful].std()
shift = ((late - early) / pooled_std).sort_values(key=abs, ascending=False)
log("  Sensor mean shift, first 30 vs last 30 cycles (std units):")
log(shift.round(2).to_string())
for ds in DATASETS:
    tr = data[ds][0]
    log(f"  {ds}: train rows with RUL > 125: {(tr.RUL > 125).mean():.1%}")

(OUT_DIR / "eda_summary.txt").write_text("\n".join(summary_lines),
                                          encoding="utf-8")
print("outputs saved to", OUT_DIR)
