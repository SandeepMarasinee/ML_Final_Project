"""K-means, fuzzy C-means, validity indices and VAT/iVAT on C-MAPSS."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.preprocessing import StandardScaler

from fuzzy import fuzzy_c_means
from import_dataset import load_dataset

OUT_DIR = Path(__file__).resolve().parent / "clustering_outputs"
OUT_DIR.mkdir(exist_ok=True)
SEED = 0

SETTINGS = ["op_setting_1", "op_setting_2", "op_setting_3"]
SENSORS = ["sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_8",
           "sensor_9", "sensor_11", "sensor_12", "sensor_13", "sensor_14",
           "sensor_15", "sensor_17", "sensor_20", "sensor_21"]

COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple",
          "tab:brown"]

summary_lines = []


def log(text=""):
    print(text)
    summary_lines.append(text)


def header(text):
    log()
    log(text)


def save(fig, name):
    fig.savefig(OUT_DIR / name, dpi=130, bbox_inches="tight")
    plt.close(fig)
    log(f"saved {name}")


def fcm_validity(X, U, V, m=2.0):
    """PC, MPC, PE and Xie-Beni indices of a fuzzy partition."""
    n, c = U.shape
    pc = float((U ** 2).sum() / n)
    mpc = 1 - c / (c - 1) * (1 - pc)
    pe = float(-(U * np.log(np.fmax(U, 1e-12))).sum() / n)
    d2 = cdist(X, V) ** 2
    sep = pdist(V, "sqeuclidean").min()
    xb = float(((U ** m) * d2).sum() / (n * sep))
    return {"PC": pc, "MPC": mpc, "PE": pe, "XB": xb}


def vat(D):
    """VAT reordering of a dissimilarity matrix. Returns (order, reordered matrix)."""
    n = len(D)
    start = np.unravel_index(np.argmax(D), D.shape)[0]
    order = [start]
    used = np.zeros(n, dtype=bool)
    used[start] = True
    nearest = D[start].copy()
    for _ in range(n - 1):
        j = int(np.argmin(np.where(used, np.inf, nearest)))
        order.append(j)
        used[j] = True
        nearest = np.minimum(nearest, D[j])
    order = np.array(order)
    return order, D[np.ix_(order, order)]


def ivat(R):
    """iVAT transform of a VAT-ordered matrix."""
    n = len(R)
    Rp = np.zeros_like(R)
    for r in range(1, n):
        j = int(np.argmin(R[r, :r]))
        Rp[r, :r] = np.maximum(R[r, j], Rp[j, :r])
        Rp[r, j] = R[r, j]
        Rp[:r, r] = Rp[r, :r]
    return Rp


def validity_sweep(X, ks, sil_sample=4000):
    """Run K-means and FCM for every k and compute all validity indices."""
    rows = []
    sample = min(sil_sample, len(X))
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
        V, U, _ = fuzzy_c_means(X, k)
        rows.append({
            "k": k,
            "SSE": km.inertia_,
            "Silhouette": silhouette_score(X, km.labels_, sample_size=sample,
                                           random_state=SEED),
            "Davies-Bouldin": davies_bouldin_score(X, km.labels_),
            "Calinski-Harabasz": calinski_harabasz_score(X, km.labels_),
            **fcm_validity(X, U, V),
        })
    return pd.DataFrame(rows).set_index("k")


BETTER = {"Silhouette": "max", "Davies-Bouldin": "min",
          "Calinski-Harabasz": "max", "PC": "max", "MPC": "max", "PE": "min",
          "XB": "min"}


def best_k(table):
    out = {}
    for col, how in BETTER.items():
        out[col] = int(table[col].idxmax() if how == "max" else table[col].idxmin())
    sse = np.log(table["SSE"].to_numpy())
    if len(sse) >= 3:
        out["SSE (elbow)"] = int(table.index[1 + np.argmax(np.diff(sse, 2))])
    return out


def plot_validity(table, title, name):
    best = best_k(table)
    panels = [("SSE", "K-means", "SSE (elbow)"),
              ("Silhouette", "K-means", "Silhouette"),
              ("Davies-Bouldin", "K-means", "Davies-Bouldin"),
              ("Calinski-Harabasz", "K-means", "Calinski-Harabasz"),
              ("PC", "FCM", "PC"), ("MPC", "FCM", "MPC"),
              ("PE", "FCM", "PE"), ("XB", "FCM", "XB")]
    fig, axes = plt.subplots(2, 4, figsize=(14, 5.6), sharex=True)
    for ax, (col, method, key) in zip(axes.flat, panels):
        color = COLORS[0] if method == "K-means" else COLORS[1]
        ax.plot(table.index, table[col], color=color, marker="o",
                markersize=5)
        k = best.get(key)
        if k is not None:
            ax.plot(k, table.loc[k, col], marker="o", markersize=11,
                    markerfacecolor="none", markeredgecolor="black", mew=1.5)
            ax.annotate(f"k = {k}", (k, table.loc[k, col]),
                        textcoords="offset points", xytext=(8, -12),
                        fontsize=8, color="black")
        ax.set_title(f"{method}: {col}")
        if col in ("SSE", "Calinski-Harabasz"):
            ax.set_yscale("log")
        ax.set_xticks(table.index)
    for ax in axes[-1]:
        ax.set_xlabel("Number of clusters k")
    fig.suptitle(title, y=1.01)
    fig.tight_layout()
    save(fig, name)


def plot_vat_panels(matrices, titles, suptitle, name):
    fig, axes = plt.subplots(1, len(matrices), figsize=(4.2 * len(matrices), 4.4))
    for ax, M, t in zip(np.atleast_1d(axes), matrices, titles):
        ax.imshow(M, cmap="gray", interpolation="nearest")
        ax.set_title(t)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.suptitle(suptitle, y=1.02)
    fig.tight_layout()
    save(fig, name)


def log_table(table):
    log(table.round(4).to_string())
    log("  Best k per index: " + ", ".join(
        f"{key}={k}" for key, k in best_k(table).items()))


def relabel_by(labels, values, descending=True):
    """Renumber cluster labels so cluster 0 has the highest mean `values`."""
    means = pd.Series(values).groupby(labels).mean()
    order = means.sort_values(ascending=not descending).index
    mapping = {old: new for new, old in enumerate(order)}
    return np.vectorize(mapping.get)(labels), [int(o) for o in order]


fd001_train, _, _ = load_dataset("FD001")
fd003_train, _, _ = load_dataset("FD003")
fd004_train, _, _ = load_dataset("FD004")
rng = np.random.default_rng(SEED)

header("A. Operating regimes (FD004)")
Xa = StandardScaler().fit_transform(fd004_train[SETTINGS])
truth = (fd004_train[SETTINGS]
         .round({"op_setting_1": 0, "op_setting_2": 2, "op_setting_3": 0})
         .groupby(SETTINGS).ngroup().to_numpy())
log(f"  {len(Xa)} rows, 3 standardized settings; reference labels from "
    f"rounding the settings: {len(np.unique(truth))} regimes")

idx = rng.choice(len(Xa), 1000, replace=False)
order, Ra = vat(squareform(pdist(Xa[idx])))
plot_vat_panels([Ra, ivat(Ra)], ["VAT", "iVAT"],
                "FD004 operating settings (1000 random rows)",
                "A1_regimes_vat.png")

table_a = validity_sweep(Xa, range(2, 11))
log_table(table_a)
table_a.to_csv(OUT_DIR / "A_regimes_validity.csv")
plot_validity(table_a, "Operating regimes (FD004): validity indices vs. k",
              "A2_regimes_validity.png")

km_a = KMeans(n_clusters=6, n_init=10, random_state=SEED).fit(Xa)
V_a, U_a, _ = fuzzy_c_means(Xa, 6)
ari_km = adjusted_rand_score(truth, km_a.labels_)
ari_fcm = adjusted_rand_score(truth, U_a.argmax(axis=1))
log(f"  k=6 agreement with reference regimes: ARI K-means = {ari_km:.4f}, "
    f"ARI FCM (max membership) = {ari_fcm:.4f}")
log(f"  FCM max membership: median {np.median(U_a.max(axis=1)):.4f}, "
    f"min {U_a.max(axis=1).min():.4f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for c in range(6):
    m = km_a.labels_ == c
    axes[0].scatter(fd004_train.op_setting_1[m], fd004_train.op_setting_2[m],
                    s=18, color=COLORS[c], edgecolor="white", linewidth=0.5,
                    label=f"cluster {c} ({m.sum():,})")
axes[0].set_xlabel("op_setting_1")
axes[0].set_ylabel("op_setting_2")
axes[0].set_title(f"K-means, k=6 (ARI={ari_km:.3f})")
axes[0].legend(loc="center left", bbox_to_anchor=(1, 0.5))
axes[1].hist(U_a.max(axis=1), bins=40, color=COLORS[1], edgecolor="white")
axes[1].set_xlabel("Largest FCM membership per row")
axes[1].set_ylabel("Rows")
axes[1].set_title("FCM, c=6")
fig.tight_layout()
save(fig, "A3_regimes_clusters.png")

header("B. Health states (FD001)")
df = fd001_train.copy()
df["RUL"] = df.groupby("unit_number")["time_in_cycles"].transform("max") - df.time_in_cycles
smooth = (df.groupby("unit_number")[SENSORS]
          .transform(lambda s: s.rolling(10, min_periods=1).mean()))
Xb = StandardScaler().fit_transform(smooth)
log(f"  {len(Xb)} rows, {len(SENSORS)} sensors (10-cycle rolling mean, standardized)")

idx = rng.choice(len(Xb), 1000, replace=False)
order, Rb = vat(squareform(pdist(Xb[idx])))
rul_sorted = df.RUL.to_numpy()[idx][order]
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4),
                         gridspec_kw={"width_ratios": [1, 1, 0.9]})
for ax, M, t in zip(axes[:2], [Rb, ivat(Rb)], ["VAT", "iVAT"]):
    ax.imshow(M, cmap="gray", interpolation="nearest")
    ax.set_title(t)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
axes[2].plot(np.arange(len(rul_sorted)), rul_sorted, color="gray", linewidth=0.6)
axes[2].plot(pd.Series(rul_sorted).rolling(50, center=True, min_periods=1).mean(),
             color=COLORS[0])
axes[2].set_title("RUL along the VAT ordering")
axes[2].set_xlabel("Position in VAT ordering")
axes[2].set_ylabel("RUL (cycles)")
fig.suptitle("FD001 sensors (1000 random rows)", y=1.02)
fig.tight_layout()
save(fig, "B1_health_vat.png")
rho = pd.Series(rul_sorted).corr(pd.Series(np.arange(len(rul_sorted))),
                                 method="spearman")
log(f"  Spearman correlation between VAT position and RUL: {rho:+.3f}")

table_b = validity_sweep(Xb, range(2, 9))
log_table(table_b)
table_b.to_csv(OUT_DIR / "B_health_validity.csv")
plot_validity(table_b, "Health states (FD001): validity indices vs. k",
              "B2_health_validity.png")

HEALTH_K = 3
km_b = KMeans(n_clusters=HEALTH_K, n_init=10, random_state=SEED).fit(Xb)
labels_b, _ = relabel_by(km_b.labels_, df.RUL.to_numpy())
V_b, U_b, _ = fuzzy_c_means(Xb, HEALTH_K)
fcm_labels, fcm_order = relabel_by(U_b.argmax(axis=1), df.RUL.to_numpy())
U_b = U_b[:, fcm_order]
state_names = ["healthy", "degrading", "near failure"]
log(f"  K-means k={HEALTH_K}, clusters ordered by mean RUL:")
for c in range(HEALTH_K):
    r = df.RUL[labels_b == c]
    log(f"    {state_names[c]:<13} n={len(r):>6,}  RUL mean={r.mean():6.1f}  "
        f"median={r.median():5.0f}  IQR=[{r.quantile(.25):.0f}, {r.quantile(.75):.0f}]")
log(f"  Agreement K-means vs. FCM (argmax): ARI = "
    f"{adjusted_rand_score(labels_b, fcm_labels):.3f}")
log(f"  Share of FD001 rows whose largest FCM membership is < 0.6: "
    f"{(U_b.max(axis=1) < 0.6).mean():.1%}")
bins = pd.cut(df.RUL, [-1, 25, 50, 100, 150, 400],
              labels=["0-25", "26-50", "51-100", "101-150", ">150"])
ct = pd.crosstab(bins, pd.Series(labels_b, name="cluster").map(dict(enumerate(state_names))),
                 normalize="index").reindex(columns=state_names)
log("  Row share of each RUL band assigned to each cluster:")
log(ct.round(3).to_string())
ct.to_csv(OUT_DIR / "B_health_rul_crosstab.csv")

pcs = PCA(n_components=2, random_state=SEED).fit(Xb)
P = pcs.transform(Xb)
log(f"  PCA: first 2 components explain "
    f"{pcs.explained_variance_ratio_[:2].sum():.1%} of variance")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
show = rng.choice(len(Xb), 5000, replace=False)
for c in range(HEALTH_K):
    m = labels_b[show] == c
    axes[0].scatter(P[show][m, 0], P[show][m, 1], s=6, color=COLORS[c],
                    alpha=0.6, linewidth=0, label=state_names[c])
axes[0].set_xlabel("PC 1")
axes[0].set_ylabel("PC 2")
axes[0].set_title(f"K-means, k = {HEALTH_K}, in PCA space")
axes[0].legend(markerscale=3)
axes[1].boxplot([df.RUL[labels_b == c] for c in range(HEALTH_K)],
                tick_labels=state_names)
axes[1].set_ylabel("RUL (cycles)")
axes[1].set_title("RUL within each K-means cluster")
unit = df.unit_number.unique()[0]
m = (df.unit_number == unit).to_numpy()
for c in range(HEALTH_K):
    axes[2].plot(df.time_in_cycles[m], U_b[m, c], color=COLORS[c],
                 label=state_names[c])
axes[2].set_ylim(0, 1)
axes[2].set_xlabel(f"Cycle (engine {unit})")
axes[2].set_ylabel("FCM membership")
axes[2].set_title(f"FCM memberships, engine {unit}")
axes[2].legend(loc="center left")
fig.tight_layout()
save(fig, "B3_health_clusters.png")

header("C. Fault modes (FD003 vs FD001)")


def engine_shift_features(train, window=20):
    """Late-minus-early sensor means per engine, scaled by early-life std."""
    g = train.groupby("unit_number")
    first = g.head(window).groupby("unit_number")[SENSORS].mean()
    last = g.tail(window).groupby("unit_number")[SENSORS].mean()
    noise = g.head(window)[SENSORS].std()
    return (last - first) / noise


F1 = engine_shift_features(fd001_train)
F3 = engine_shift_features(fd003_train)
X1 = StandardScaler().fit_transform(F1)
X3 = StandardScaler().fit_transform(F3)
log(f"  Features: change in each of {len(SENSORS)} sensors from the first 20 "
    f"to the last 20 cycles of each engine (in early-life std units)")

_, R1 = vat(squareform(pdist(X1)))
_, R3 = vat(squareform(pdist(X3)))
plot_vat_panels([ivat(R1), ivat(R3)],
                ["FD001 engines (1 fault mode)", "FD003 engines (2 fault modes)"],
                "iVAT of engine degradation features",
                "C1_fault_ivat.png")

table_c = validity_sweep(X3, range(2, 9))
log("  FD003:")
log_table(table_c)
table_c.to_csv(OUT_DIR / "C_fault_validity.csv")
plot_validity(table_c, "Fault modes (FD003 engines): validity indices vs. k",
              "C2_fault_validity.png")
table_c1 = validity_sweep(X1, range(2, 9))
log("  FD001 (control, 1 fault mode):")
log_table(table_c1)
table_c1.to_csv(OUT_DIR / "C_fault_validity_fd001.csv")
log(f"  Silhouette at k=2: FD003 = {table_c.loc[2, 'Silhouette']:.3f}, "
    f"FD001 = {table_c1.loc[2, 'Silhouette']:.3f}")

km_c = KMeans(n_clusters=2, n_init=10, random_state=SEED).fit(X3)
labels_c, _ = relabel_by(km_c.labels_, F3["sensor_7"].to_numpy())
V_c, U_c, _ = fuzzy_c_means(X3, 2)
fcm_c = U_c.argmax(axis=1)
log(f"  FD003 K-means k=2 sizes: {np.bincount(labels_c).tolist()}; "
    f"K-means vs. FCM ARI = {adjusted_rand_score(labels_c, fcm_c):.3f}")
log(f"  FD003 FCM c=2: engines with max membership < 0.7: "
    f"{(U_c.max(axis=1) < 0.7).sum()} of {len(U_c)}")
profile = F3.groupby(labels_c).mean().T
profile.columns = [f"cluster {c}" for c in profile.columns]
log("  Mean sensor shift per cluster (std units):")
log(profile.round(2).to_string())
profile.to_csv(OUT_DIR / "C_fault_cluster_profiles.csv")
life = fd003_train.groupby("unit_number").time_in_cycles.max().to_numpy()
for c in range(2):
    log(f"  cluster {c}: median lifetime {np.median(life[labels_c == c]):.0f} cycles")

P3 = PCA(n_components=2, random_state=SEED).fit_transform(X3)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2),
                         gridspec_kw={"width_ratios": [1, 1.5]})
for c in range(2):
    m = labels_c == c
    axes[0].scatter(P3[m, 0], P3[m, 1], s=40, color=COLORS[c],
                    edgecolor="white", linewidth=1,
                    label=f"cluster {c} ({m.sum()} engines)")
axes[0].set_xlabel("PC 1")
axes[0].set_ylabel("PC 2")
axes[0].set_title("FD003 engines, K-means k = 2")
axes[0].legend()
x = np.arange(len(SENSORS))
for i, c in enumerate(profile.columns):
    axes[1].bar(x + (i - 0.5) * 0.38, profile[c], 0.36, color=COLORS[i], label=c)
axes[1].axhline(0, color="gray", linewidth=1)
axes[1].set_xticks(x, [s.replace("sensor_", "s") for s in SENSORS])
axes[1].set_ylabel("Shift, first to last 20 cycles (std)")
axes[1].set_title("Mean sensor shift per cluster")
axes[1].legend()
fig.tight_layout()
save(fig, "C3_fault_clusters.png")

(OUT_DIR / "clustering_summary.txt").write_text("\n".join(summary_lines),
                                                encoding="utf-8")
print("outputs saved to", OUT_DIR)
