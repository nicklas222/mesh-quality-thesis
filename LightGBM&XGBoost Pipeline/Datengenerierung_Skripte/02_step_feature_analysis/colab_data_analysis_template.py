# %% [markdown]
# # STEP Geometry Feature Analysis
#
# Diese Colab-Vorlage analysiert die Datei `step_geometry_features.csv`, die mit
# `step_feature_analysis/analyze_step_features.py` erzeugt wurde.
#
# In Colab kannst du entweder die CSV direkt hochladen oder sie aus Google Drive
# laden. Starte mit Variante A, wenn du einfach loslegen willst.

# %% [markdown]
# ## 1. CSV hochladen oder aus Drive laden

# %%
# Variante A: Datei direkt von deinem Rechner hochladen.
# Lade diese Datei hoch:
# C:\Users\Lenovo\Desktop\step Dateien für Test\step_feature_analysis\results\step_geometry_features.csv

from google.colab import files
uploaded = files.upload()

csv_path = next(iter(uploaded.keys()))
print("Geladene Datei:", csv_path)

# %%
# Variante B: Aus Google Drive laden.
# Diese Zelle nur nutzen, wenn du die CSV vorher in Google Drive abgelegt hast.

# from google.colab import drive
# drive.mount("/content/drive")
# csv_path = "/content/drive/MyDrive/step_geometry_features.csv"

# %% [markdown]
# ## 2. Pakete laden und Daten vorbereiten

# %%
import os
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, r2_score, mean_absolute_error

sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", 200)
pd.set_option("display.max_rows", 120)

df = pd.read_csv(csv_path)

# Zahlen sicher als Zahlen interpretieren.
for col in df.columns:
    if col not in ["file", "status", "backend", "error", "suggested_detection_mode_hint", "suggestion_notes", "step_parser_note"]:
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notna().sum() > 0:
            df[col] = converted

output_dir = "step_analysis_outputs"
os.makedirs(output_dir, exist_ok=True)

print(df.shape)
display(df.head())
display(df.info())

# %% [markdown]
# ## 3. Datenqualitaet pruefen

# %%
print("Status:")
display(df["status"].value_counts(dropna=False))

print("Backend:")
display(df["backend"].value_counts(dropna=False))

missing = df.isna().mean().sort_values(ascending=False)
display(missing[missing > 0].head(40).to_frame("missing_ratio"))

missing[missing > 0].to_frame("missing_ratio").to_csv(
    f"{output_dir}/missing_values.csv"
)

duplicates = df["file"].duplicated().sum()
print("Doppelte Dateinamen:", duplicates)

# %%
# Numerische Artefakte: Dateien mit degenerierten Kanten
cols = [
    "file",
    "edge_length_p05",
    "effective_edge_length_p05",
    "degenerate_edge_count_lt_noise_floor",
    "degenerate_edge_ratio_lt_noise_floor",
]
existing = [c for c in cols if c in df.columns]
display(
    df[df.get("degenerate_edge_count_lt_noise_floor", 0).fillna(0) > 0][existing]
    .sort_values("degenerate_edge_ratio_lt_noise_floor", ascending=False)
)

df[df.get("degenerate_edge_count_lt_noise_floor", 0).fillna(0) > 0][existing] \
    .sort_values("degenerate_edge_ratio_lt_noise_floor", ascending=False) \
    .to_csv(f"{output_dir}/degenerate_edges.csv", index=False)

# %% [markdown]
# ## 4. Uebersicht: Welche Geometrieklassen gibt es?

# %%
display(df["suggested_detection_mode_hint"].value_counts().to_frame("count"))

df["suggested_detection_mode_hint"].value_counts().to_frame("count").to_csv(
    f"{output_dir}/detection_hint_counts.csv"
)

plt.figure(figsize=(8, 4))
sns.countplot(data=df, y="suggested_detection_mode_hint", order=df["suggested_detection_mode_hint"].value_counts().index)
plt.title("Verteilung der Detection-Hints")
plt.xlabel("Anzahl STEP-Dateien")
plt.ylabel("")
plt.savefig(f"{output_dir}/detection_hint_counts.png", dpi=160, bbox_inches="tight")
plt.show()

# %%
# Top-Dateien je Klasse
important_cols = [
    "file",
    "suggested_detection_mode_hint",
    "bbox_diag",
    "small_feature_size_estimate",
    "small_feature_ratio_to_bbox",
    "effective_edge_length_p05",
    "face_area_p05",
    "face_aspect_proxy_p95",
    "circle_radius_min",
    "cylinder_radius_min",
    "suggested_small_feature_tolerance_start",
    "suggested_min_aspect_ratio_start",
]
important_cols = [c for c in important_cols if c in df.columns]

for mode, part in df.groupby("suggested_detection_mode_hint"):
    print("\n###", mode)
    display(part[important_cols].sort_values("small_feature_ratio_to_bbox").head(10))

df[important_cols].sort_values(
    ["suggested_detection_mode_hint", "small_feature_ratio_to_bbox"]
).to_csv(f"{output_dir}/important_geometry_features.csv", index=False)

# %% [markdown]
# ## 5. Deskriptive Statistik fuer wichtige Features

# %%
feature_cols = [
    "bbox_diag",
    "bbox_aspect_ratio",
    "face_count",
    "edge_count",
    "vertex_count",
    "effective_edge_length_min",
    "effective_edge_length_p05",
    "effective_edge_length_median",
    "face_area_min",
    "face_area_p05",
    "face_area_median",
    "face_aspect_proxy_p95",
    "circle_radius_min",
    "cylinder_radius_min",
    "curved_entity_count",
    "curved_entity_ratio",
    "small_feature_size_estimate",
    "small_feature_ratio_to_bbox",
    "suggested_small_feature_tolerance_start",
    "suggested_min_aspect_ratio_start",
]
feature_cols = [c for c in feature_cols if c in df.columns]

display(df[feature_cols].describe(percentiles=[0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]).T)

df[feature_cols].describe(
    percentiles=[0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
).T.to_csv(f"{output_dir}/feature_descriptive_statistics.csv")

# %%
# Statistik je Detection-Hint
display(
    df.groupby("suggested_detection_mode_hint")[feature_cols]
    .median(numeric_only=True)
    .sort_index()
)

df.groupby("suggested_detection_mode_hint")[feature_cols] \
    .median(numeric_only=True) \
    .sort_index() \
    .to_csv(f"{output_dir}/feature_medians_by_detection_hint.csv")

# %% [markdown]
# ## 6. Histogramme und Verteilungen

# %%
plot_cols = [
    "bbox_diag",
    "small_feature_size_estimate",
    "small_feature_ratio_to_bbox",
    "effective_edge_length_p05",
    "face_area_p05",
    "face_aspect_proxy_p95",
    "curved_entity_ratio",
    "suggested_small_feature_tolerance_start",
]
plot_cols = [c for c in plot_cols if c in df.columns]

n = len(plot_cols)
fig, axes = plt.subplots(n, 1, figsize=(9, 3 * n))
if n == 1:
    axes = [axes]
for ax, col in zip(axes, plot_cols):
    values = df[col].replace([np.inf, -np.inf], np.nan).dropna()
    sns.histplot(values, kde=True, ax=ax)
    ax.set_title(col)
plt.tight_layout()
plt.savefig(f"{output_dir}/feature_histograms.png", dpi=160, bbox_inches="tight")
plt.show()

# %%
# Log-Histogramme fuer stark schiefe Groessen
log_cols = [
    "small_feature_size_estimate",
    "small_feature_ratio_to_bbox",
    "effective_edge_length_p05",
    "face_area_p05",
    "suggested_small_feature_tolerance_start",
]
log_cols = [c for c in log_cols if c in df.columns]

fig, axes = plt.subplots(len(log_cols), 1, figsize=(9, 3 * len(log_cols)))
if len(log_cols) == 1:
    axes = [axes]
for ax, col in zip(axes, log_cols):
    values = df[col].replace([np.inf, -np.inf], np.nan).dropna()
    values = values[values > 0]
    sns.histplot(np.log10(values), kde=True, ax=ax)
    ax.set_title("log10(" + col + ")")
plt.tight_layout()
plt.savefig(f"{output_dir}/feature_log_histograms.png", dpi=160, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 7. Ausreisser finden

# %%
def top_small(col, n=10):
    if col not in df.columns:
        return None
    return df[["file", col, "suggested_detection_mode_hint"]].sort_values(col).head(n)

def top_large(col, n=10):
    if col not in df.columns:
        return None
    return df[["file", col, "suggested_detection_mode_hint"]].sort_values(col, ascending=False).head(n)

print("Kleinste relative Features:")
display(top_small("small_feature_ratio_to_bbox", 15))

print("Groesste schlanke Flaechen:")
display(top_large("face_aspect_proxy_p95", 15))

print("Groesste Bounding-Box-Aspect-Ratios:")
display(top_large("bbox_aspect_ratio", 15))

print("Hohe Kruemmungsanteile:")
display(top_large("curved_entity_ratio", 15))

# %%
# IQR-Ausreisser fuer mehrere Spalten
outlier_cols = [
    "small_feature_ratio_to_bbox",
    "face_aspect_proxy_p95",
    "bbox_aspect_ratio",
    "curved_entity_ratio",
    "degenerate_edge_ratio_lt_noise_floor",
]
outlier_cols = [c for c in outlier_cols if c in df.columns]

outlier_rows = []
for col in outlier_cols:
    values = df[col].replace([np.inf, -np.inf], np.nan).dropna()
    q1, q3 = values.quantile([0.25, 0.75])
    iqr = q3 - q1
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr
    mask = (df[col] < low) | (df[col] > high)
    tmp = df.loc[mask, ["file", "suggested_detection_mode_hint", col]].copy()
    tmp["outlier_feature"] = col
    tmp["low_threshold"] = low
    tmp["high_threshold"] = high
    outlier_rows.append(tmp)

outliers = pd.concat(outlier_rows, ignore_index=True) if outlier_rows else pd.DataFrame()
display(outliers.sort_values(["outlier_feature", "file"]))
outliers.sort_values(["outlier_feature", "file"]).to_csv(
    f"{output_dir}/iqr_outliers.csv", index=False
)

# %% [markdown]
# ## 8. Korrelationen: Welche Geometrie-Features haengen zusammen?

# %%
numeric_df = df.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
numeric_df = numeric_df.dropna(axis=1, thresh=max(5, int(0.5 * len(df))))
numeric_df = numeric_df.fillna(numeric_df.median(numeric_only=True))

corr = numeric_df.corr(method="spearman")

target_cols = [
    "small_feature_size_estimate",
    "small_feature_ratio_to_bbox",
    "suggested_small_feature_tolerance_start",
    "suggested_min_aspect_ratio_start",
    "face_aspect_proxy_p95",
]
target_cols = [c for c in target_cols if c in corr.columns]

for target in target_cols:
    print("\nKorrelationen mit:", target)
    display(corr[target].drop(target).abs().sort_values(ascending=False).head(20).to_frame("abs_spearman"))

top_corr_rows = []
for target in target_cols:
    tmp = corr[target].drop(target).abs().sort_values(ascending=False).head(30)
    top_corr_rows.extend(
        {"target": target, "feature": feature, "abs_spearman": value}
        for feature, value in tmp.items()
    )
pd.DataFrame(top_corr_rows).to_csv(f"{output_dir}/top_spearman_correlations.csv", index=False)

# %%
# Korrelations-Heatmap fuer ausgewaehlte wichtige Spalten
heat_cols = [
    "bbox_diag",
    "bbox_aspect_ratio",
    "face_count",
    "edge_count",
    "effective_edge_length_p05",
    "face_area_p05",
    "face_aspect_proxy_p95",
    "circle_radius_min",
    "cylinder_radius_min",
    "curved_entity_ratio",
    "small_feature_size_estimate",
    "small_feature_ratio_to_bbox",
    "suggested_small_feature_tolerance_start",
    "suggested_min_aspect_ratio_start",
]
heat_cols = [c for c in heat_cols if c in numeric_df.columns]

plt.figure(figsize=(12, 9))
sns.heatmap(numeric_df[heat_cols].corr(method="spearman"), cmap="coolwarm", center=0, annot=False)
plt.title("Spearman-Korrelation wichtiger Geometriefeatures")
plt.savefig(f"{output_dir}/spearman_heatmap.png", dpi=160, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 9. Scatterplots fuer Mesher-relevante Zusammenhaenge

# %%
def scatter(x, y, hue="suggested_detection_mode_hint", logx=False, logy=False):
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df, x=x, y=y, hue=hue, s=80)
    if logx:
        plt.xscale("log")
    if logy:
        plt.yscale("log")
    plt.title(f"{y} vs {x}")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    safe_name = f"scatter_{y}_vs_{x}".replace("/", "_")
    plt.savefig(f"{output_dir}/{safe_name}.png", dpi=160, bbox_inches="tight")
    plt.show()

scatter("bbox_diag", "small_feature_size_estimate", logx=True, logy=True)
scatter("small_feature_ratio_to_bbox", "suggested_small_feature_tolerance_start", logx=True, logy=True)
scatter("face_aspect_proxy_p95", "suggested_min_aspect_ratio_start", logx=True)
scatter("curved_entity_ratio", "small_feature_ratio_to_bbox", logy=True)

# %% [markdown]
# ## 10. PCA: Geometrien in 2D projizieren

# %%
pca_features = [
    "bbox_diag",
    "bbox_aspect_ratio",
    "face_count",
    "edge_count",
    "effective_edge_length_p05",
    "effective_edge_length_median",
    "face_area_p05",
    "face_aspect_proxy_p95",
    "circle_radius_min",
    "cylinder_radius_min",
    "curved_entity_ratio",
    "small_feature_ratio_to_bbox",
]
pca_features = [c for c in pca_features if c in df.columns]

X = df[pca_features].copy()
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median(numeric_only=True))

# Log-transform fuer positive Groessen mit grossem Wertebereich
for col in X.columns:
    if (X[col] >= 0).all() and X[col].max() > 10 * max(X[col].median(), 1e-12):
        X[col] = np.log10(X[col] + 1e-12)

scaler = StandardScaler()
Xs = scaler.fit_transform(X)

pca = PCA(n_components=2, random_state=42)
pcs = pca.fit_transform(Xs)

pca_df = df[["file", "suggested_detection_mode_hint"]].copy()
pca_df["PC1"] = pcs[:, 0]
pca_df["PC2"] = pcs[:, 1]

print("Explained variance:", pca.explained_variance_ratio_)
display(pca_df.head())
pca_df.to_csv(f"{output_dir}/pca_projection.csv", index=False)

plt.figure(figsize=(9, 6))
sns.scatterplot(data=pca_df, x="PC1", y="PC2", hue="suggested_detection_mode_hint", s=90)
for _, r in pca_df.iterrows():
    plt.text(r["PC1"], r["PC2"], r["file"].replace(".step", ""), fontsize=8, alpha=0.7)
plt.title("PCA der STEP-Geometrien")
plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()
plt.savefig(f"{output_dir}/pca_projection.png", dpi=160, bbox_inches="tight")
plt.show()

# %%
# Welche Features bestimmen PC1/PC2?
loadings = pd.DataFrame(
    pca.components_.T,
    index=pca_features,
    columns=["PC1_loading", "PC2_loading"],
)
display(loadings.reindex(loadings["PC1_loading"].abs().sort_values(ascending=False).index))
loadings.to_csv(f"{output_dir}/pca_loadings.csv")

# %% [markdown]
# ## 11. Clustering: Geometriegruppen automatisch finden

# %%
cluster_features = pca_features
Xc = Xs

inertias = []
ks = range(2, min(10, len(df)))
for k in ks:
    km = KMeans(n_clusters=k, random_state=42, n_init=20)
    km.fit(Xc)
    inertias.append(km.inertia_)

plt.figure(figsize=(7, 4))
plt.plot(list(ks), inertias, marker="o")
plt.xlabel("Anzahl Cluster k")
plt.ylabel("Inertia")
plt.title("Elbow Plot fuer KMeans")
plt.savefig(f"{output_dir}/kmeans_elbow.png", dpi=160, bbox_inches="tight")
plt.show()

# %%
k = 4
kmeans = KMeans(n_clusters=k, random_state=42, n_init=50)
df["geometry_cluster"] = kmeans.fit_predict(Xc)
pca_df["geometry_cluster"] = df["geometry_cluster"]

display(df.groupby(["geometry_cluster", "suggested_detection_mode_hint"]).size().unstack(fill_value=0))
df.groupby(["geometry_cluster", "suggested_detection_mode_hint"]) \
    .size().unstack(fill_value=0) \
    .to_csv(f"{output_dir}/cluster_detection_crosstab.csv")

cluster_summary = df.groupby("geometry_cluster")[feature_cols].median(numeric_only=True)
display(cluster_summary)
cluster_summary.to_csv(f"{output_dir}/cluster_feature_medians.csv")

plt.figure(figsize=(9, 6))
sns.scatterplot(data=pca_df, x="PC1", y="PC2", hue="geometry_cluster", style="suggested_detection_mode_hint", s=90, palette="tab10")
for _, r in pca_df.iterrows():
    plt.text(r["PC1"], r["PC2"], r["file"].replace(".step", ""), fontsize=8, alpha=0.7)
plt.title("KMeans-Cluster auf PCA-Projektion")
plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()
plt.savefig(f"{output_dir}/kmeans_clusters_pca.png", dpi=160, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 12. Entscheidungsbaum-nahe Regeln ueber Random Forest
#
# Hier wird nur der vorhandene `suggested_detection_mode_hint` erklaert. Spaeter
# ersetzt du dieses Ziel durch echte Mesher-Ergebnisse, z.B. `best_detection_mode`.

# %%
model_features = [
    "bbox_diag",
    "bbox_aspect_ratio",
    "face_count",
    "edge_count",
    "effective_edge_length_p05",
    "face_area_p05",
    "face_aspect_proxy_p95",
    "circle_radius_min",
    "cylinder_radius_min",
    "curved_entity_count",
    "curved_entity_ratio",
    "small_feature_ratio_to_bbox",
    "small_edge_ratio_lt_0_005_bbox",
    "small_face_ratio_lt_0_0001_bbox_area",
]
model_features = [c for c in model_features if c in df.columns]

X_model = df[model_features].replace([np.inf, -np.inf], np.nan)
X_model = X_model.fillna(X_model.median(numeric_only=True))
y = df["suggested_detection_mode_hint"]

clf = RandomForestClassifier(n_estimators=500, random_state=42, class_weight="balanced")
clf.fit(X_model, y)

importance = pd.Series(clf.feature_importances_, index=model_features).sort_values(ascending=False)
display(importance.to_frame("importance"))
importance.to_frame("importance").to_csv(f"{output_dir}/random_forest_detection_hint_importance.csv")

plt.figure(figsize=(8, 5))
importance.head(15).sort_values().plot(kind="barh")
plt.title("Feature Importance fuer Detection-Hint")
plt.savefig(f"{output_dir}/random_forest_detection_hint_importance.png", dpi=160, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 13. Startwerte fuer Mesher-Sweep erzeugen
#
# Der Sweep nutzt diese Mesher-Parameter:
#
# - `keepWireEdges`: freie Draht-/Kantenentitaeten beim STEP-Import behalten.
# - `smallFeatureToleranceRelative`: nur relativer Wert, bezogen auf
#   `small_feature_size_estimate`.
# - `detectionMode`: Standard, Bohrungen/Zylinder, Kruemmung, kleine Features.
# - `useMinAspectRatio`: Schalter, ob eine Mindest-Aspect-Ratio-Bedingung
#   bewertet/optimiert werden soll.
# - `minAspectRatio`: Zielwert, nur aktiv wenn `useMinAspectRatio=True`.

# %%
KEEP_WIRE_EDGES_VALUES = [True, False]
SMALL_FEATURE_TOLERANCE_RELATIVE_VALUES = [0.0, 0.05, 0.10, 0.25, 0.50, 1.00]
MIN_ASPECT_RATIO_CONFIGS = [
    (False, np.nan),
    (True, 0.02),
    (True, 0.05),
    (True, 0.10),
    (True, 0.20),
]


def make_sweep_rows(row):
    file = row["file"]
    sf = row.get("small_feature_size_estimate", np.nan)
    bbox = row.get("bbox_diag", np.nan)
    mode_hint = row.get("suggested_detection_mode_hint", "standard")

    # Passe diese Namen spaeter an die echten Detection-Mode-Namen deines Meshers an.
    if mode_hint == "holes_cylinders":
        detection_modes = ["standard", "holes_cylinders"]
    elif mode_hint == "curvature_or_nurbs":
        detection_modes = ["standard", "curvature"]
    elif mode_hint == "small_features_plus_curvature":
        detection_modes = ["standard", "small_features", "curvature", "small_features_plus_curvature"]
    else:
        detection_modes = ["standard"]

    rows = []
    for keep_wire_edges in KEEP_WIRE_EDGES_VALUES:
        for tol_rel in SMALL_FEATURE_TOLERANCE_RELATIVE_VALUES:
            for mode in detection_modes:
                for use_min_ar, min_ar in MIN_ASPECT_RATIO_CONFIGS:
                    rows.append({
                        "file": file,
                        "keepWireEdges": keep_wire_edges,
                        "smallFeatureToleranceRelative": tol_rel,
                        "smallFeatureToleranceReference": "small_feature_size_estimate",
                        "smallFeatureToleranceAbsPreview": (
                            float(tol_rel * sf) if pd.notna(sf) and sf > 0 else np.nan
                        ),
                        "detectionMode": mode,
                        "useMinAspectRatio": use_min_ar,
                        "minAspectRatio": min_ar,
                        "source_detection_hint": mode_hint,
                        "small_feature_size_estimate": sf,
                        "bbox_diag": bbox,
                    })
    return rows

sweep = pd.DataFrame([r for _, row in df.iterrows() for r in make_sweep_rows(row)])
print(sweep.shape)
display(sweep.head(20))

sweep.to_csv("mesher_parameter_sweep_plan.csv", index=False)
sweep.to_csv(f"{output_dir}/mesher_parameter_sweep_plan.csv", index=False)
files.download("mesher_parameter_sweep_plan.csv")

# %% [markdown]
# ## 13.5 Kostenloser Mesher: Gmsh in Colab einbauen
#
# Gmsh ist ein kostenloser Open-Source-Mesher. In diesem Abschnitt wird Gmsh in
# Colab installiert, STEP-Dateien werden hochgeladen, und der Sweep-Plan kann
# direkt mit Gmsh getestet werden.
#
# Wichtig:
# - `smallFeatureToleranceRelative` ist der eigentliche Sweep-Parameter.
#   Gmsh bekommt daraus intern eine absolute Meshgroesse:
#   `smallFeatureToleranceAbsUsed = relative * small_feature_size_estimate`.
# - `keepWireEdges` wird beim OCC-Import ueber `highestDimOnly` abgebildet.
# - `detectionMode` steuert Kruemmungs-/Feature-Sensitivitaet.
# - `useMinAspectRatio` aktiviert eine Optimierungs-/Bewertungslogik. Gmsh hat
#   keinen identischen Zielmesher-Parameter, deshalb wird der Effekt nach dem
#   Meshen ueber echte Element-Aspect-Ratios bewertet.

# %%
!apt-get update -qq
!apt-get install -y -qq libglu1-mesa
!pip install -q gmsh meshio

# %%
import glob
import shutil
import time

import gmsh
import meshio

step_input_dir = "step_inputs"
gmsh_output_dir = f"{output_dir}/gmsh_mesh_outputs"
os.makedirs(step_input_dir, exist_ok=True)
os.makedirs(gmsh_output_dir, exist_ok=True)

print("Gmsh ist bereit.")

# %% [markdown]
# ## 13.6 STEP-Dateien fuer Gmsh hochladen
#
# Lade entweder einzelne `.step` / `.stp` Dateien hoch oder eine `.zip`, die
# deine STEP-Dateien enthaelt. Fuer den Anfang reicht auch eine einzelne Datei,
# z.B. `B0.step`.

# %%
uploaded_steps = files.upload()

for name in uploaded_steps.keys():
    lower = name.lower()
    if lower.endswith(".zip"):
        with zipfile.ZipFile(name, "r") as zf:
            zf.extractall(step_input_dir)
    elif lower.endswith((".step", ".stp")):
        shutil.copy(name, os.path.join(step_input_dir, os.path.basename(name)))

step_paths = []
for root, _, filenames in os.walk(step_input_dir):
    for filename in filenames:
        if filename.lower().endswith((".step", ".stp")):
            step_paths.append(os.path.join(root, filename))
step_paths = sorted(step_paths)

print("Gefundene STEP-Dateien:", len(step_paths))
print(step_paths[:10])

if len(step_paths) == 0:
    print("")
    print("Keine STEP-Dateien gefunden.")
    print("Du hast wahrscheinlich nur die CSV hochgeladen. Fuer Gmsh brauchst du die echten CAD-Dateien:")
    print("- einzelne Dateien wie B0.step, B1.step, ...")
    print("- oder eine ZIP-Datei, die diese STEP-Dateien enthaelt")
    print("")
    print("Dateien, die aktuell im STEP-Upload-Ordner liegen:")
    for root, _, filenames in os.walk(step_input_dir):
        for filename in filenames[:20]:
            print(os.path.join(root, filename))

# %% [markdown]
# ## 13.7 Hilfsfunktionen: STEP mit Gmsh meshen und Qualitaet messen

# %%
def _safe_float(value, default=np.nan):
    try:
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def _safe_bool(value, default=False):
    if isinstance(value, bool):
        return value
    if pd.isna(value):
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ["true", "1", "yes", "y", "ja", "on"]:
        return True
    if text in ["false", "0", "no", "n", "nein", "off"]:
        return False
    return default


def _gmsh_bbox_diag():
    boxes = []
    for dim, tag in gmsh.model.getEntities():
        try:
            boxes.append(gmsh.model.getBoundingBox(dim, tag))
        except Exception:
            pass

    if not boxes:
        return np.nan

    xmin = min(b[0] for b in boxes)
    ymin = min(b[1] for b in boxes)
    zmin = min(b[2] for b in boxes)
    xmax = max(b[3] for b in boxes)
    ymax = max(b[4] for b in boxes)
    zmax = max(b[5] for b in boxes)

    return float(np.sqrt((xmax - xmin) ** 2 + (ymax - ymin) ** 2 + (zmax - zmin) ** 2))


def _gmsh_mode_settings(detection_mode):
    mode = str(detection_mode)
    if mode == "curvature":
        return {"curvature_points": 35, "size_factor": 0.75, "optimize_netgen": 1}
    if mode == "holes_cylinders":
        return {"curvature_points": 25, "size_factor": 0.85, "optimize_netgen": 1}
    if mode == "small_features":
        return {"curvature_points": 20, "size_factor": 0.55, "optimize_netgen": 1}
    if mode == "small_features_plus_curvature":
        return {"curvature_points": 40, "size_factor": 0.45, "optimize_netgen": 1}
    return {"curvature_points": 0, "size_factor": 1.00, "optimize_netgen": 1}


def mesh_step_with_gmsh(step_path, params, run_id=0, mesh_format="msh"):
    """
    Mesht eine STEP-Datei mit Gmsh.

    params erwartet mindestens:
    - file
    - keepWireEdges
    - smallFeatureToleranceRelative
    - detectionMode
    - useMinAspectRatio
    - minAspectRatio
    - small_feature_size_estimate
    - bbox_diag
    """
    t0 = time.time()
    base = os.path.splitext(os.path.basename(step_path))[0]
    keep_wire_edges = _safe_bool(params.get("keepWireEdges", True), default=True)
    detection_mode = params.get("detectionMode", "standard")
    small_feature = _safe_float(params.get("small_feature_size_estimate"), np.nan)
    bbox_from_features = _safe_float(params.get("bbox_diag"), np.nan)
    tol_rel = _safe_float(params.get("smallFeatureToleranceRelative"), np.nan)
    if pd.isna(tol_rel):
        # Backward-compatible fallback for older sweep files.
        tol_rel = _safe_float(params.get("smallFeatureTolerance", 0.0), 0.0)
    use_min_aspect_ratio = _safe_bool(params.get("useMinAspectRatio", False), default=False)
    min_aspect_ratio_target = _safe_float(params.get("minAspectRatio"), np.nan)

    out_name = (
        f"{base}_run{run_id:05d}_wire{int(keep_wire_edges)}_rtol{tol_rel:.6g}_mode{detection_mode}_usear{int(use_min_aspect_ratio)}_ar{min_aspect_ratio_target:.3g}"
        .replace(".", "p")
        .replace("-", "m")
    )
    out_path = os.path.join(gmsh_output_dir, f"{out_name}.{mesh_format}")

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(base)
        try:
            gmsh.model.occ.importShapes(step_path, highestDimOnly=(not keep_wire_edges))
        except TypeError:
            gmsh.model.occ.importShapes(step_path)
        gmsh.model.occ.synchronize()

        bbox_diag_gmsh = _gmsh_bbox_diag()
        bbox_diag = bbox_from_features if pd.notna(bbox_from_features) and bbox_from_features > 0 else bbox_diag_gmsh

        if pd.isna(small_feature) or small_feature <= 0:
            small_feature = 0.05 * bbox_diag if pd.notna(bbox_diag) and bbox_diag > 0 else 1.0

        settings = _gmsh_mode_settings(detection_mode)
        tol_abs = max(float(tol_rel), 0.0) * small_feature

        # Proxy fuer relative smallFeatureTolerance:
        # - tol_rel = 0 bedeutet: keine zusaetzliche Feature-Unterdrueckung.
        # - groessere tol_rel-Werte erlauben groebere lokale Kantenlaengen.
        # - der freie Parameter bleibt relativ; die absolute Groesse wird nur
        #   fuer Gmsh intern berechnet und protokolliert.
        mesh_size_min = max(tol_abs, small_feature * 0.02, bbox_diag * 1e-5)
        mesh_size_max = max(small_feature * 2.0 * settings["size_factor"], bbox_diag * 0.03)

        if mesh_size_min > mesh_size_max:
            mesh_size_min = mesh_size_max * 0.25

        gmsh.option.setNumber("Mesh.MeshSizeMin", float(mesh_size_min))
        gmsh.option.setNumber("Mesh.MeshSizeMax", float(mesh_size_max))
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", float(settings["curvature_points"]))
        gmsh.option.setNumber("Mesh.Optimize", 1)
        gmsh.option.setNumber("Mesh.OptimizeNetgen", settings["optimize_netgen"])
        if use_min_aspect_ratio and pd.notna(min_aspect_ratio_target):
            try:
                gmsh.option.setNumber("Mesh.OptimizeThreshold", float(min_aspect_ratio_target))
            except Exception:
                pass

        volumes = gmsh.model.getEntities(3)
        wire_entity_count = len(gmsh.model.getEntities(1))
        dim = 3 if len(volumes) > 0 else 2

        gmsh.model.mesh.generate(dim)
        if use_min_aspect_ratio:
            try:
                gmsh.model.mesh.optimize("Netgen")
            except Exception:
                pass
        gmsh.write(out_path)

        node_tags, _, _ = gmsh.model.mesh.getNodes()
        elem_types, elem_tags, _ = gmsh.model.mesh.getElements(dim)
        element_count = int(sum(len(tags) for tags in elem_tags))
        all_elem_tags = [int(tag) for tags in elem_tags for tag in tags]

        qualities = np.array([])
        if all_elem_tags:
            try:
                qualities = np.array(gmsh.model.mesh.getElementQualities(all_elem_tags), dtype=float)
            except Exception:
                qualities = np.array([])

        elapsed = time.time() - t0

        return {
            "file": os.path.basename(step_path),
            "step_path": step_path,
            "mesh_success": True,
            "mesh_file": out_path,
            "dimension": dim,
            "runtime_sec": elapsed,
            "node_count": int(len(node_tags)),
            "element_count": element_count,
            "gmsh_bbox_diag": bbox_diag_gmsh,
            "keepWireEdges": keep_wire_edges,
            "wire_entity_count": wire_entity_count,
            "mesh_size_min": mesh_size_min,
            "mesh_size_max": mesh_size_max,
            "curvature_points": settings["curvature_points"],
            "smallFeatureToleranceRelative": tol_rel,
            "smallFeatureToleranceAbsUsed": tol_abs,
            "detectionMode": detection_mode,
            "useMinAspectRatio": use_min_aspect_ratio,
            "minAspectRatio": min_aspect_ratio_target,
            "quality_min": float(np.min(qualities)) if qualities.size else np.nan,
            "quality_p05": float(np.percentile(qualities, 5)) if qualities.size else np.nan,
            "quality_median": float(np.median(qualities)) if qualities.size else np.nan,
            "quality_mean": float(np.mean(qualities)) if qualities.size else np.nan,
            "quality_max": float(np.max(qualities)) if qualities.size else np.nan,
            "error": "",
        }

    except Exception as exc:
        elapsed = time.time() - t0
        return {
            "file": os.path.basename(step_path),
            "step_path": step_path,
            "mesh_success": False,
            "mesh_file": "",
            "dimension": np.nan,
            "runtime_sec": elapsed,
            "node_count": 0,
            "element_count": 0,
            "gmsh_bbox_diag": np.nan,
            "keepWireEdges": keep_wire_edges,
            "wire_entity_count": np.nan,
            "mesh_size_min": np.nan,
            "mesh_size_max": np.nan,
            "curvature_points": np.nan,
            "smallFeatureToleranceRelative": tol_rel,
            "smallFeatureToleranceAbsUsed": np.nan,
            "detectionMode": detection_mode,
            "useMinAspectRatio": use_min_aspect_ratio,
            "minAspectRatio": min_aspect_ratio_target,
            "quality_min": np.nan,
            "quality_p05": np.nan,
            "quality_median": np.nan,
            "quality_mean": np.nan,
            "quality_max": np.nan,
            "error": str(exc),
        }

    finally:
        gmsh.finalize()


# %% [markdown]
# ## 13.8 Einen einzelnen Gmsh-Testlauf ausfuehren
#
# Diese Zelle ist der sichere erste Test. Sie nimmt die erste hochgeladene
# STEP-Datei und die erste passende Sweep-Zeile.

# %%
if len(step_paths) == 0:
    print("Keine STEP-Dateien hochgeladen. Lade zuerst eine .step/.stp oder .zip hoch.")
else:
    step_lookup = {os.path.basename(p): p for p in step_paths}
    first_file = next((f for f in sweep["file"].unique() if f in step_lookup), os.path.basename(step_paths[0]))
    first_step = step_lookup.get(first_file, step_paths[0])

    first_params = sweep[sweep["file"] == os.path.basename(first_step)].head(1)
    if len(first_params) == 0:
        geom_row = df[df["file"] == os.path.basename(first_step)].head(1)
        if len(geom_row) == 0:
            first_params = pd.DataFrame([{
                "file": os.path.basename(first_step),
                "keepWireEdges": True,
                "smallFeatureToleranceRelative": 0.0,
                "smallFeatureToleranceReference": "small_feature_size_estimate",
                "detectionMode": "standard",
                "useMinAspectRatio": False,
                "minAspectRatio": 0.10,
                "small_feature_size_estimate": np.nan,
                "bbox_diag": np.nan,
            }])
        else:
            g = geom_row.iloc[0]
            first_params = pd.DataFrame([{
                "file": os.path.basename(first_step),
                "keepWireEdges": True,
                "smallFeatureToleranceRelative": 0.25,
                "smallFeatureToleranceReference": "small_feature_size_estimate",
                "detectionMode": g.get("suggested_detection_mode_hint", "standard"),
                "useMinAspectRatio": True,
                "minAspectRatio": g.get("suggested_min_aspect_ratio_start", 0.10),
                "small_feature_size_estimate": g.get("small_feature_size_estimate", np.nan),
                "bbox_diag": g.get("bbox_diag", np.nan),
            }])

    single_result = mesh_step_with_gmsh(first_step, first_params.iloc[0].to_dict(), run_id=0)
    single_result_df = pd.DataFrame([single_result])
    display(single_result_df)
    single_result_df.to_csv(f"{output_dir}/gmsh_single_mesh_result.csv", index=False)

    if single_result["mesh_success"]:
        files.download(single_result["mesh_file"])

# %% [markdown]
# ## 13.9 Optional: Gmsh-Sweep ausfuehren
#
# Starte klein. Ein voller Sweep kann lange dauern und sehr viele Mesh-Dateien
# erzeugen. Fuer den Anfang sind 20 bis 50 Laeufe sinnvoll.

# %%
RUN_FULL_GMSH_SWEEP = False
MAX_GMSH_RUNS = 30

if len(step_paths) == 0:
    print("Keine STEP-Dateien vorhanden.")
else:
    step_lookup = {os.path.basename(p): p for p in step_paths}
    sweep_available = sweep[sweep["file"].isin(step_lookup.keys())].copy()

    if RUN_FULL_GMSH_SWEEP:
        sweep_to_run = sweep_available
    else:
        # Stratified-ish Start: mehrere Dateien, aber nicht gleich alle 3920 Kombinationen.
        sweep_to_run = (
            sweep_available
            .sort_values([
                "file",
                "keepWireEdges",
                "smallFeatureToleranceRelative",
                "detectionMode",
                "useMinAspectRatio",
                "minAspectRatio",
            ])
            .groupby("file", group_keys=False)
            .head(12)
            .head(MAX_GMSH_RUNS)
        )

    print("Verfuegbare Sweep-Zeilen fuer hochgeladene STEP-Dateien:", len(sweep_available))
    print("Tatsaechlich ausgefuehrte Gmsh-Laeufe:", len(sweep_to_run))

    gmsh_results = []
    for run_id, (_, row) in enumerate(sweep_to_run.iterrows(), start=1):
        step_path = step_lookup[row["file"]]
        print(
            f"[{run_id}/{len(sweep_to_run)}] {row['file']} | "
            f"wire={row['keepWireEdges']} | "
            f"rtol={row['smallFeatureToleranceRelative']} | "
            f"mode={row['detectionMode']} | "
            f"use_ar={row['useMinAspectRatio']} | "
            f"ar={row['minAspectRatio']}"
        )
        gmsh_results.append(mesh_step_with_gmsh(step_path, row.to_dict(), run_id=run_id))

    gmsh_results_df = pd.DataFrame(gmsh_results)
    display(gmsh_results_df.head())

    gmsh_results_df.to_csv(f"{output_dir}/gmsh_sweep_results.csv", index=False)

    gmsh_joined = gmsh_results_df.merge(
        df,
        on="file",
        how="left",
        suffixes=("_gmsh", "_geom"),
    )
    gmsh_joined.to_csv(f"{output_dir}/gmsh_sweep_results_joined_with_geometry.csv", index=False)

    print("Erfolgreiche Meshes:", gmsh_results_df["mesh_success"].sum(), "/", len(gmsh_results_df))
    display(
        gmsh_results_df[
            [
                "file",
                "mesh_success",
                "element_count",
                "node_count",
                "runtime_sec",
                "quality_min",
                "quality_p05",
                "quality_mean",
                "keepWireEdges",
                "smallFeatureToleranceRelative",
                "smallFeatureToleranceAbsUsed",
                "detectionMode",
                "useMinAspectRatio",
                "minAspectRatio",
                "error",
            ]
        ].sort_values(["mesh_success", "quality_min"], ascending=[False, False])
    )

# %% [markdown]
# ## 13.10 Score mit effektivem Aspect-Ratio-Schalter
#
# Gmsh nutzt `minAspectRatio` nicht als identischen harten Mesher-Parameter.
# Deshalb wird der Schalter hier effektiv gemacht:
#
# - Aus jedem `.msh` wird pro Element `min_edge / max_edge` berechnet.
# - `aspect_quality_p05` ist das 5%-Perzentil dieser Qualitaet.
# - Wenn `useMinAspectRatio=True`, wird geprueft:
#   `aspect_quality_p05 >= minAspectRatio`.
# - Verletzungen werden im Score bestraft.

# %%
def tetra_edge_aspect_quality(points, tetra_cells):
    if tetra_cells is None or len(tetra_cells) == 0:
        return np.array([])

    p = points[tetra_cells]
    edge_pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    lengths = []
    for i, j in edge_pairs:
        lengths.append(np.linalg.norm(p[:, i, :] - p[:, j, :], axis=1))
    lengths = np.vstack(lengths).T

    min_edge = np.min(lengths, axis=1)
    max_edge = np.max(lengths, axis=1)
    return min_edge / np.maximum(max_edge, 1e-15)


def triangle_edge_aspect_quality(points, tri_cells):
    if tri_cells is None or len(tri_cells) == 0:
        return np.array([])

    p = points[tri_cells]
    edge_pairs = [(0, 1), (1, 2), (2, 0)]
    lengths = []
    for i, j in edge_pairs:
        lengths.append(np.linalg.norm(p[:, i, :] - p[:, j, :], axis=1))
    lengths = np.vstack(lengths).T

    min_edge = np.min(lengths, axis=1)
    max_edge = np.max(lengths, axis=1)
    return min_edge / np.maximum(max_edge, 1e-15)


def aspect_quality_stats_from_mesh(mesh_file):
    empty = {
        "aspect_quality_count": 0,
        "aspect_quality_min": np.nan,
        "aspect_quality_p05": np.nan,
        "aspect_quality_median": np.nan,
        "aspect_quality_mean": np.nan,
        "aspect_quality_max": np.nan,
        "aspect_ratio_p95": np.nan,
        "aspect_ratio_max": np.nan,
        "bad_aspect_ratio_ratio_gt_5": np.nan,
        "bad_aspect_ratio_ratio_gt_10": np.nan,
        "aspect_quality_error": "",
    }
    if not isinstance(mesh_file, str) or mesh_file == "":
        return empty

    try:
        mesh = meshio.read(mesh_file)
        qualities = []
        for block in mesh.cells:
            if block.type in ["tetra", "tetra10"]:
                qualities.append(tetra_edge_aspect_quality(mesh.points, block.data[:, :4]))
            elif block.type in ["triangle", "triangle6"]:
                qualities.append(triangle_edge_aspect_quality(mesh.points, block.data[:, :3]))

        if not qualities:
            raise ValueError("Keine Tetraeder- oder Dreieckselemente gefunden.")

        q = np.concatenate(qualities)
        q = q[np.isfinite(q)]
        if len(q) == 0:
            raise ValueError("Keine endlichen Aspect-Quality-Werte gefunden.")

        aspect_ratio = 1.0 / np.maximum(q, 1e-15)
        return {
            "aspect_quality_count": len(q),
            "aspect_quality_min": float(np.min(q)),
            "aspect_quality_p05": float(np.percentile(q, 5)),
            "aspect_quality_median": float(np.median(q)),
            "aspect_quality_mean": float(np.mean(q)),
            "aspect_quality_max": float(np.max(q)),
            "aspect_ratio_p95": float(np.percentile(aspect_ratio, 95)),
            "aspect_ratio_max": float(np.max(aspect_ratio)),
            "bad_aspect_ratio_ratio_gt_5": float(np.mean(aspect_ratio > 5)),
            "bad_aspect_ratio_ratio_gt_10": float(np.mean(aspect_ratio > 10)),
            "aspect_quality_error": "",
        }
    except Exception as exc:
        out = empty.copy()
        out["aspect_quality_error"] = str(exc)
        return out


if "gmsh_results_df" in globals() and len(gmsh_results_df) > 0:
    aspect_rows = []
    for _, row in gmsh_results_df.iterrows():
        if row.get("mesh_success", False):
            aspect_rows.append(aspect_quality_stats_from_mesh(row.get("mesh_file", "")))
        else:
            aspect_rows.append(aspect_quality_stats_from_mesh(""))

    aspect_df = pd.DataFrame(aspect_rows)
    gmsh_results_scored = pd.concat(
        [gmsh_results_df.reset_index(drop=True), aspect_df.reset_index(drop=True)],
        axis=1,
    )

    res = gmsh_results_scored.copy()
    element_ref = max(res["element_count"].replace(0, np.nan).median(), 1)
    runtime_ref = max(res["runtime_sec"].replace(0, np.nan).median(), 1e-9)

    res["element_cost_norm"] = res["element_count"] / element_ref
    res["runtime_cost_norm"] = res["runtime_sec"] / runtime_ref

    res["min_aspect_ratio_violation"] = 0.0
    active_ar = res["useMinAspectRatio"].fillna(False).astype(bool) & res["minAspectRatio"].notna()
    res.loc[active_ar, "min_aspect_ratio_violation"] = np.maximum(
        0.0,
        res.loc[active_ar, "minAspectRatio"] - res.loc[active_ar, "aspect_quality_p05"].fillna(0.0),
    )
    res["min_aspect_ratio_pass"] = ~active_ar | (res["min_aspect_ratio_violation"] <= 0.0)

    res["quality_score_part"] = (
        45.0 * res["quality_min"].fillna(0)
        + 35.0 * res["quality_p05"].fillna(0)
        + 20.0 * res["quality_mean"].fillna(0)
    )
    res["aspect_penalty"] = (
        15.0 * (1.0 - res["aspect_quality_p05"].fillna(0))
        + 8.0 * res["bad_aspect_ratio_ratio_gt_5"].fillna(1.0)
        + 15.0 * res["bad_aspect_ratio_ratio_gt_10"].fillna(1.0)
        + 80.0 * res["min_aspect_ratio_violation"].fillna(0)
    )
    res["cost_penalty"] = (
        2.0 * res["element_cost_norm"].fillna(10)
        + 1.0 * res["runtime_cost_norm"].fillna(10)
    )
    res["mesh_score"] = (
        100.0 * res["mesh_success"].astype(bool).astype(int)
        + res["quality_score_part"]
        - res["aspect_penalty"]
        - res["cost_penalty"]
    )

    gmsh_results_scored = res
    gmsh_results_scored.to_csv(f"{output_dir}/gmsh_sweep_results_scored.csv", index=False)

    best_gmsh_per_file = (
        gmsh_results_scored
        .sort_values("mesh_score", ascending=False)
        .groupby("file", as_index=False)
        .head(1)
        .sort_values("file")
    )
    best_gmsh_per_file.to_csv(f"{output_dir}/gmsh_best_run_per_file.csv", index=False)

    display(
        gmsh_results_scored[
            [
                "file",
                "mesh_success",
                "mesh_score",
                "quality_min",
                "quality_p05",
                "quality_mean",
                "aspect_quality_p05",
                "aspect_ratio_p95",
                "min_aspect_ratio_pass",
                "keepWireEdges",
                "smallFeatureToleranceRelative",
                "smallFeatureToleranceAbsUsed",
                "detectionMode",
                "useMinAspectRatio",
                "minAspectRatio",
                "element_count",
                "runtime_sec",
                "error",
            ]
        ].sort_values("mesh_score", ascending=False)
    )

    display(
        best_gmsh_per_file[
            [
                "file",
                "mesh_score",
                "quality_min",
                "quality_p05",
                "aspect_quality_p05",
                "aspect_ratio_p95",
                "min_aspect_ratio_pass",
                "keepWireEdges",
                "smallFeatureToleranceRelative",
                "detectionMode",
                "useMinAspectRatio",
                "minAspectRatio",
                "element_count",
                "runtime_sec",
            ]
        ]
    )

# %% [markdown]
# ## 14. Platzhalter: Mesher-Ergebnisse spaeter einlesen
#
# Wenn du spaeter eine Datei mit Mesh-Ergebnissen hast, z.B.
# `mesher_results.csv`, dann sollte sie mindestens diese Spalten enthalten:
#
# - `file`
# - `keepWireEdges`
# - `smallFeatureToleranceRelative`
# - `detectionMode`
# - `useMinAspectRatio`
# - `minAspectRatio`
# - `mesh_success`
# - `element_count`
# - `runtime`
# - `min_quality`
# - `max_aspect_ratio`
# - `geometry_deviation`
#
# Dann kannst du Geometriefeatures und Meshqualitaet verbinden.

# %%
# results_upload = files.upload()
# results_path = next(iter(results_upload.keys()))
# mesh = pd.read_csv(results_path)
#
# merged = mesh.merge(df, on="file", how="left", suffixes=("_mesh", "_geom"))
# display(merged.head())

# %% [markdown]
# ## 15. Platzhalter: Zielscore fuer Meshqualitaet
#
# Passe die Formel an deine echten Qualitaetskriterien an.

# %%
# def compute_quality_score(m):
#     score = 0
#     score += 100 * m["mesh_success"].astype(int)
#     score += 10 * m["min_quality"].fillna(0)
#     score -= 0.001 * m["element_count"].fillna(m["element_count"].median())
#     score -= 0.1 * m["runtime"].fillna(m["runtime"].median())
#     score -= 10 * m["geometry_deviation"].fillna(m["geometry_deviation"].median())
#     return score
#
# merged["quality_score"] = compute_quality_score(merged)
# best = merged.sort_values("quality_score", ascending=False).groupby("file").head(1)
# display(best[["file", "quality_score", "keepWireEdges", "smallFeatureToleranceRelative", "detectionMode", "useMinAspectRatio", "minAspectRatio"]])

# %% [markdown]
# ## 16. Platzhalter: Welche Geometriefeatures bestimmen die optimalen Parameter?

# %%
# target = "quality_score"
# features_for_quality = model_features + [
#     "keepWireEdges",
#     "smallFeatureToleranceRelative",
#     "smallFeatureToleranceAbsUsed",
#     "useMinAspectRatio",
#     "minAspectRatio",
# ]
# features_for_quality = [c for c in features_for_quality if c in merged.columns]
#
# q = merged.dropna(subset=[target]).copy()
# Xq = q[features_for_quality].replace([np.inf, -np.inf], np.nan)
# Xq = Xq.fillna(Xq.median(numeric_only=True))
# yq = q[target]
#
# reg = RandomForestRegressor(n_estimators=500, random_state=42)
# reg.fit(Xq, yq)
#
# q_importance = pd.Series(reg.feature_importances_, index=features_for_quality).sort_values(ascending=False)
# display(q_importance.to_frame("importance"))
#
# plt.figure(figsize=(8, 6))
# q_importance.head(20).sort_values().plot(kind="barh")
# plt.title("Welche Geometrie-/Mesher-Features bestimmen den Quality Score?")
# plt.show()

# %% [markdown]
# ## 17. Export: angereicherte Geometrietabelle

# %%
export_cols = important_cols + ["geometry_cluster"]
export_cols = [c for c in export_cols if c in df.columns]
df[export_cols].to_csv("step_geometry_analysis_enriched.csv", index=False)
df[export_cols].to_csv(f"{output_dir}/step_geometry_analysis_enriched.csv", index=False)
files.download("step_geometry_analysis_enriched.csv")

# %% [markdown]
# ## 18. Alle Analyseergebnisse als ZIP herunterladen

# %%
zip_path = "step_analysis_outputs.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for root, _, filenames in os.walk(output_dir):
        for filename in filenames:
            path = os.path.join(root, filename)
            zf.write(path, arcname=os.path.relpath(path, output_dir))

print("ZIP erstellt:", zip_path)
files.download(zip_path)
