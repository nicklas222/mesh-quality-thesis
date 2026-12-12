# %% [markdown]
# # STEP Geometry Feature Analysis + Gmsh Light Sweep
#
# Diese Colab-Version analysiert `step_geometry_features.csv` und fuehrt danach
# einen laufzeitfreundlichen Gmsh-Sweep aus.
#
# Gmsh-Parameter im Sweep:
# - `keepWireEdges`
# - `smallFeatureToleranceRelative`
# - `detectionMode`
#
# Nicht als Gmsh-Parameter:
# - `minAspectRatio`, weil Gmsh diesen Zielparameter nicht sauber erzwingt.
#
# Aspect Ratio wird stattdessen nach dem Meshen gemessen und im Score bewertet.

# %% [markdown]
# ## 1. CSV hochladen

# %%
from google.colab import files

uploaded = files.upload()
csv_path = next(iter(uploaded.keys()))
print("Geladene Datei:", csv_path)

# %% [markdown]
# ## 2. Pakete und Daten vorbereiten

# %%
import os
import glob
import time
import shutil
import zipfile

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier

sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", 200)
pd.set_option("display.max_rows", 120)

output_dir = "step_analysis_outputs"
os.makedirs(output_dir, exist_ok=True)

df = pd.read_csv(csv_path)

meta_cols = [
    "file", "status", "backend", "error",
    "suggested_detection_mode_hint", "suggestion_notes", "step_parser_note",
]

for col in df.columns:
    if col not in meta_cols:
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notna().sum() > 0:
            df[col] = converted

print("Shape:", df.shape)
display(df.head())
display(df.info())

# %% [markdown]
# ## 3. Datenqualitaet

# %%
print("Status:")
display(df["status"].value_counts(dropna=False))

print("Backend:")
display(df["backend"].value_counts(dropna=False))

missing = df.isna().mean().sort_values(ascending=False)
display(missing[missing > 0].head(40).to_frame("missing_ratio"))
missing[missing > 0].to_frame("missing_ratio").to_csv(f"{output_dir}/missing_values.csv")

print("Doppelte Dateinamen:", df["file"].duplicated().sum())

deg_cols = [
    "file",
    "edge_length_p05",
    "effective_edge_length_p05",
    "degenerate_edge_count_lt_noise_floor",
    "degenerate_edge_ratio_lt_noise_floor",
]
deg_cols = [c for c in deg_cols if c in df.columns]

degenerate_edges = (
    df[df.get("degenerate_edge_count_lt_noise_floor", 0).fillna(0) > 0][deg_cols]
    .sort_values("degenerate_edge_ratio_lt_noise_floor", ascending=False)
)
display(degenerate_edges)
degenerate_edges.to_csv(f"{output_dir}/degenerate_edges.csv", index=False)

# %% [markdown]
# ## 4. Wichtige Geometrie-Uebersicht

# %%
display(df["suggested_detection_mode_hint"].value_counts().to_frame("count"))
df["suggested_detection_mode_hint"].value_counts().to_frame("count").to_csv(
    f"{output_dir}/detection_hint_counts.csv"
)

plt.figure(figsize=(8, 4))
sns.countplot(
    data=df,
    y="suggested_detection_mode_hint",
    order=df["suggested_detection_mode_hint"].value_counts().index,
)
plt.title("Verteilung der Detection-Hints")
plt.xlabel("Anzahl STEP-Dateien")
plt.ylabel("")
plt.tight_layout()
plt.savefig(f"{output_dir}/detection_hint_counts.png", dpi=160, bbox_inches="tight")
plt.show()

important_cols = [
    "file",
    "suggested_detection_mode_hint",
    "bbox_diag",
    "bbox_aspect_ratio",
    "face_count",
    "edge_count",
    "small_feature_size_estimate",
    "small_feature_ratio_to_bbox",
    "effective_edge_length_p05",
    "face_area_p05",
    "face_aspect_proxy_p95",
    "circle_radius_min",
    "cylinder_radius_min",
    "curved_entity_ratio",
]
important_cols = [c for c in important_cols if c in df.columns]

for mode, part in df.groupby("suggested_detection_mode_hint"):
    print("\n###", mode)
    display(part[important_cols].sort_values("small_feature_ratio_to_bbox").head(10))

df[important_cols].sort_values(
    ["suggested_detection_mode_hint", "small_feature_ratio_to_bbox"]
).to_csv(f"{output_dir}/important_geometry_features.csv", index=False)

# %% [markdown]
# ## 5. Deskriptive Statistik und Ausreisser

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
]
feature_cols = [c for c in feature_cols if c in df.columns]

desc = df[feature_cols].describe(
    percentiles=[0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
).T
display(desc)
desc.to_csv(f"{output_dir}/feature_descriptive_statistics.csv")

by_hint = df.groupby("suggested_detection_mode_hint")[feature_cols].median(numeric_only=True)
display(by_hint)
by_hint.to_csv(f"{output_dir}/feature_medians_by_detection_hint.csv")

print("Kleinste relative Features:")
display(df[["file", "small_feature_ratio_to_bbox", "suggested_detection_mode_hint"]].sort_values("small_feature_ratio_to_bbox").head(15))

print("Groesste schlanke Flaechen:")
display(df[["file", "face_aspect_proxy_p95", "suggested_detection_mode_hint"]].sort_values("face_aspect_proxy_p95", ascending=False).head(15))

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
outliers.to_csv(f"{output_dir}/iqr_outliers.csv", index=False)

# %% [markdown]
# ## 6. Feature-Varianz fuer ML

# %%
exclude_cols = [
    "file", "status", "backend", "error",
    "suggested_detection_mode_hint", "suggestion_notes", "step_parser_note",
]

numeric_cols = (
    df.drop(columns=exclude_cols, errors="ignore")
    .select_dtypes(include=[np.number])
    .columns
    .tolist()
)

X_var = df[numeric_cols].replace([np.inf, -np.inf], np.nan).copy()

count_like_cols = [
    c for c in X_var.columns
    if c.endswith("_count") or c.startswith("entity_") or c.startswith("freecad_")
]
X_var[count_like_cols] = X_var[count_like_cols].fillna(0)

imputer = SimpleImputer(strategy="median")
X_var_imp = pd.DataFrame(imputer.fit_transform(X_var), columns=X_var.columns)

X_var_minmax = pd.DataFrame(
    MinMaxScaler().fit_transform(X_var_imp),
    columns=X_var_imp.columns,
)

variance_report = pd.DataFrame({
    "raw_variance": X_var_imp.var(axis=0),
    "scaled_variance_0_1": X_var_minmax.var(axis=0),
    "missing_ratio": X_var.isna().mean(),
    "unique_count": X_var_imp.nunique(),
    "unique_ratio": X_var_imp.nunique() / len(X_var_imp),
    "zero_ratio": (X_var_imp == 0).mean(),
}).sort_values("scaled_variance_0_1", ascending=False)

display(variance_report.head(50))
variance_report.to_csv(f"{output_dir}/feature_variance_ranking.csv")

low_variance_threshold = 1e-4
constant_features = variance_report[variance_report["unique_count"] <= 1]
low_variance_features = variance_report[variance_report["scaled_variance_0_1"] < low_variance_threshold]

print("Numerische Features:", len(variance_report))
print("Konstante Features:", len(constant_features))
print("Low-Variance Features:", len(low_variance_features))

constant_features.to_csv(f"{output_dir}/constant_features.csv")
low_variance_features.to_csv(f"{output_dir}/low_variance_features.csv")

plt.figure(figsize=(10, 9))
variance_report["scaled_variance_0_1"].head(35).sort_values().plot(kind="barh")
plt.title("Top Features nach skalierter Varianz")
plt.xlabel("Varianz nach MinMax-Skalierung")
plt.tight_layout()
plt.savefig(f"{output_dir}/top_feature_variance.png", dpi=160, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 7. Korrelation, PCA, Clustering

# %%
numeric_df = df.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
numeric_df = numeric_df.dropna(axis=1, thresh=max(5, int(0.5 * len(df))))
numeric_df = numeric_df.fillna(numeric_df.median(numeric_only=True))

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
]
heat_cols = [c for c in heat_cols if c in numeric_df.columns]

plt.figure(figsize=(12, 9))
sns.heatmap(numeric_df[heat_cols].corr(method="spearman"), cmap="coolwarm", center=0)
plt.title("Spearman-Korrelation wichtiger Geometriefeatures")
plt.tight_layout()
plt.savefig(f"{output_dir}/spearman_heatmap.png", dpi=160, bbox_inches="tight")
plt.show()

pca_features = heat_cols.copy()
X = df[pca_features].copy().replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median(numeric_only=True))

for col in X.columns:
    if (X[col] >= 0).all() and X[col].max() > 10 * max(X[col].median(), 1e-12):
        X[col] = np.log10(X[col] + 1e-12)

Xs = StandardScaler().fit_transform(X)

pca = PCA(n_components=2, random_state=42)
pcs = pca.fit_transform(Xs)

pca_df = df[["file", "suggested_detection_mode_hint"]].copy()
pca_df["PC1"] = pcs[:, 0]
pca_df["PC2"] = pcs[:, 1]
pca_df.to_csv(f"{output_dir}/pca_projection.csv", index=False)

print("PCA explained variance:", pca.explained_variance_ratio_)

plt.figure(figsize=(9, 6))
sns.scatterplot(data=pca_df, x="PC1", y="PC2", hue="suggested_detection_mode_hint", s=90)
plt.title("PCA der STEP-Geometrien")
plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()
plt.savefig(f"{output_dir}/pca_projection.png", dpi=160, bbox_inches="tight")
plt.show()

k = 4
kmeans = KMeans(n_clusters=k, random_state=42, n_init=30)
df["geometry_cluster"] = kmeans.fit_predict(Xs)
pca_df["geometry_cluster"] = df["geometry_cluster"]

cluster_table = df.groupby(["geometry_cluster", "suggested_detection_mode_hint"]).size().unstack(fill_value=0)
display(cluster_table)
cluster_table.to_csv(f"{output_dir}/cluster_detection_crosstab.csv")

cluster_summary = df.groupby("geometry_cluster")[feature_cols].median(numeric_only=True)
display(cluster_summary)
cluster_summary.to_csv(f"{output_dir}/cluster_feature_medians.csv")

# %% [markdown]
# ## 8. Detection-Hint Feature Importance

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
]
model_features = [c for c in model_features if c in df.columns]

X_model = df[model_features].replace([np.inf, -np.inf], np.nan)
X_model = X_model.fillna(X_model.median(numeric_only=True))
y = df["suggested_detection_mode_hint"]

clf = RandomForestClassifier(n_estimators=400, random_state=42, class_weight="balanced")
clf.fit(X_model, y)

importance = pd.Series(clf.feature_importances_, index=model_features).sort_values(ascending=False)
display(importance.to_frame("importance"))
importance.to_frame("importance").to_csv(f"{output_dir}/random_forest_detection_hint_importance.csv")

plt.figure(figsize=(8, 5))
importance.head(15).sort_values().plot(kind="barh")
plt.title("Feature Importance fuer Detection-Hint")
plt.tight_layout()
plt.savefig(f"{output_dir}/random_forest_detection_hint_importance.png", dpi=160, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 9. Gmsh installieren

# %%
!apt-get update -qq
!apt-get install -y -qq libglu1-mesa
!pip install -q gmsh meshio

import gmsh
import meshio

step_input_dir = "step_inputs"
gmsh_output_dir = f"{output_dir}/gmsh_mesh_outputs"
os.makedirs(step_input_dir, exist_ok=True)
os.makedirs(gmsh_output_dir, exist_ok=True)

print("Gmsh bereit.")

# %% [markdown]
# ## 10. STEP-Dateien hochladen
#
# Lade hier eine ZIP mit den STEP-Dateien hoch.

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

# %% [markdown]
# ## 11. Schlanker Mesher-Sweep
#
# Parameter:
# - `keepWireEdges`
# - `smallFeatureToleranceRelative`
# - `detectionMode`
#
# Aspect Ratio wird nur als Ergebnis gemessen.

# %%
RUN_FULL_GMSH_SWEEP = False
MAX_GMSH_RUNS = 250
RUNS_PER_FILE = 4

KEEP_WIRE_EDGES_VALUES = [False, True]
SMALL_FEATURE_TOLERANCE_RELATIVE_VALUES = [0.0, 0.25, 0.50]


def detection_modes_for_hint(mode_hint):
    modes = ["standard"]
    if mode_hint == "holes_cylinders":
        modes.append("holes_cylinders")
    elif mode_hint == "curvature_or_nurbs":
        modes.append("curvature")
    elif mode_hint == "small_features_plus_curvature":
        modes.extend(["small_features", "curvature"])
    return list(dict.fromkeys(modes))


def make_sweep_rows(row):
    file = row["file"]
    sf = row.get("small_feature_size_estimate", np.nan)
    bbox = row.get("bbox_diag", np.nan)
    mode_hint = row.get("suggested_detection_mode_hint", "standard")

    rows = []
    for keep_wire_edges in KEEP_WIRE_EDGES_VALUES:
        for tol_rel in SMALL_FEATURE_TOLERANCE_RELATIVE_VALUES:
            for mode in detection_modes_for_hint(mode_hint):
                rows.append({
                    "file": file,
                    "keepWireEdges": keep_wire_edges,
                    "smallFeatureToleranceRelative": tol_rel,
                    "smallFeatureToleranceAbsPreview": float(tol_rel * sf) if pd.notna(sf) and sf > 0 else np.nan,
                    "detectionMode": mode,
                    "source_detection_hint": mode_hint,
                    "small_feature_size_estimate": sf,
                    "bbox_diag": bbox,
                })
    return rows


sweep = pd.DataFrame([r for _, row in df.iterrows() for r in make_sweep_rows(row)])
print("Sweep-Groesse komplett:", sweep.shape)
display(sweep.head())
sweep.to_csv(f"{output_dir}/mesher_parameter_sweep_plan_light.csv", index=False)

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
    return str(value).strip().lower() in ["true", "1", "yes", "ja", "on"]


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
    return float(np.sqrt((xmax - xmin)**2 + (ymax - ymin)**2 + (zmax - zmin)**2))


def _gmsh_mode_settings(detection_mode):
    mode = str(detection_mode)
    if mode == "curvature":
        return {"curvature_points": 20, "size_factor": 0.85}
    if mode == "holes_cylinders":
        return {"curvature_points": 16, "size_factor": 0.90}
    if mode == "small_features":
        return {"curvature_points": 20, "size_factor": 0.70}
    return {"curvature_points": 0, "size_factor": 1.10}


def mesh_step_with_gmsh(step_path, params, run_id=0):
    t0 = time.time()
    base = os.path.splitext(os.path.basename(step_path))[0]

    keep_wire_edges = _safe_bool(params.get("keepWireEdges", False))
    detection_mode = params.get("detectionMode", "standard")
    small_feature = _safe_float(params.get("small_feature_size_estimate"), np.nan)
    bbox_from_features = _safe_float(params.get("bbox_diag"), np.nan)
    tol_rel = _safe_float(params.get("smallFeatureToleranceRelative"), 0.0)

    out_name = (
        f"{base}_run{run_id:05d}_wire{int(keep_wire_edges)}_"
        f"rtol{tol_rel:.3g}_mode{detection_mode}"
    ).replace(".", "p").replace("-", "m")
    out_path = os.path.join(gmsh_output_dir, f"{out_name}.msh")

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
        tol_abs = max(tol_rel, 0.0) * small_feature

        mesh_size_min = max(tol_abs, small_feature * 0.03, bbox_diag * 1e-5)
        mesh_size_max = max(small_feature * 2.5 * settings["size_factor"], bbox_diag * 0.04)
        if mesh_size_min > mesh_size_max:
            mesh_size_min = mesh_size_max * 0.25

        gmsh.option.setNumber("Mesh.MeshSizeMin", float(mesh_size_min))
        gmsh.option.setNumber("Mesh.MeshSizeMax", float(mesh_size_max))
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", float(settings["curvature_points"]))
        gmsh.option.setNumber("Mesh.Optimize", 1)

        volumes = gmsh.model.getEntities(3)
        dim = 3 if len(volumes) > 0 else 2

        gmsh.model.mesh.generate(dim)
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

        return {
            "file": os.path.basename(step_path),
            "step_path": step_path,
            "mesh_success": True,
            "mesh_file": out_path,
            "dimension": dim,
            "runtime_sec": time.time() - t0,
            "node_count": int(len(node_tags)),
            "element_count": element_count,
            "gmsh_bbox_diag": bbox_diag_gmsh,
            "keepWireEdges": keep_wire_edges,
            "smallFeatureToleranceRelative": tol_rel,
            "smallFeatureToleranceAbsUsed": tol_abs,
            "detectionMode": detection_mode,
            "mesh_size_min": mesh_size_min,
            "mesh_size_max": mesh_size_max,
            "curvature_points": settings["curvature_points"],
            "quality_min": float(np.min(qualities)) if qualities.size else np.nan,
            "quality_p05": float(np.percentile(qualities, 5)) if qualities.size else np.nan,
            "quality_mean": float(np.mean(qualities)) if qualities.size else np.nan,
            "quality_max": float(np.max(qualities)) if qualities.size else np.nan,
            "error": "",
        }

    except Exception as exc:
        return {
            "file": os.path.basename(step_path),
            "step_path": step_path,
            "mesh_success": False,
            "mesh_file": "",
            "dimension": np.nan,
            "runtime_sec": time.time() - t0,
            "node_count": 0,
            "element_count": 0,
            "gmsh_bbox_diag": np.nan,
            "keepWireEdges": keep_wire_edges,
            "smallFeatureToleranceRelative": tol_rel,
            "smallFeatureToleranceAbsUsed": np.nan,
            "detectionMode": detection_mode,
            "mesh_size_min": np.nan,
            "mesh_size_max": np.nan,
            "curvature_points": np.nan,
            "quality_min": np.nan,
            "quality_p05": np.nan,
            "quality_mean": np.nan,
            "quality_max": np.nan,
            "error": str(exc),
        }
    finally:
        gmsh.finalize()

# %% [markdown]
# ## 12. Sweep ausfuehren

# %%
if len(step_paths) == 0:
    print("Keine STEP-Dateien vorhanden.")
else:
    step_lookup = {os.path.basename(p): p for p in step_paths}
    sweep_available = sweep[sweep["file"].isin(step_lookup.keys())].copy()

    if RUN_FULL_GMSH_SWEEP:
        sweep_to_run = sweep_available.copy()
    else:
        tol_order = {0.0: 0, 0.25: 1, 0.50: 2}
        sweep_available["tol_priority"] = sweep_available["smallFeatureToleranceRelative"].map(tol_order).fillna(99)
        sweep_available["wire_priority"] = sweep_available["keepWireEdges"].astype(int)
        sweep_available["mode_priority"] = np.where(sweep_available["detectionMode"] == "standard", 0, 1)

        sweep_to_run = (
            sweep_available
            .sort_values(["file", "wire_priority", "tol_priority", "mode_priority"])
            .groupby("file", group_keys=False)
            .head(RUNS_PER_FILE)
            .head(MAX_GMSH_RUNS)
            .drop(columns=["tol_priority", "wire_priority", "mode_priority"], errors="ignore")
        )

    print("Verfuegbare Sweep-Zeilen:", len(sweep_available))
    print("Tatsaechlich ausgefuehrte Laeufe:", len(sweep_to_run))

    gmsh_results = []
    for run_id, (_, row) in enumerate(sweep_to_run.iterrows(), start=1):
        step_path = step_lookup[row["file"]]
        print(
            f"[{run_id}/{len(sweep_to_run)}] "
            f"{row['file']} | wire={row['keepWireEdges']} | "
            f"rtol={row['smallFeatureToleranceRelative']} | mode={row['detectionMode']}"
        )
        gmsh_results.append(mesh_step_with_gmsh(step_path, row.to_dict(), run_id=run_id))

    gmsh_results_df = pd.DataFrame(gmsh_results)
    display(gmsh_results_df.head())
    gmsh_results_df.to_csv(f"{output_dir}/gmsh_sweep_results_light.csv", index=False)

    print("Erfolgreiche Meshes:", gmsh_results_df["mesh_success"].sum(), "/", len(gmsh_results_df))

# %% [markdown]
# ## 13. Aspect Ratio messen und Score berechnen

# %%
def tetra_aspect_quality(points, cells):
    if cells is None or len(cells) == 0:
        return np.array([])
    p = points[cells]
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    lengths = [np.linalg.norm(p[:, i, :] - p[:, j, :], axis=1) for i, j in pairs]
    lengths = np.vstack(lengths).T
    return np.min(lengths, axis=1) / np.maximum(np.max(lengths, axis=1), 1e-15)


def triangle_aspect_quality(points, cells):
    if cells is None or len(cells) == 0:
        return np.array([])
    p = points[cells]
    pairs = [(0, 1), (1, 2), (2, 0)]
    lengths = [np.linalg.norm(p[:, i, :] - p[:, j, :], axis=1) for i, j in pairs]
    lengths = np.vstack(lengths).T
    return np.min(lengths, axis=1) / np.maximum(np.max(lengths, axis=1), 1e-15)


def aspect_stats_from_mesh(mesh_file):
    empty = {
        "aspect_quality_p05": np.nan,
        "aspect_quality_mean": np.nan,
        "aspect_ratio_p95": np.nan,
        "aspect_ratio_max": np.nan,
        "bad_aspect_ratio_ratio_gt_5": np.nan,
        "bad_aspect_ratio_ratio_gt_10": np.nan,
    }
    if not isinstance(mesh_file, str) or mesh_file == "":
        return empty

    try:
        mesh = meshio.read(mesh_file)
        qs = []
        for block in mesh.cells:
            if block.type in ["tetra", "tetra10"]:
                qs.append(tetra_aspect_quality(mesh.points, block.data[:, :4]))
            elif block.type in ["triangle", "triangle6"]:
                qs.append(triangle_aspect_quality(mesh.points, block.data[:, :3]))
        if not qs:
            return empty
        q = np.concatenate(qs)
        q = q[np.isfinite(q)]
        if len(q) == 0:
            return empty
        ar = 1.0 / np.maximum(q, 1e-15)
        return {
            "aspect_quality_p05": float(np.percentile(q, 5)),
            "aspect_quality_mean": float(np.mean(q)),
            "aspect_ratio_p95": float(np.percentile(ar, 95)),
            "aspect_ratio_max": float(np.max(ar)),
            "bad_aspect_ratio_ratio_gt_5": float(np.mean(ar > 5)),
            "bad_aspect_ratio_ratio_gt_10": float(np.mean(ar > 10)),
        }
    except Exception:
        return empty


aspect_df = pd.DataFrame([
    aspect_stats_from_mesh(row["mesh_file"]) if row["mesh_success"] else aspect_stats_from_mesh("")
    for _, row in gmsh_results_df.iterrows()
])

gmsh_results_scored = pd.concat(
    [gmsh_results_df.reset_index(drop=True), aspect_df.reset_index(drop=True)],
    axis=1,
)

res = gmsh_results_scored.copy()

element_ref = max(res["element_count"].replace(0, np.nan).median(), 1)
runtime_ref = max(res["runtime_sec"].replace(0, np.nan).median(), 1e-9)

res["element_cost_norm"] = res["element_count"] / element_ref
res["runtime_cost_norm"] = res["runtime_sec"] / runtime_ref

res["quality_score_part"] = (
    45.0 * res["quality_min"].fillna(0)
    + 35.0 * res["quality_p05"].fillna(0)
    + 20.0 * res["quality_mean"].fillna(0)
)

res["aspect_penalty"] = (
    15.0 * (1.0 - res["aspect_quality_p05"].fillna(0))
    + 8.0 * res["bad_aspect_ratio_ratio_gt_5"].fillna(1.0)
    + 15.0 * res["bad_aspect_ratio_ratio_gt_10"].fillna(1.0)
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
            "aspect_ratio_max",
            "bad_aspect_ratio_ratio_gt_5",
            "element_count",
            "runtime_sec",
            "keepWireEdges",
            "smallFeatureToleranceRelative",
            "smallFeatureToleranceAbsUsed",
            "detectionMode",
            "error",
        ]
    ].sort_values("mesh_score", ascending=False)
)

best_gmsh_per_file = (
    gmsh_results_scored
    .sort_values("mesh_score", ascending=False)
    .groupby("file", as_index=False)
    .head(1)
    .sort_values("file")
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
            "element_count",
            "runtime_sec",
            "keepWireEdges",
            "smallFeatureToleranceRelative",
            "detectionMode",
        ]
    ]
)

gmsh_results_scored.to_csv(f"{output_dir}/gmsh_sweep_results_scored_light.csv", index=False)
best_gmsh_per_file.to_csv(f"{output_dir}/gmsh_best_run_per_file_light.csv", index=False)

files.download(f"{output_dir}/gmsh_sweep_results_scored_light.csv")
files.download(f"{output_dir}/gmsh_best_run_per_file_light.csv")

# %% [markdown]
# ## 14. Mit Geometriefeatures verbinden

# %%
best_joined = best_gmsh_per_file.merge(
    df,
    on="file",
    how="left",
    suffixes=("_mesh", "_geom"),
)

best_joined_cols = [
    "file",
    "mesh_score",
    "keepWireEdges",
    "smallFeatureToleranceRelative",
    "detectionMode",
    "quality_min",
    "quality_p05",
    "aspect_quality_p05",
    "aspect_ratio_p95",
    "element_count",
    "runtime_sec",
    "small_feature_ratio_to_bbox",
    "face_aspect_proxy_p95",
    "curved_entity_ratio",
    "effective_edge_length_p05",
    "geometry_cluster",
]
best_joined_cols = [c for c in best_joined_cols if c in best_joined.columns]

display(best_joined[best_joined_cols])
best_joined.to_csv(f"{output_dir}/gmsh_best_run_joined_with_geometry_light.csv", index=False)
files.download(f"{output_dir}/gmsh_best_run_joined_with_geometry_light.csv")

# %% [markdown]
# ## 15. Alle Ergebnisse als ZIP herunterladen

# %%
zip_path = "step_analysis_outputs.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for root, _, filenames in os.walk(output_dir):
        for filename in filenames:
            path = os.path.join(root, filename)
            zf.write(path, arcname=os.path.relpath(path, output_dir))

print("ZIP erstellt:", zip_path)
files.download(zip_path)
