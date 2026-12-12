# mesh_parameter_ml

`mesh_parameter_ml` ist ein lokales Python-Projekt für eine produktionsnahe ML-Pipeline zur automatischen Empfehlung von Gmsh-Parameterkombinationen für viele STEP-Dateien.

Die Pipeline extrahiert Geometriefeatures, erzeugt einen begrenzten Gmsh-Sweep, bewertet Meshqualität und Laufzeit, trainiert ein Standard-Gate und einen Ranker und evaluiert anschließend, wie viele Gmsh-Läufe eine Policy spart.

## Installation

```bash
cd mesh_parameter_ml
python -m pip install -e .
```

Für Entwicklung und Tests:

```bash
python -m pip install -e ".[dev]"
pytest
```

Gmsh ist optional:

```bash
python -m pip install -e ".[gmsh]"
```

Wenn `lightgbm` fehlt, brechen Trainingsbefehle mit einem klaren Installationshinweis ab. Wenn `gmsh` fehlt, werden Gmsh-Läufe als Statuszeilen protokolliert; vorhandene `scored_runs` können weiter für Dataset, Training und Reporting verwendet werden.

## Beispielablauf

STEP-Dateien liegen standardmäßig unter `data/step_files`.

Wenn die STEP-Dateien in einem ZIP mit innerem Unterordner liegen, kann der Archivordner direkt übergeben werden. Die Pipeline entpackt ZIP-Dateien resume-fähig nach `data/raw/extracted_step_archives` und sucht danach rekursiv nach `.step/.stp`.

```powershell
.\meshml.cmd prepare-step-files --step-dir "C:\Users\Lenovo\Desktop\step Dateien für Test\abc_dataset_chunks_0005_0006" --config configs/default.yaml
.\meshml.cmd run-all --step-dir "C:\Users\Lenovo\Desktop\step Dateien für Test\abc_dataset_chunks_0005_0006" --config configs/default.yaml
```

Für einen kleinen Testlauf ohne vollständige Entpackung:

```powershell
.\meshml.cmd run-all --step-dir "C:\Users\Lenovo\Desktop\step Dateien für Test\abc_dataset_chunks_0005_0006" --max-step-files 50 --config configs/default.yaml
```

Wenn im Ordner sowohl ein kombiniertes `.zip` als auch `.7z`-Chunks liegen, wird bevorzugt das `.zip` verwendet, damit derselbe Chunk nicht doppelt entpackt wird. `.7z` wird optional über `py7zr` unterstützt:

```powershell
python -m pip install -e ".[archives]"
```

```bash
meshml extract-features --step-dir data/step_files --out data/processed --config configs/default.yaml
meshml cluster-geometries --features data/processed/geometry_features.parquet --config configs/default.yaml
meshml build-sweep --features data/processed/geometry_features.parquet --out data/processed/sweep_plan.parquet --config configs/default.yaml
meshml run-sweep --sweep data/processed/sweep_plan.parquet --step-dir data/step_files --config configs/default.yaml
meshml analyze-meshes --runs data/processed/gmsh_runs.parquet --config configs/default.yaml
meshml score-runs --mesh-features data/processed/mesh_features.parquet --config configs/default.yaml
meshml build-dataset --scored-runs data/processed/scored_runs.parquet --geometry-features data/processed/geometry_features.parquet --config configs/default.yaml
meshml train-gate --dataset data/processed/ml_dataset.parquet --config configs/default.yaml
meshml train-ranker --dataset data/processed/ml_dataset.parquet --config configs/default.yaml
meshml train-auxiliary --dataset data/processed/ml_dataset.parquet --config configs/default.yaml
meshml evaluate-policy --dataset data/processed/ml_dataset.parquet --config configs/default.yaml
meshml report --config configs/default.yaml
```

Komplettlauf:

```bash
meshml run-all --step-dir data/step_files --config configs/default.yaml
```

Unter Windows kann es passieren, dass `meshml` nach der Installation nicht gefunden wird, obwohl das Paket korrekt installiert ist. Dann fehlt der Python-`Scripts`-Ordner in `PATH`.

Direkte Alternativen:

```powershell
python -m mesh_parameter_ml.cli --help
.\meshml.ps1 --help
& "$env:LOCALAPPDATA\Python\pythoncore-3.14-64\Scripts\meshml.exe" --help
```

Für die aktuelle PowerShell-Sitzung kann der Scripts-Ordner so ergänzt werden:

```powershell
$env:Path += ";$env:LOCALAPPDATA\Python\pythoncore-3.14-64\Scripts"
meshml --help
```

Wenn keine STEP-Dateien vorhanden sind, meldet die Pipeline ausdrücklich, dass keine `.step` oder `.stp` Dateien gefunden wurden.

## Erwartete Input-Daten

Input sind STEP-Dateien mit Endung `.step` oder `.stp`. Die Feature-Extraktion versucht zuerst FreeCAD/OpenCascade und nutzt Gmsh als Fallback. Sind exakte CAD-Features nicht verfügbar, werden fehlende Werte als `NaN` gespeichert und `import_error` enthält die Ursache.

Vorhandene Mesh- oder Score-Tabellen können direkt ab `analyze-meshes`, `score-runs` oder `build-dataset` weiterverarbeitet werden.

## Ordnerstruktur

```text
mesh_parameter_ml/
  configs/default.yaml
  data/
    step_files/
    raw/
    processed/
    models/
    reports/
  src/mesh_parameter_ml/
  scripts/
  tests/
```

Wichtige Artefakte:

- `data/processed/geometry_features.parquet` und `.csv`
- `data/processed/geometry_clusters.csv`
- `data/processed/sweep_plan.parquet`
- `data/processed/gmsh_runs.parquet`
- `data/processed/mesh_features.parquet`
- `data/processed/scored_runs.parquet` und `.csv`
- `data/processed/ml_dataset.parquet` und `.csv`
- `data/models/*.joblib`
- `data/reports/*.csv`, `*.png`, `summary.md`

## Was die Modelle tun

Das Standard-Gate ist ein `LightGBMClassifier`. Es sieht nur Geometriefeatures und den Geometriecluster und entscheidet, ob der Standardkandidat voraussichtlich gut genug ist.

Der Ranker ist ein `LightGBM LGBMRanker` mit `objective="lambdarank"`. Er sieht Geometriefeatures, Cluster und Parameterfeatures und sortiert alternative Gmsh-Kandidaten.

Zusatzmodelle schätzen optional Ausfallrisiko, Laufzeit, Elementzahl und Lift gegenüber dem Standard. Diese Modelle bestimmen nicht direkt die Hauptsortierung, liefern aber Risk Scores und Reporting-Signale.

## Warum Gate und Ranker getrennt sind

Das Gate beantwortet eine binäre Betriebsfrage: Standard reicht oder nicht. Der Ranker beantwortet eine Listenfrage: Welche Alternativen sind die besten Kandidaten, falls mehr getestet werden soll.

Diese Trennung macht die Policy kontrollierbar. Man kann verpasste Verbesserungschancen stärker bestrafen, ohne den Ranker künstlich zu verzerren.

## Evaluation interpretieren

Die Evaluation simuliert auf Validation/Test:

- Full Sweep kennt alle beobachteten Kandidaten.
- Die Policy wählt nur Standard, Standard plus Top-2 oder Standard plus Top-3.
- Bewertet wird der beste tatsächlich beobachtete Score innerhalb der Policy-Kandidaten.

Wichtige Metriken:

- **Policy-Regret**: bester Full-Sweep-Score minus bester Policy-Score. Niedriger ist besser.
- **Runs saved**: Anteil eingesparter Kandidaten gegenüber vollständigem Sweep. Höher ist besser.
- **False deviations**: Policy testet mehr als Standard, obwohl Standard gut genug war.
- **Missed opportunities**: Policy bleibt bei Standard-only, obwohl Verbesserungspotenzial vorhanden war.
- **Top3 Oracle Regret**: theoretischer Regret, wenn man aus den empfohlenen Top-3 Kandidaten den besten beobachteten wählen könnte.

## Hinweise für große Datensätze

Für 10.000 bis 100.000 Dateien sollte man inkrementell arbeiten:

- Feature-Extraktion und Gmsh-Läufe sind resume-fähig.
- `max_runs` und `max_runs_per_file` begrenzen Batchläufe.
- `build_candidate_grid()` erzeugt einen heuristischen Kandidatenraum statt eines blinden Kreuzprodukts.
- Parquet ist das bevorzugte Format für große Tabellen; CSV wird zusätzlich für Debugging geschrieben.
- Der Train/Test-Split erfolgt immer gruppiert nach `file`, niemals zeilenweise.

## Resume-Strategie

Vorhandene Ausgaben werden standardmäßig wiederverwendet. Bereits extrahierte Geometriefeatures, protokollierte Gmsh-Läufe und analysierte Meshes werden nicht unnötig neu berechnet.

Mit `--force` können Schritte erneut ausgeführt werden, wenn ein Artefakt bewusst aktualisiert werden soll.

## Debugging defekter STEP-Dateien

Defekte STEP-Dateien brechen die Pipeline nicht ab. Jede Datei erhält eine Statuszeile:

- `import_success`
- `import_backend`
- `import_error`
- `geometry_quality_flags`

Gmsh-Fehler werden analog in `gmsh_runs` gespeichert:

- `gmsh_success`
- `gmsh_error`
- `runtime_sec`
- `status`

Für die Suche nach Problemfällen sind `data/reports/bad_cases.csv` und `data/reports/summary.md` die wichtigsten Einstiegspunkte.
