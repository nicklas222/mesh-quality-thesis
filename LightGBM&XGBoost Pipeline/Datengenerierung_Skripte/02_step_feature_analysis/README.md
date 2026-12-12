# STEP Feature Analysis

Dieses Verzeichnis enthaelt ein Startskript fuer Schritt 1 der Mesher-Analyse:
aus STEP-Dateien werden mit FreeCAD geometrische Kennzahlen extrahiert und als
CSV/JSON gespeichert.

## Dateien

- `analyze_step_features.py`: Hauptskript
- `results/`: wird beim ersten Lauf automatisch angelegt

## Schnellstart

Aus dem STEP-Ordner heraus:

```powershell
.\step_feature_analysis\run_analysis.cmd
```

Oder als PowerShell-Skript:

```powershell
.\step_feature_analysis\run_analysis.ps1
```

Falls PowerShell Skripte blockiert:

```powershell
powershell -ExecutionPolicy Bypass -File .\step_feature_analysis\run_analysis.ps1
```

Der Runner sucht automatisch nach FreeCAD. Auf diesem Rechner wurde
FreeCAD 1.1 unter `C:\Program Files\FreeCAD 1.1` gefunden. Der Runner nutzt
bevorzugt `C:\Program Files\FreeCAD 1.1\bin\python.exe`, weil dieser die
FreeCAD-Module sauber importiert und normale Python-Argumente akzeptiert.

Alternativ direkt mit FreeCAD-Python:

```powershell
"C:\Program Files\FreeCAD 1.1\bin\python.exe" .\step_feature_analysis\analyze_step_features.py
```

Oder direkt mit FreeCAD:

```powershell
"C:\Program Files\FreeCAD 1.1\bin\freecadcmd.exe" .\step_feature_analysis\analyze_step_features.py
```

Oder mit einem konkreten FreeCAD-Pfad:

```powershell
python .\step_feature_analysis\analyze_step_features.py --freecad-lib "C:\Program Files\FreeCAD 0.21\bin"
```

## Ergebnisse

Nach dem Lauf entstehen:

- `results/step_geometry_features.csv`
- `results/step_geometry_features.json`

Wichtige Spalten:

- `edge_length_p05`, `edge_length_min`: kleine Kanten
- `effective_edge_length_p05`, `degenerate_edge_count_lt_noise_floor`: robuste
  Kantenwerte ohne numerische Mini-Artefakte
- `face_area_p05`, `face_aspect_proxy_p95`: kleine oder schlanke Flaechen
- `circle_radius_min`, `cylinder_radius_min`: kleine Bohrungen/Radien
- `small_feature_size_estimate`: geschaetzte kleinste relevante Featuregroesse
- `suggested_small_feature_tolerance_start`: Startwert fuer Parameter-Sweeps
- `suggested_detection_mode_hint`: grobe Erkennungsmodus-Kategorie
- `suggested_min_aspect_ratio_start`: vorsichtiger Startwert

## Backend

Das Skript ist FreeCAD-only. Es gibt kein STEP-Text-Fallback mehr. Wenn FreeCAD
nicht importiert werden kann, wird fuer die betroffene Datei eine Fehlerzeile
geschrieben.

## Beispiele

Einzeldatei analysieren:

```powershell
"C:\Program Files\FreeCAD 1.1\bin\python.exe" .\step_feature_analysis\analyze_step_features.py --input .\B40.step
```

Mit JSON pro STEP-Datei:

```powershell
"C:\Program Files\FreeCAD 1.1\bin\python.exe" .\step_feature_analysis\analyze_step_features.py --json-per-file
```
