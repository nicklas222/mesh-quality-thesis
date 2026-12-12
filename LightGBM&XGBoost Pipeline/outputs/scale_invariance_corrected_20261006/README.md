# Vorbereiteter, korrigierter Datenstand vom 06.10.2026

Status: **Training und Neuauswertung vollständig abgeschlossen und geprüft.**
Am 06.10.2026 wurden beide Modelle, die nested OOF-Auswertung, Lernkurven,
Pruning und SHAP mit dem korrigierten Datensatz neu berechnet. Alle 37
Grafik-PDFs wurden gerendert und visuell kontrolliert. `RESULTS.md`,
`validation.json` und `model_bundle.json` dokumentieren die Ergebnisse.
Der historische Thesis-Stand wurde nicht ersetzt.

Die Kohorte umfasst unverÃ¤ndert 500 KÃ¶rper und 4.500 Geometrie-Setting-Zeilen.
Die bereits ausgeschlossene Geometrie `b6545.step` wurde nicht wieder aufgenommen.
QualitÃ¤tswerte, Settings und alle anderen vorhandenen Werte bleiben identisch.
Der historische Run `scale_invariance_20261002`, dessen Modelle und die Thesis
beschreiben weiterhin den alten Datenstand. Sie wurden nicht Ã¼berschrieben.

## Dateien

- `data/source_results/model_metrics/quality_training_dataset_used.csv`:
  korrigierte dimensionslose Trainingsmatrix, 4.500 Zeilen und 130 Spalten.
  Eine identische, leicht auffindbare Kopie liegt unter
  `Thesis_LaTeX_Offline/data/quality_training_dataset_corrected_20261006.csv`.
- `step_features_dimensionless.csv`: eine Zeile je KÃ¶rper, 500 Zeilen und
  80 Spalten einschlieÃŸlich Geometrie-ID. Eine identische Kopie liegt unter
  `Thesis_LaTeX_Offline/data/step_features_corrected_20261006.csv`.
- `data/raw/quality_training_dataset_corrected.csv`: zugehÃ¶rige korrigierte
  Rohmatrix der gleichen 4.500 Beobachtungen. Die Rohwerte behalten ihre
  ursprÃ¼nglichen Einheiten; hier wird Volumen in mmÂ³ gespeichert.
- `data/source_results/model_metrics/prepared_model_features.csv`:
  80 nicht konstante Eingaben fÃ¼r eine spÃ¤tere Auswertung. Dies ist eine
  vorbereitete Liste und keine Aussage Ã¼ber ein bereits trainiertes Modell.
- `applied_corrections.csv`: alle 4.482 belegten Korrekturen je KÃ¶rper/Merkmal
  mit ursprÃ¼nglichen Herkunftshinweisen und Anwendungsstatus.
- `geometry_value_checks.json`: KÃ¶rperflÃ¤che, BBox-FlÃ¤che, Volumen,
  BBox-Diagonale, normiertes Volumen und neues VerhÃ¤ltnis fÃ¼r alle KÃ¶rper.
- `data_preparation_manifest.json`: Ã„nderungen, PrÃ¼fung, Dateihashes und
  unverÃ¤nderte historische Quellen.

`Thesis_LaTeX_Offline/prepared_ml_dataset_20261006.json` verweist ausdrÃ¼cklich
auf diesen vorbereiteten Datenstand. Das bisherige `active_ml_dataset.json`
bleibt dem bisherigen Datensatz und den bisherigen Modellen zugeordnet.

## DurchgefÃ¼hrte Ã„nderungen

1. 375 fehlende Volumenwerte aus der vorhandenen, zuvor belegten Korrekturliste
   ergÃ¤nzt und gegen die gespeicherten CAD-Messungen abgeglichen.
   Im dimensionslosen Datensatz wird jeder Wert durch die dritte Potenz der
   zugehÃ¶rigen BBox-Diagonale geteilt. Das ergÃ¤nzt 3.375 Trainingszellen.
2. 4.107 fehlende FreeCAD-TypzÃ¤hlungen in 13 Spalten auf den belegten Wert
   null gesetzt. Das ergÃ¤nzt 36.963 Trainingszellen. Bereits vorhandene
   ZÃ¤hlungen und sÃ¤mtliche anderen Messwerte bleiben erhalten.
3. Neues Merkmal `feature_surface_area_to_bbox_surface_area` fÃ¼r alle
   500 KÃ¶rper berechnet und in alle neun Settings Ã¼bernommen:

   `KÃ¶rperoberflÃ¤che / (2 * (a*b + a*c + b*c))`

   Dabei sind `a`, `b` und `c` die drei KantenlÃ¤ngen der bereits verwendeten
   orientierten Bounding Box. Der Nenner ist ihre gesamte QuaderoberflÃ¤che,
   nicht ihr Volumen und nicht die OberflÃ¤che eines neu geschÃ¤tzten WÃ¼rfels.
   Die tatsÃ¤chlichen drei BBox-Ausdehnungen werden verwendet. Das VerhÃ¤ltnis
   ist dimensionslos und wird nicht erneut durch die Diagonale normiert.
   Werte Ã¼ber eins bleiben erhalten; sie werden nicht abgeschnitten.

Die 2.500 fachlich nicht definierten Radiusstatistiken je KÃ¶rper/Merkmal
bleiben fehlend, ebenso alle anderen nicht beauftragten Felder. Es erfolgt
kein pauschales `fillna(0)`, keine Rauschfilterung, Rundung oder Ã„nderung
kleiner positiver Restwerte.

Der Offset-FlÃ¤chenzÃ¤hler ist nach dem Einsetzen aller belegten Nullen konstant.
Die Spalte bleibt vollstÃ¤ndig im Datensatz. Nur die vorbereitete Liste fÃ¼r
ein zukÃ¼nftiges Training lÃ¤sst diese konstante Eingabe aus. Die Matrix enthÃ¤lt
79 geometrische Merkmale und zwei Mesher-Parameter als mÃ¶gliche Eingaben;
die Liste enthÃ¤lt 78 nicht konstante geometrische Merkmale und zwei Parameter.

## PrÃ¼fung

Alle gespeicherten CSV-Zellen wurden nach dem Export gelesen und gegen die
Originalzellen sowie den ausdrÃ¼cklich erlaubten Edit-Plan verglichen.
Nicht betroffene Werte bleiben auch als CSV-Zeichenfolgen exakt identisch.
Die Ã„nderungen sind in Rohmatrix, normierter Matrix und KÃ¶rpermatrix konsistent.
Alle neun Settings bleiben je KÃ¶rper vollstÃ¤ndig und eindeutig.

39.500 normierte KÃ¶rper/Merkmal-Werte wurden erneut gegen den vorhandenen
Normierungsvertrag geprÃ¼ft. Das neue VerhÃ¤ltnis wurde zusÃ¤tzlich unabhÃ¤ngig
aus den vorhandenen dimensionslosen FlÃ¤chen- und BBox-Spalten berechnet.
Seine Skalierungseigenschaft wurde algebraisch mit Faktoren 0,01, 1 und 100
geprÃ¼ft. Es wurde keine erneute CAD-Import- oder Meshing-Auswertung ausgefÃ¼hrt.
Datensatz-, Modell- und Thesis-Hashes des bisherigen Stands sind unverÃ¤ndert.

Die PrÃ¼f- und Bearbeitungsskripte liegen unter
`migration/data_correction_20261006/`. Sie verwenden die Ã¼berprÃ¼fte
Korrekturliste, `cad_intrinsic.json` und die vorhandenen `bounding_boxes.csv`.
Sie Ã¼berschreiben keinen bestehenden vorbereiteten Datenstand ungeprÃ¼ft.

Das neue Merkmal ist ein abgeleitetes Formmerkmal. Seine deskriptive Bedeutung ist in den neuen Gain-, Permutations- und
SHAP-Auswertungen erfasst. Eine eindeutige Interpretation als Verschachtelung
folgt daraus nicht.
Die bestehenden Modellkennzahlen dÃ¼rfen diesem korrigierten Datenstand
deshalb nicht zugeordnet werden.


## Abgeschlossene Neuberechnung

1.222 Trials in 22 Studien: 10 äußere und 3 innere Dateigruppen-Folds;
50 Such-Trials plus Referenz je äußerem Fold und Ziel, 100 Such-Trials
plus Referenz je finalem Modell. Beide finalen Modelle liegen in
`analysis/optuna`. Der komplette Modellvertrag steht in `model_bundle.json`.

Die OOF-R²-Werte sind 0,464901 (Minimum Quality) und 0,780176 (Average Quality).
Exact Top-1 beträgt 29,0 %. Das sind Werte des korrigierten Datensatzes.
Die Folds trennen STEP-Dateinamen; Formidentität ist nicht nachgewiesen.
16 Dateien haben identische Deskriptorvektoren in sieben Gruppen, davon
liegen sechs über mehreren äußeren Folds.

Lernkurven: acht Stichprobengrößen, zehn Folds, drei Seeds und feste 600 Bäume.
Pruning: fünf Folds, sieben Stufen und ausschließlich Trainings-Fold-Ränge.
SHAP-Werte, Sample-Indizes und Additivitätsprüfungen sind gespeichert.

Die kontrollierten Einzelgrafiken und die 26-seitige Auswertungs-PDF liegen
unter `Neue_Grafiken_Korrigierte_Daten_20261006` in der Projektwurzel.
`Thesis_LaTeX_Offline/trained_ml_dataset_20261006.json` verweist auf die
neuen Modelle. Der bisherige aktive Thesis-Deskriptor bleibt unverändert.
