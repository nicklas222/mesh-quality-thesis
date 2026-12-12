"""Record the completed rerun without changing historical thesis results."""
from pathlib import Path
import hashlib,json
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parent
WORKSPACE=next(p for p in ROOT.parents if (p/'project_paths.json').is_file())
THESIS=WORKSPACE/'Thesis_LaTeX_Offline'
validation=json.loads((ROOT/'validation.json').read_text())
assert validation['numeric_validation']=='passed' and validation['visual_validation']=='passed'
assert json.loads((ROOT/'packaged_pdf_validation.json').read_text())['passed']
bundle=json.loads((ROOT/'model_bundle.json').read_text())
bundle['source_code_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.rglob('*.py')}
bundle['finished_at']=datetime.now(timezone.utc).isoformat()
(ROOT/'model_bundle.json').write_text(json.dumps(bundle,indent=2),encoding='utf-8')
prefix='../LightGBM&XGBoost Pipeline/outputs/scale_invariance_corrected_20261006/'
descriptor={'status':'complete','training_performed':True,'training_dataset':'data/quality_training_dataset_corrected_20261006.csv',
            'geometry_dataset':'data/step_features_corrected_20261006.csv',
            'run_directory':prefix.rstrip('/'),'feature_file':prefix+'data/source_results/model_metrics/used_model_features.csv',
            'features':bundle['features'],'models':{target:prefix+path for target,path in bundle['models'].items()},
            'dataset_sha256':bundle['dataset_sha256'],'metrics':bundle['metrics'],
            'recommendations':bundle['recommendation_summary'],'numeric_validation':'passed','visual_validation':'passed',
            'thesis_pdf_results_updated':False,'path_base':'directory containing this JSON file'}
(THESIS/'trained_ml_dataset_20261006.json').write_text(json.dumps(descriptor,indent=2),encoding='utf-8')
readme=ROOT/'README.md'
text=readme.read_text(encoding='utf-8')
start=text.index('Status:');end=text.index('\n\n',start)
text=text[:start]+'''Status: **Training und Neuauswertung vollständig abgeschlossen und geprüft.**
Am 06.10.2026 wurden beide Modelle, die nested OOF-Auswertung, Lernkurven,
Pruning und SHAP mit dem korrigierten Datensatz neu berechnet. Alle 37
Grafik-PDFs wurden gerendert und visuell kontrolliert. `RESULTS.md`,
`validation.json` und `model_bundle.json` dokumentieren die Ergebnisse.
Der historische Thesis-Stand wurde nicht ersetzt.'''+text[end:]
text=text.replace('Seine Vorhersagewirkung\nund Interpretation als Hinweis auf Verschachtelung sind noch nicht getestet.',
                  'Seine deskriptive Bedeutung ist in den neuen Gain-, Permutations- und\nSHAP-Auswertungen erfasst. Eine eindeutige Interpretation als Verschachtelung\nfolgt daraus nicht.')
text+='''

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
'''
readme.write_text(text,encoding='utf-8')
report=THESIS/'PRUEFBERICHT_20261006.md'
text=report.read_text(encoding='utf-8')
text=text.replace('Neue Daten korrigiert; Neuauswertung offen','Neue Daten und Auswertung fertig; Thesis-Übertragung offen')
text=text.replace('Die Auswertung des korrigierten Datensatzes und des neuen Merkmals steht aus.',
                  'Die Neuauswertung mit Training, Lernkurven, Pruning und SHAP ist abgeschlossen und geprüft; die Übertragung dieser Ergebnisse in den Thesis-Text steht noch aus.')
text+='''

## Vollständige Neuauswertung nach der Datenkorrektur

Auf ausdrücklichen Nutzerwunsch wurden Training und Auswertung mit dem neuen
Datenstand ausgeführt. Beide finalen Modelle und 1.222 Trials in 22 Studien
sind vollständig. Die 4.500 nested OOF-Vorhersagen, Empfehlungskennzahlen,
Lernkurven, Pruning und SHAP sind numerisch geprüft. Alle 37 Grafik-PDFs
wurden gerendert und visuell kontrolliert; zwei SHAP-Header und eine Legende
wurden anschließend aus den unveränderten gespeicherten Werten neu gesetzt.

OOF-R²: 0,464901 für Minimum Quality und 0,780176 für Average Quality.
Exact Top-1: 29,0 %. Es wurden keine zusätzlichen Variantenexperimente
oder historischen Ergebnisdifferenzen in den Ergebnisbericht aufgenommen.

Belege: `scale_invariance_corrected_20261006/validation.json`,
`model_bundle.json`, `training_protocol.json` und `packaged_pdf_validation.json`
unter `LightGBM&XGBoost Pipeline/outputs`.
Die neuen Grafikdateien und die 26-seitige Auswertung liegen in
`Neue_Grafiken_Korrigierte_Daten_20261006` in der Projektwurzel.
Ein neuer Modell-Deskriptor liegt unter `trained_ml_dataset_20261006.json`.

`main.tex`, `main.pdf`, der historische aktive Datensatz-Deskriptor und alle
historischen Daten und Modelle sind unverändert. Die Thesis-PDF enthält
weiterhin die historischen Kennzahlen und Grafiken. Die bekannte Grenze
der Dateinamen-Gruppierung besteht auch im neuen Lauf fort.
'''
report.write_text(text,encoding='utf-8')
handoff=WORKSPACE/'UEBERGABE_NEUER_PC.md'
text=handoff.read_text(encoding='utf-8')
text=text.replace('`scale_invariance_corrected_20261006` umgesetzt; ein neues Training steht aus.',
                  '`scale_invariance_corrected_20261006` umgesetzt. Auch Training, Lernkurven, Pruning und SHAP sind inzwischen vollständig neu berechnet und geprüft; die Thesis-PDF ist noch auf dem historischen Ergebnisstand.')
text=text.replace('Es wurde kein vollständiges Training, kein Optuna-Lauf, kein neuer Meshing-Sweep\nund keine Anwendung der vorgeschlagenen Datenkorrekturen gestartet.',
                  'Beim ursprünglichen PC-Umzug wurde kein vollständiges Training, kein Optuna-Lauf, kein neuer Meshing-Sweep\nund keine Anwendung der vorgeschlagenen Datenkorrekturen gestartet. Die später ausdrücklich beauftragte Datenkorrektur und Neuauswertung sind in den folgenden Ergänzungen dokumentiert.')
text+='''

## Nachtrag: neues Training und Auswertung vollständig abgeschlossen

Nach dem separaten Datenaufbereitungsschritt hat der Nutzer Training,
Auswertung, Lernkurven, Pruning und SHAP ausdrücklich beauftragt.
Der neue Run `scale_invariance_corrected_20261006` ist vollständig:
zwei finale Modelle, 22 Studien mit 1.222 Trials, 4.500 OOF-Vorhersagen,
elf Lernkurven-Plots und insgesamt 37 kontrollierte Grafik-PDFs.

OOF-R²: Minimum Quality 0,464901, Average Quality 0,780176.
Exact Top-1 29,0 %. Die Folds sind weiterhin nach STEP-Dateinamen getrennt.
Auch nach der Korrektur teilen sich 16 Dateien Deskriptorvektoren in sieben
Gruppen; sechs Gruppen liegen über mehreren äußeren Folds.

Die prüfbaren Artefakte und der Modellvertrag stehen im neuen Run unter
`RESULTS.md`, `validation.json`, `model_bundle.json` und
`training_protocol.json`. Die zusammengefasste Auswertungs-PDF und einzelne
PDF/PNG/SVG-Grafiken liegen unter
`Neue_Grafiken_Korrigierte_Daten_20261006` in der Projektwurzel.
`Thesis_LaTeX_Offline/trained_ml_dataset_20261006.json` verweist auf die
neuen Modelle und die zugehörigen Eingaben.

Die historischen Daten, Modelle, der aktive Thesis-Deskriptor und die
79-seitige Thesis-PDF wurden nicht überschrieben. Die Übertragung der neuen
Ergebnisse und Abbildungen in die Thesis ist noch offen. Es wurden keine
STEP-Dateien neu eingelesen und keine Qualitätslabels neu erzeugt.
'''
handoff.write_text(text,encoding='utf-8')
print('Run, model descriptor, audit report and handoff updated. Historical thesis results unchanged.')
