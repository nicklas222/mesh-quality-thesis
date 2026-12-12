"""Export reviewed figure assets and a single readable results PDF."""
from pathlib import Path
import json,hashlib,shutil,csv
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from pypdf import PdfReader,PdfWriter

ROOT=Path(__file__).resolve().parent
WORKSPACE=next(p for p in ROOT.parents if (p/'project_paths.json').is_file())
DEST=WORKSPACE/'Neue_Grafiken_Korrigierte_Daten_20261006'
validation=json.loads((ROOT/'validation.json').read_text())
assert validation['numeric_validation']=='passed' and validation['visual_validation']=='passed'
bundle=json.loads((ROOT/'model_bundle.json').read_text())
DEST.mkdir(exist_ok=True)
figures=json.loads((ROOT/'figure_manifest.json').read_text())
for item in figures:
    source=ROOT/item['path']
    assert hashlib.sha256(source.read_bytes()).hexdigest()==item['sha256']
    for suffix in ['.pdf','.png','.svg']:
        asset=source.with_suffix(suffix)
        if asset.is_file():shutil.copy2(asset,DEST/asset.name)
cover=ROOT/'visual_qa/results_cover.pdf'
page=canvas.Canvas(str(cover),pagesize=A4)
width,height=A4
page.setTitle('Training und Auswertung des korrigierten Datensatzes')
page.setFont('Helvetica-Bold',17)
page.drawString(48,height-58,'Training und Auswertung')
page.setFont('Helvetica',12)
page.drawString(48,height-80,'Korrigierter Datensatz vom 06.10.2026')
y=height-125
lines=[
    '500 STEP-Dateinamen, 4.500 Settings, 78 Geometriemerkmale und 2 Mesher-Parameter.',
    'Volumen und Entity Counts sind korrigiert. Das neue Merkmal lautet:',
    'Körperoberfläche / [2(ab + ac + bc)], mit den drei BBox-Kanten a, b und c.',
    'Die vorhandenen Qualitätswerte wurden unverändert verwendet.',
    'Es erfolgte kein neuer STEP-Import und kein neues Meshing.',
]
page.setFont('Helvetica',10.5)
for line in lines:page.drawString(48,y,line);y-=18
y-=25;page.setFont('Helvetica-Bold',12);page.drawString(48,y,'Nested Out-of-Fold-Ergebnisse der Optuna-Modelle');y-=29
page.setFont('Helvetica-Bold',10)
for x,text in zip([48,267,356,441],['Qualitaetsziel','R2','RMSE','MAE']):page.drawString(x,y,text)
page.setFont('Helvetica',11)
for row in bundle['metrics']:
    y-=23
    title='Minimum quality' if row['target']=='min_quality' else 'Average quality'
    for x,text in zip([48,267,356,441],[title,f"{row['r2']:.4f}",f"{row['rmse']:.4f}",f"{row['mae']:.4f}"]):page.drawString(x,y,text)
y-=28
page.setFont('Helvetica',10.5)
recommendation=bundle['recommendation_summary']
page.drawString(48,y,f"Empfehlung: Exact Top-1 {100*recommendation['top_1_hit_rate']:.1f} %, mittlerer Qualitätsverlust {recommendation['mean_min_quality_regret']:.4f}.")
y-=42;page.setFont('Helvetica-Bold',12);page.drawString(48,y,'Protokoll und Einordnung');y-=24
page.setFont('Helvetica',10.5)
for line in [
    '10 äußere Folds; 3 innere Folds für die Auswahl der Hyperparameter.',
    '50 Such-Trials je äußerem Fold und Ziel; 100 für jedes finale Modell.',
    'Lernkurven: 8 Stichprobengrößen, 10 Folds, 3 Sampling-Seeds, 600 Bäume.',
    'Pruning: 5 Folds, 7 Stufen und Rangfolgen ausschließlich aus Trainingsdaten.',
    'SHAP erklärt die finalen Modelle deskriptiv; es beweist keine Kausalität.',
    'Die Folds trennen Dateinamen. Neue Formen sind nicht unabhängig bestätigt.',
    '16 Dateien teilen sich Deskriptorvektoren; 6 von 7 Gruppen kreuzen die Folds.',
    'Extrapolierte Lernkurven sind bedingte Projektionen, keine neuen Messungen.',
]:page.drawString(48,y,line);y-=19
y-=28;page.setFont('Helvetica-Bold',12);page.drawString(48,y,'Erstellte Artefakte');y-=24
page.setFont('Helvetica',10.5)
for line in [
    'Zwei finale Modelle, OOF-Vorhersagen, Kennzahlen und Empfehlungsergebnisse.',
    'Lernkurven, Pruning, Überlappung, SHAP und Diagnostik als separate PDFs.',
    'Die folgenden Seiten enthalten die angeforderten Auswertungsplots.',
    'Historische Artefakte und die Thesis-PDF sind unverändert.',
]:page.drawString(48,y,line);y-=19
page.showPage();page.save()
writer=PdfWriter()
writer.append(str(cover),outline_item='Ergebnisse und Protokoll')
# These are the requested analyses. Historical-delta and feature-ablation plots
# are not produced. Comparator-consistent reference plots remain source assets.
result_names=[
    'regression_diagnostics','zusatz_02_fehlerverteilung_je_koerper',
    'zusatz_01_empfehlungsbudget_qualitaetsverlust','optuna_parameter_importance',
    'round_based_pruning','removed_descriptor_overlap_profile',
    'removed_descriptors_information_replaced','removed_descriptors_low_incremental_value',
    'gain_importance','permutation_importance','shap_summary_beeswarm_min_quality',
    'shap_summary_beeswarm_avg_quality','shap_setting_preference_min_quality',
    'shap_setting_preference_avg_quality',
]
for name in result_names:writer.append(str(ROOT/'figures/results'/f'{name}.pdf'),outline_item=name)
for source in sorted((ROOT/'learning_curves/plots').glob('*.pdf')):writer.append(str(source),outline_item=source.stem)
output=DEST/'Auswertung_Korrigierter_Datensatz_20261006.pdf'
writer.add_metadata({'/Title':'Training und Auswertung des korrigierten Datensatzes','/Author':'Thesis project','/Subject':'Nested OOF, learning curves, pruning and descriptive SHAP'})
with output.open('wb') as handle:writer.write(handle)
assert len(PdfReader(output).pages)==26
shutil.copy2(ROOT/'RESULTS.md',DEST/'RESULTS.md')
(DEST/'README.md').write_text('''# Neue Ergebnisse vom 06.10.2026

Diese Grafiken wurden aus dem korrigierten Datensatz neu berechnet. Die
Qualitaetslabels und Settings sind unveraendert; es wurden keine STEP-Dateien
neu importiert. Alle Plots wurden als PDF gerendert und visuell kontrolliert.

`Auswertung_Korrigierter_Datensatz_20261006.pdf` fasst die Ergebnisse und
angeforderten Analysen in einem Dokument zusammen. Die einzelnen PDF-, PNG-
und SVG-Dateien sind fuer die weitere Verwendung in der Thesis verfuegbar.
`RESULTS.md` enthaelt die Kennzahlen des aktuellen Laufs.

Modelle, Vorhersagen, Datenprotokoll und Pruefung liegen unter
`LightGBM&XGBoost Pipeline/outputs/scale_invariance_corrected_20261006`.
Die bisherige Thesis verwendet weiterhin die bisherigen Ergebnisse.
''',encoding='utf-8')
(DEST/'export_manifest.json').write_text(json.dumps({'source_run':str(ROOT.relative_to(WORKSPACE)),
    'pdf_pages':26,'files':[{'name':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(DEST.iterdir()) if p.is_file() and p.name!='export_manifest.json']},indent=2),encoding='utf-8')
print(json.dumps({'published':str(DEST),'overview_pdf':str(output),'pages':26,'separate_figure_pdfs':len(figures)}))
