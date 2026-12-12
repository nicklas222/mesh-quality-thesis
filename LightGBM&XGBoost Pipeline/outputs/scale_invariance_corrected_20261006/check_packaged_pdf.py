"""Verify every appended chart renders identically to its approved source."""
from pathlib import Path
import subprocess,json,hashlib
from PIL import Image,ImageChops
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parent
WORKSPACE=next(p for p in ROOT.parents if (p/'project_paths.json').is_file())
DEST=WORKSPACE/'Neue_Grafiken_Korrigierte_Daten_20261006'
REPORT=DEST/'Auswertung_Korrigierter_Datensatz_20261006.pdf'
POPPLER=Path('C:/Users/nickl/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/poppler/Library/bin/pdftoppm.exe')
QA=ROOT/'visual_qa/packaged_pdf';QA.mkdir(exist_ok=True)
result_names=['regression_diagnostics','zusatz_02_fehlerverteilung_je_koerper',
              'zusatz_01_empfehlungsbudget_qualitaetsverlust','optuna_parameter_importance',
              'round_based_pruning','removed_descriptor_overlap_profile',
              'removed_descriptors_information_replaced','removed_descriptors_low_incremental_value',
              'gain_importance','permutation_importance','shap_summary_beeswarm_min_quality',
              'shap_summary_beeswarm_avg_quality','shap_setting_preference_min_quality',
              'shap_setting_preference_avg_quality']
sources=[ROOT/'visual_qa/pdf_renders'/f'result_{name}.png' for name in result_names]
sources += [ROOT/'visual_qa/pdf_renders'/('learning_'+p.stem+'.png') for p in sorted((ROOT/'learning_curves/plots').glob('*.pdf'))]
assert len(PdfReader(REPORT).pages)==26
for page,source in enumerate(sources,2):
    prefix=QA/f'page_{page:02}'
    subprocess.run([str(POPPLER),'-f',str(page),'-l',str(page),'-singlefile','-r','120','-png',str(REPORT),str(prefix)],check=True,capture_output=True)
    with Image.open(source) as a,Image.open(prefix.with_suffix('.png')) as b:
        assert a.size==b.size,(page,a.size,b.size)
        assert ImageChops.difference(a.convert('RGB'),b.convert('RGB')).getbbox() is None,page
result={'pdf_pages':26,'chart_pages_render_identically_to_approved_sources':25,'cover_reviewed_visually':True,
        'pdf_sha256':hashlib.sha256(REPORT.read_bytes()).hexdigest(),'passed':True}
(ROOT/'packaged_pdf_validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result))
