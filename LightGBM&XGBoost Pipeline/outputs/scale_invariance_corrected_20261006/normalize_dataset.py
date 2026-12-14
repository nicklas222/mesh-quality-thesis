"""Read-only run context. Corrected data were prepared separately; no CAD import."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent
WORKSPACE=next(p for p in ROOT.parents if (p/'project_paths.json').is_file())
THESIS=WORKSPACE/'Thesis_LaTeX_Offline'
DATA=ROOT/'data/source_results/model_metrics'
PARAMETERS=['size_factor','maximum_refinement']
TARGETS=['min_quality','avg_quality']
