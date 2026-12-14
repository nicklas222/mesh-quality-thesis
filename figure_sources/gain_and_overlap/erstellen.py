from pathlib import Path
import importlib.util
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

root = Path(__file__).resolve().parent.parent
out = Path(__file__).resolve().parent
source = root / 'LightGBM&XGBoost Pipeline/outputs/scale_invariance_corrected_20261006/analysis/derived/removed_descriptor_overlap.csv'
spec = importlib.util.spec_from_file_location('labels', root / 'Grafik_Alternativen_Descriptor_Overlap_20261114/generate_overlap_alternatives.py')
labels = importlib.util.module_from_spec(spec)
spec.loader.exec_module(labels)
data = pd.read_csv(source)
data = data[data.absolute_rho >= .8].sort_values('gain', ascending=False).reset_index(drop=True)
assert len(data) == 31
export = data.copy()
export.insert(0, 'rang_gain', np.arange(1, len(export)+1))
export['gain_prozent'] = export['gain'] * 100
export.to_csv(out / 'daten_31_deskriptoren.csv', index=False, encoding='utf-8-sig', sep=';')
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':10})
with PdfPages(out / 'Gain_und_Ueberschneidung_gesamt.pdf') as pdf:
    for page, start in enumerate((0, 16), 1):
        part = data.iloc[start:start+16].reset_index(drop=True)
        n = len(part)
        fig = plt.figure(figsize=(16, 8.6), facecolor='white')
        grid = fig.add_gridspec(1, 4, width_ratios=[3.7, 2.1, 3.7, .65], wspace=.04, left=.035, right=.98, top=.81, bottom=.11)
        axes = [fig.add_subplot(grid[0,i]) for i in range(4)]
        left, bar, partner, rho = axes
        for ax in axes:
            ax.set_ylim(n-.5,-.5)
            ax.set_yticks([])
            for spine in ax.spines.values(): spine.set_visible(False)
            for i in range(n):
                if i % 2 == 0: ax.axhspan(i-.5,i+.5,color='#f2f7f6',zorder=0)
        for ax in (left, partner, rho):
            ax.set_xlim(0,1); ax.set_xticks([]); ax.tick_params(length=0)
        for i, row in part.iterrows():
            left.text(.02,i,f'{start+i+1:02d}  {labels.clean_label(row.removed)}',va='center',fontsize=9.5,color='#1c3032')
            partner.text(.025,i,labels.clean_label(row.retained_partner),va='center',fontsize=9.5,color='#1c3032')
            rho.text(.5,i,f'{row.rho:+.3f}',ha='center',va='center',fontsize=9.5,color='#1c3032')
        values = part.gain.to_numpy()*100
        bar.barh(np.arange(n),values,height=.57,color='#218a80',zorder=2)
        bar.set_xlim(0, .77)
        bar.set_xticks([0,.2,.4,.6], ['0','0,2','0,4','0,6'])
        bar.tick_params(axis='x',labelsize=9,length=0,pad=5)
        bar.grid(axis='x', color='#d7e2e0',lw=.7,zorder=1)
        for i,v in enumerate(values): bar.text(v+.012,i,f'{v:.3f}'.replace('.',','),va='center',fontsize=9,color='#23514b')
        for ax,title in zip(axes,['Deskriptor außerhalb der Top 24','Mittlerer Gain (%)','Stärkster Partner aus den Top 24','Spearman ρ']):
            ax.set_title(title,loc='left' if ax is not rho else 'center',fontsize=10.5,fontweight='bold',color='#164d48',pad=12)
        fig.text(.035,.95,'Gain und starke Korrelationen der Deskriptoren',fontsize=19,fontweight='bold',color='#173c39')
        fig.text(.035,.902,f'Seite {page} von 2  ·  Sortiert nach Gain  ·  {start+1}–{start+n} von 31 Deskriptoren',fontsize=11,color='#536a68')
        fig.text(.035,.045,'Gain: mittlerer normalisierter Modell-Gain des linken Deskriptors. Partner: höchste absolute Spearman-Korrelation innerhalb der Top 24.',fontsize=9.2,color='#536a68')
        fig.text(.035,.022,'Aufgeführt sind Paarungen mit |ρ| ≥ 0,80; das Vorzeichen von ρ zeigt die Richtung des Zusammenhangs.',fontsize=9.2,color='#536a68')
        fig.savefig(out / f'Gain_und_Ueberschneidung_Seite_{page}.png',dpi=220,facecolor='white')
        fig.savefig(out / f'Gain_und_Ueberschneidung_Seite_{page}.pdf',facecolor='white')
        pdf.savefig(fig,facecolor='white')
        plt.close(fig)
