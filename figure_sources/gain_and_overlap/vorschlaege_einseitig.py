from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
root=Path(__file__).resolve().parent.parent
out=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('labels',root/'Grafik_Alternativen_Descriptor_Overlap_20261114/generate_overlap_alternatives.py')
labels=importlib.util.module_from_spec(spec); spec.loader.exec_module(labels)
df=pd.read_csv(root/'LightGBM&XGBoost Pipeline/outputs/scale_invariance_corrected_20261006/analysis/derived/removed_descriptor_overlap.csv')
df=df[df.absolute_rho>=.8].sort_values('gain',ascending=False).reset_index(drop=True)
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42})
def label(s): return labels.clean_label(s)
def save(fig,name):
    fig.savefig(out/(name+'.pdf'),facecolor='white'); fig.savefig(out/(name+'.png'),dpi=200,facecolor='white'); plt.close(fig)
def base(title,subtitle):
    fig=plt.figure(figsize=(16.54,11.69),facecolor='white')
    fig.text(.04,.96,title,fontsize=20,fontweight='bold',color='#193f3b',va='top')
    fig.text(.04,.921,subtitle,fontsize=10.5,color='#536b68',va='top')
    fig.text(.04,.025,'Gain: mittlerer normalisierter Gain des Deskriptors außerhalb der Top 24.  |ρ| ≥ 0,80; angegeben ist jeweils der stärkste Top-24-Partner.',fontsize=9,color='#536b68')
    return fig
# 1 two-column compact cards; precise values and mini bars
fig=base('Vorschlag 1: Zwei Spalten mit Gain-Balken','Nach Gain sortiert · Links und rechts jeweils von oben nach unten lesen')
for col,start in enumerate((0,16)):
    ax=fig.add_axes([.04+col*.48,.075,.455,.80]); ax.set_xlim(0,1); ax.set_ylim(16.4,-.75); ax.axis('off')
    ax.text(.01,-.40,'Deskriptor → stärkster Partner',fontsize=10,fontweight='bold',color='#164d48')
    ax.text(.80,-.40,'Gain %',fontsize=10,fontweight='bold',color='#164d48')
    ax.text(.99,-.40,'ρ',ha='right',fontsize=10,fontweight='bold',color='#164d48')
    for i,(_,r) in enumerate(df.iloc[start:start+16].iterrows()):
        if i%2==0: ax.axhspan(i-.42,i+.48,color='#eff6f4')
        ax.text(.01,i-.13,f'{start+i+1:02}  {label(r.removed)}',fontsize=9,va='center',color='#203937')
        ax.text(.055,i+.20,'→  '+label(r.retained_partner),fontsize=8.5,va='center',color='#566b68')
        v=r.gain*100
        ax.barh(i,.08*v/.667,left=.77,height=.17,color='#218a80')
        ax.text(.905,i,f'{v:.3f}'.replace('.',','),ha='right',va='center',fontsize=8.7,color='#164d48')
        ax.text(.99,i,f'{r.rho:.3f}'.replace('.',','),ha='right',va='center',fontsize=8.7)
save(fig,'Vorschlag_1_Zwei_Spalten')
# 2 full-width, compact table, graphical gain and partner
fig=base('Vorschlag 2: Kompakte Übersicht mit Gain-Balken','Alle Paarungen in einer Tabelle · Nach Gain sortiert')
gs=fig.add_gridspec(1,4,left=.04,right=.97,top=.87,bottom=.075,wspace=.025,width_ratios=[3.3,1.5,3.3,.55])
axes=[fig.add_subplot(gs[0,i]) for i in range(4)]
for ax in axes:
    ax.set_ylim(30.5,-.5); ax.set_yticks([])
    for spine in ax.spines.values(): spine.set_visible(False)
    for i in range(31):
        if i%2==0: ax.axhspan(i-.5,i+.5,color='#eff6f4')
for ax in (axes[0],axes[2],axes[3]): ax.set_xlim(0,1); ax.set_xticks([])
for i,r in df.iterrows():
    axes[0].text(.01,i,label(r.removed),va='center',fontsize=8.4)
    axes[2].text(.01,i,label(r.retained_partner),va='center',fontsize=8.4)
    axes[3].text(.5,i,f'{r.rho:.3f}'.replace('.',','),ha='center',va='center',fontsize=8.4)
    v=r.gain*100; axes[1].barh(i,v,height=.57,color='#218a80'); axes[1].text(v+.01,i,f'{v:.3f}'.replace('.',','),va='center',fontsize=8)
axes[1].set_xlim(0,.79); axes[1].set_xticks([0,.2,.4,.6],['0','0,2','0,4','0,6']); axes[1].tick_params(axis='x',labelsize=8,length=0); axes[1].grid(axis='x',color='#dbe6e3'); axes[1].set_axisbelow(True)
for ax,t in zip(axes,['Deskriptor außerhalb der Top 24','Gain (%)','Stärkster Top-24-Partner','ρ']): ax.set_title(t,loc='left',fontsize=10,fontweight='bold',color='#164d48',pad=9)
save(fig,'Vorschlag_2_Tabelle')
# 3 grouped by partner, two columns with partner heading repeated where needed
fig=base('Vorschlag 3: Nach gemeinsamem Partner gruppiert','Gleiche Top-24-Partner stehen zusammen · Gain und Korrelation stehen direkt neben jedem Deskriptor')
groups=[(p,g.sort_values('gain',ascending=False)) for p,g in df.groupby('retained_partner')]
groups.sort(key=lambda x:len(x[1]),reverse=True)
# greedy distribute; group header + rows measured in units
cols=[[],[]]; loads=[0,0]
for p,g in groups:
    idx=0 if loads[0]<=loads[1] else 1; cols[idx].append((p,g)); loads[idx]+=len(g)+1.15
for c in range(2):
    ax=fig.add_axes([.04+c*.48,.075,.455,.80]); ax.set_xlim(0,1); ax.set_ylim(max(loads)+.3,-.8); ax.axis('off')
    ax.text(.01,-.45,'Top-24-Partner / zugehörige Deskriptoren',fontsize=10,fontweight='bold',color='#164d48')
    ax.text(.79,-.45,'Gain %',fontsize=10,fontweight='bold',color='#164d48')
    ax.text(.99,-.45,'ρ',ha='right',fontsize=10,fontweight='bold',color='#164d48')
    y=0
    for p,g in cols[c]:
        ax.axhspan(y-.38,y+.42,color='#dceeea'); ax.text(.01,y,label(p),fontsize=9.5,fontweight='bold',va='center',color='#164d48'); y+=.9
        for _,r in g.iterrows():
            ax.text(.035,y,label(r.removed),fontsize=8.7,va='center',color='#203937')
            ax.text(.87,y,f'{r.gain*100:.3f}'.replace('.',','),ha='right',va='center',fontsize=8.7)
            ax.text(.99,y,f'{r.rho:.3f}'.replace('.',','),ha='right',va='center',fontsize=8.7)
            y+=.82
        y+=.30
save(fig,'Vorschlag_3_Gruppiert')

