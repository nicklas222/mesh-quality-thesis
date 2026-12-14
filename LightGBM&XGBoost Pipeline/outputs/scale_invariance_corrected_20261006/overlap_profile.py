"""Ranked overlap profile matching the thesis figure's presentation."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def plot_profile(overlap, output):
    values=overlap.absolute_rho.dropna().sort_values(ascending=False).to_numpy()
    ranks=np.arange(1,len(values)+1)
    counts=[int((values>=.8).sum()),int(((values>=.5)&(values<.8)).sum()),int((values<.5).sum())]
    fig,ax=plt.subplots(figsize=(10.4,5.6))
    for lo,hi,color in [(0,.5,'#F4E8DE'),(.5,.8,'#E9EDF0'),(.8,1.02,'#DCE8E4')]:
        ax.axhspan(lo,hi,color=color,alpha=.8)
    ax.plot(ranks,values,color='#263746',lw=1.4)
    colors=np.where(values>=.8,'#1B8A7A',np.where(values>=.5,'#63717D','#B06F42'))
    ax.scatter(ranks,values,c=colors,s=22,zorder=3,edgecolors='white',linewidths=.35)
    for threshold,color in [(.8,'#1B8A7A'),(.5,'#B06F42')]:ax.axhline(threshold,color=color,lw=1,ls='--')
    ax.set(xlim=(0,len(values)+1),ylim=(0,1.02),xlabel='Descriptors outside the top 24, ranked from highest to lowest overlap',ylabel=r'Maximum $|\rho|$ with any top-24 descriptor')
    fig.suptitle('Overlap profile of raw dimensionless geometric descriptors',x=.1,y=.965,ha='left',fontsize=13,fontweight='bold')
    fig.text(.1,.905,f'{len(overlap)} descriptors outside the descriptive top 24; {len(values)} estimable, {len(overlap)-len(values)} undefined (full-data gain ranking)',fontsize=9.5,color='#596673')
    for y,label,count,color in zip([.91,.65,.24],['Strong overlap (≥0.80)','Moderate overlap (0.50–<0.80)','Limited overlap (<0.50)'],counts,['#245E54','#4D5964','#8A5435']):
        ax.text(len(values)*.985 if y>.8 else 2,y,f'{label}: {count}',ha='right' if y>.8 else 'left',va='center',fontsize=9,color=color)
    ax.grid(axis='x',color='#D9DEE3',lw=.55);ax.set_axisbelow(True)
    for spine in ['top','right']:ax.spines[spine].set_visible(False)
    for spine in ['left','bottom']:ax.spines[spine].set_color('#75818C')
    fig.subplots_adjust(left=.1,right=.98,bottom=.16,top=.83)
    for suffix in ['png','pdf','svg']:fig.savefig(Path(output)/f'removed_descriptor_overlap_profile.{suffix}',dpi=360,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    return counts
