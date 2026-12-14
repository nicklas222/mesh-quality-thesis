from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
p=Path('../LightGBM&XGBoost Pipeline/outputs/scale_invariance_corrected_20261006/analysis/derived/optuna_fair_recommendation_differences.csv')
d=pd.read_csv(p)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'pdf.fonttype':42,'ps.fonttype':42})
fig=plt.figure(figsize=(10.6,6.35),facecolor='white'); gs=GridSpec(3,2,figure=fig,width_ratios=[4.25,2.2],hspace=.85,wspace=.07,left=.21,right=.96,top=.85,bottom=.13)
fig.text(.055,.965,'Recommendation performance: paired differences',fontsize=17,weight='bold',color='#183348',va='top')
fig.text(.055,.91,'Optuna minus comparator  |  points: estimates  ·  bars: 95% paired intervals',fontsize=10.5,color='#4f6270',va='top')
metrics=[('min_quality_regret','Mean regret','Lower is better',1,(-.002,.005),5),('top_1_hit','Exact Top-1','Higher is better',100,(-6.2,4.2),1),('near_optimal_top_1_hit','Near-optimal Top-1','Higher is better',100,(-6.2,4.2),1)]
for i,(metric,title,units,mul,xlim,digits) in enumerate(metrics):
 ax=fig.add_subplot(gs[i,0]); axtext=fig.add_subplot(gs[i,1]);axtext.axis('off');axtext.set_ylim(-.6,1.6);axtext.set_xlim(0,1)
 ax.set_title(title+'   |   '+units,loc='left',fontweight='bold',fontsize=10.5,pad=7,color='#183348')
 ax.axvline(0,color='#7f8e97',lw=1,ls='--',zorder=0)
 for y,comp,col in [(1,'optuna_minus_fixed_cv_rounds','#1f7480'),(0,'optuna_minus_fixed','#a65f35')]:
  row=d[(d.metric==metric)&(d.comparison==comp)].iloc[0];v,lo,hi=[float(row[x])*mul for x in ['point_difference','ci_low','ci_high']]
  ax.plot([lo,hi],[y,y],color=col,lw=2.1,solid_capstyle='round');ax.plot([lo,lo],[y-.08,y+.08],color=col,lw=1.1);ax.plot([hi,hi],[y-.08,y+.08],color=col,lw=1.1);ax.scatter([v],[y],s=40,c=col,edgecolors='white',linewidth=.6,zorder=4)
  text=f'{v:+.{digits}f}  [{lo:+.{digits}f}, {hi:+.{digits}f}]';axtext.text(.01,y,text,color=col,va='center',fontsize=9.3,family='DejaVu Sans Mono')
 ax.set_yticks([1,0],['vs Fixed + CV rounds','vs Fixed 600']);ax.set_xlim(*xlim);ax.set_ylim(-.6,1.6);ax.tick_params(axis='y',length=0,pad=9,labelsize=9);ax.tick_params(axis='x',labelsize=8);ax.grid(axis='x',alpha=.12);ax.set_axisbelow(True)
 if metric != 'min_quality_regret':
  ax.set_xlabel('Difference (percentage points)',fontsize=8,labelpad=2)
 if metric=='min_quality_regret':
  ax.set_xlabel('Difference in minimum quality',fontsize=8,labelpad=2)
  from matplotlib.ticker import FormatStrFormatter
  ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
 if i==0:axtext.set_title('Difference [95% interval]',loc='left',fontsize=9.3,color='#4f6270',pad=8)
fig.text(.055,.045,'500 geometries  •  5,000 geometry-level bootstrap resamples  •  near-optimal tolerance: 0.02',fontsize=9,color='#4f6270')
fig.savefig('recommendation_comparison.png',dpi=220,bbox_inches='tight',facecolor='white');fig.savefig('recommendation_comparison.pdf',bbox_inches='tight',facecolor='white');fig.savefig('recommendation_comparison.svg',bbox_inches='tight',facecolor='white')
