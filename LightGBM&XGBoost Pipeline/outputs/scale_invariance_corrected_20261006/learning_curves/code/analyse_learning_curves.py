"""Compute single-protocol learning curves, fitted functions, and publication plots."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from curve_models import N,KINDS,loss,fit,first_root,close_from,shared,fit_shared,boundary

ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'results'; MODELS=ROOT/'models'
TARGETS=['min_quality','avg_quality']; TITLES=['Minimum quality','Average quality']
COL=['#176b98','#d17c28','#248878','#9462a0','#78828b']; MAN=[]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,
 'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.17,
 'axes.axisbelow':True,'legend.fontsize':9,'pdf.fonttype':42,'svg.fonttype':'none','savefig.dpi':260})

def figure():
    fig,axes=plt.subplots(1,2,figsize=(10,4.15),layout='constrained')
    for ax,title in zip(axes,TITLES): ax.set_title(title)
    return fig,axes
def save(fig,name,caption):
    for ext in ['png','svg','pdf']:fig.savefig(ROOT/'plots'/f'{name}.{ext}',bbox_inches='tight',facecolor='white')
    plt.close(fig); MAN.append({'stem':name,'caption':caption})
def legend(fig,axes,ncol=3):fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=ncol)

def main():
    data=pd.read_csv(ROOT/'data/cohort_500.csv',low_memory=False).sort_values(['geometry_key','size_factor','maximum_refinement'])
    Y=data[TARGETS].to_numpy().reshape(500,9,2); ids=data.geometry_key.drop_duplicates().to_numpy()
    assert len(data)==4500 and len(ids)==500
    pred=np.empty((3,8,2,500,9)); tm=[]; foldid=np.empty(500,int)
    for fold in range(1,11):
        a=np.load(ROOT/'data'/f'fold_{fold:02}.npz'); test=a['test_ids']; pred[:,:,:,test,:]=a['predictions']; tm.append(a['train_metrics']); foldid[test]=fold-1
    tm=np.array(tm); err=((pred-Y.transpose(2,0,1)[None,None])**2).mean(axis=-1)
    gm=err.mean(axis=0); fm=np.array([err[:,:,:,foldid==fold].mean(axis=(0,3)) for fold in range(10)])
    tr=tm.mean(axis=(0,1)); variance=Y.var(axis=(0,1)); y=gm.mean(axis=-1)/variance[:,None].T
    ytrain=1-tr[:,:,2]; yref=tr[:,:,0]/variance
    rng=np.random.default_rng(7319); resample=rng.integers(0,500,(2000,500)); bootvar=Y[resample].var(axis=(1,2))
    observed=[]
    for t,target in enumerate(TARGETS):
        for j,n in enumerate(N):
            losses=gm[j,t][resample].mean(axis=1); br=1-losses/bootvar[:,t]; rmse=np.sqrt(losses)
            observed.append(dict(target=target,training_geometries=int(n),oof_r2=1-y[j,t],
               r2_low=np.quantile(br,.025),r2_high=np.quantile(br,.975),train_r2=1-ytrain[j,t],
               train_reference_score=1-yref[j,t],oof_rmse=np.sqrt(gm[j,t].mean()),train_rmse=np.sqrt(tr[j,t,0]),
               reference_variance=variance[t]))
    obs=pd.DataFrame(observed); obs.to_csv(OUT/'learning_anchors.csv',index=False)
    fitted={}; fits=[]; fw=[]; forecasts=[]; budgets=[]; convergence=[]; shared_rows=[]; thresholds=[]
    for t,target in enumerate(TARGETS):
        for kind in KINDS:
            p=fit(kind,N,y[:,t]); fitted[t,kind]=p; rawerrors=[]; gainerrors=[]
            for j in [4,5,6]:
                pp=fit(kind,N[:j+1],y[:j+1,t]); raw=1-loss(kind,N[j+1],pp)
                anchor=1-y[j,t]+loss(kind,N[j],pp)-loss(kind,N[j+1],pp); observed=1-y[j+1,t]
                rawerrors.append(raw-observed); gainerrors.append(anchor-observed)
                fw.append(dict(target=target,model=kind,fit_max=int(N[j]),predicted_size=int(N[j+1]),
                    observed_r2=observed,raw_prediction=raw,anchored_prediction=anchor))
            fits.append(dict(target=target,model=kind,parameters=json.dumps(p.tolist()),
               anchor_r2_rmse=np.sqrt(np.mean((loss(kind,N,p)-y[:,t])**2)),
               forward_r2_rmse=np.sqrt(np.mean(np.array(rawerrors)**2)),forward_gain_rmse=np.sqrt(np.mean(np.array(gainerrors)**2)),
               boundary=boundary(kind,p)))
            for total in [500,600,750,1000,1500,2000]:
                n=.9*total; delta=float(loss(kind,450,p)-loss(kind,n,p))
                budgets.append(dict(target=target,model=kind,total_geometries=total,additional_geometries=total-500,
                  training_geometries=int(n),delta_r2=delta,anchored_r2=1-y[-1,t]+delta,raw_r2=float(1-loss(kind,n,p))))
            for n in [450,500,600,675,750,900,1000,1350,1500,1800,2000,5000,10000]:
                delta=float(loss(kind,450,p)-loss(kind,n,p))
                forecasts.append(dict(target=target,model=kind,training_geometries=n,raw_r2=float(1-loss(kind,n,p)),
                  delta_r2=delta,anchored_r2=1-y[-1,t]+delta,physical=bool(loss(kind,n,p)>=0 and 1-y[-1,t]+delta<=1)))
            for delta in [.01,.025,.05,.1]:
                n=first_root(lambda n:loss(kind,450,p)-loss(kind,n,p)-delta)
                thresholds.append(dict(target=target,model=kind,target_gain=delta,training_geometries=n,
                  additional_geometries=np.ceil(n/.9)-500 if np.isfinite(n) else np.nan))
            for norm,tt in [('Standard R2',ytrain[:,t]),('Common reference variance',yref[:,t])]:
                pt=fit(kind,N,tt,training=True); gap=lambda n:loss(kind,n,p)-loss(kind,n,pt)
                root=first_root(gap)
                if np.isfinite(root) and (loss(kind,root,p)<0 or loss(kind,root,pt)<0):root=np.nan
                convergence.append(dict(target=target,model=kind,normalization=norm,
                   validation_parameters=json.dumps(p.tolist()),training_parameters=json.dumps(pt.tolist()),
                   intersection_n=root,r2_at_intersection=1-loss(kind,root,p) if np.isfinite(root) else np.nan,
                   gap_450=float(gap(450)),gap_2000=float(gap(2000)),within_002=close_from(gap,.02),
                   within_005=close_from(gap,.05),training_boundary=boundary(kind,pt)))
        p=fit_shared(y[:,t],yref[:,t]); a,b=shared(N,p)
        shared_rows.append(dict(target=target,parameters=json.dumps(p.tolist()),r2_limit=1-p[0],
           anchor_rmse=np.sqrt(np.mean(np.r_[a-y[:,t],b-yref[:,t]]**2)),
           gap_2000=float(shared(2000,p)[0]-shared(2000,p)[1])))
    fs=pd.DataFrame(fits); budgets=pd.DataFrame(budgets); cv=pd.DataFrame(convergence); sh=pd.DataFrame(shared_rows)
    for name,df in [('curve_fits',fs),('forward_checks',pd.DataFrame(fw)),('budget_projections',budgets),
       ('projections',pd.DataFrame(forecasts)),('convergence',cv),('shared_limit',sh),('target_gains',pd.DataFrame(thresholds))]:df.to_csv(OUT/f'{name}.csv',index=False)
    from export_models import export
    export()
    print('Anchors and all curve families fitted.',flush=True)
    # Entire fold trajectories are the resampling units.
    fy=np.array([Y[foldid==f] for f in range(10)]); mu=fy.mean(axis=(1,2)); mu2=(fy**2).mean(axis=(1,2))
    fold_samples=np.random.default_rng(20260911).integers(0,10,(160,10)); rows=[]
    for b,ix in enumerate(fold_samples):
        v=mu2[ix].mean(axis=0)-mu[ix].mean(axis=0)**2; yy=fm[ix].mean(axis=0)/v
        for t,target in enumerate(TARGETS):
            for kind in KINDS[:2]:
                p=fit(kind,N,yy[:,t],start=fitted[t,kind])
                for total in [750,1000,1500,2000]:
                    rows.append(dict(resample=b,target=target,model=kind,total_geometries=total,
                       gain=float(loss(kind,450,p)-loss(kind,.9*total,p))))
        if (b+1)%40==0: print(f'Whole-fold sensitivity: {b+1}/160',flush=True)
    bs=pd.DataFrame(rows); bs.to_csv(OUT/'bootstrap_gains.csv',index=False)
    bs=bs.groupby(['target','model','total_geometries']).gain.agg(median='median',low=lambda a:a.quantile(.025),high=lambda a:a.quantile(.975)).reset_index()
    bs.to_csv(OUT/'gain_sensitivity.csv',index=False)
    rows=[]
    for t,target in enumerate(TARGETS):
        for kind in KINDS[:2]:
            for threshold in [50,75,150]:
                mask=N>=threshold; p=fit(kind,N[mask],y[mask,t]); rows.append(dict(target=target,model=kind,smallest_anchor=threshold,
                 gain_450_900=float(loss(kind,450,p)-loss(kind,900,p))))
    windows=pd.DataFrame(rows);windows.to_csv(OUT/'fit_window_sensitivity.csv',index=False)

    make_plots()

def make_plots():
    """Render from the saved numerical results without repeating model fits."""
    MAN.clear()
    obs=pd.read_csv(OUT/'learning_anchors.csv')
    fs=pd.read_csv(OUT/'curve_fits.csv')
    budgets=pd.read_csv(OUT/'budget_projections.csv')
    cv=pd.read_csv(OUT/'convergence.csv')
    sh=pd.read_csv(OUT/'shared_limit.csv')
    bs=pd.read_csv(OUT/'gain_sensitivity.csv')
    windows=pd.read_csv(OUT/'fit_window_sensitivity.csv')
    fitted={(t,kind):json.loads(fs[(fs.target==target)&(fs.model==kind)].iloc[0].parameters)
            for t,target in enumerate(TARGETS) for kind in KINDS}
    ordered=[obs[obs.target==target].set_index('training_geometries').loc[N] for target in TARGETS]
    y=np.column_stack([1-a.oof_r2 for a in ordered])
    ytrain=np.column_stack([1-a.train_r2 for a in ordered])
    yref=np.column_stack([1-a.train_reference_score for a in ordered])

    for logarithmic in [False,True]:
        fig,axes=figure()
        for t,ax in enumerate(axes):
            a=obs[obs.target==TARGETS[t]];ax.fill_between(N,a.r2_low,a.r2_high,color=COL[0],alpha=.14)
            ax.plot(N,a.oof_r2,'o-',color=COL[0],label='Outer validation R²')
            ax.plot(N,a.train_r2,'s--',color=COL[1],label='Mean training R²')
            ax.set(xlabel='Training geometries per fold',ylabel='R²',ylim=(-.3,1.03))
            if logarithmic:
                ax.set_xscale('log');ax.set_xticks([50,100,200,450],['50','100','200','450'])
                ax.xaxis.set_minor_formatter(NullFormatter())
        legend(fig,axes,2)
        save(fig,'02_observed_log' if logarithmic else '01_observed_learning_curve',
          'Repeated grouped learning curves for the fixed-reference LightGBM regressors. Outer predictions cover all 500 geometries at each anchor. Shading: 95% geometry-bootstrap intervals conditional on the fitted models. Training R² is averaged over folds and repetitions.'+(' The training-size axis is logarithmic.' if logarithmic else ''))
    for logarithmic in [False,True]:
        fig,axes=figure();grid=np.geomspace(50,2000,500) if logarithmic else np.linspace(50,2000,500)
        for t,ax in enumerate(axes):
            ax.axvspan(450,2000,color='#edf0f2');ax.axvline(450,color='gray',lw=.8)
            for k,kind in enumerate(KINDS):ax.plot(grid,1-loss(kind,grid,fitted[t,kind]),color=COL[k],label=kind)
            ax.scatter(N,1-y[:,t],s=20,c='#263846',zorder=5,label='Observed outer R²')
            ax.set(xlabel='Training geometries per fold',ylabel='Outer R²',ylim=(-.05,1.02))
            if logarithmic:
                ax.set_xscale('log');ax.set_xticks([50,100,200,450,900,2000],['50','100','200','450','900','2,000'])
                ax.xaxis.set_minor_formatter(NullFormatter())
        legend(fig,axes,3)
        save(fig,'04_curve_models_log' if logarithmic else '03_curve_models_linear',
           'Direct fits of five curve families to L = 1 - R². Points are measured anchors; grey shading is extrapolation beyond 450 training geometries. '+('The logarithmic x-axis assigns equal distances to equal relative increases in training size.' if logarithmic else 'The x-axis is linear.'))
    fig,axes=figure()
    for t,ax in enumerate(axes):
        a=fs[fs.target==TARGETS[t]].set_index('model').loc[KINDS];x=np.arange(5)
        ax.bar(x-.18,a.forward_r2_rmse,.36,color=COL[0],label='R²-level forecast');ax.bar(x+.18,a.forward_gain_rmse,.36,color=COL[1],label='Increment forecast')
        ax.set_xticks(x,KINDS,rotation=25,ha='right');ax.set_ylabel('Forward RMSE in R² units')
    legend(fig,axes,2);save(fig,'05_forward_checks','Forward checks fit through 200, 300 and 400 geometries and predict the next anchor (300, 400 and 450). Level and last-anchor increment forecasts are evaluated separately; smaller values are better.')
    fig,axes=figure()
    for t,ax in enumerate(axes):
        for k,kind in enumerate(KINDS):
            a=budgets[(budgets.target==TARGETS[t])&(budgets.model==kind)];ax.plot(a.additional_geometries,a.delta_r2,'o-',ms=4,c=COL[k],label=kind)
        ax.axhline(0,color='gray',lw=.8);ax.set(xlabel='Additional geometries beyond the cohort of 500',ylabel='Projected gain in outer R²')
    legend(fig,axes,5);save(fig,'06_additional_geometry_benefit','Modelled R² increments over the observed baseline. With the same ten-fold protocol, total cohort size N implies 0.9 N training geometries per fold. Increments are differences of the fitted function, then anchored at the measured baseline; curves are conditional scenarios, not validated forecasts.')
    fig,axes=figure();fig.set_size_inches(10,2.55)
    for t,ax in enumerate(axes):
        for k,kind in enumerate(KINDS[:2]):
            a=bs[(bs.target==TARGETS[t])&(bs.model==kind)&(bs.total_geometries==1000)].iloc[0]
            central=budgets[(budgets.target==TARGETS[t])&(budgets.model==kind)&(budgets.total_geometries==1000)].iloc[0].delta_r2
            ax.plot([a.low,a.high],[k,k],color=COL[k],lw=2);ax.scatter(a['median'],k,color=COL[k],s=40);ax.scatter(central,k,c='black',marker='x',s=45)
        ax.set_yticks([0,1],KINDS[:2]);ax.set_ylim(1.5,-.5);ax.axvline(0,c='gray',lw=.8);ax.set_xlabel('R² gain: total cohort 500 → 1,000')
    save(fig,'07_projection_sensitivity','Whole-fold trajectory resampling (160 replicates). Bars: 2.5th to 97.5th percentiles; circles: medians; crosses: original fits. These are descriptive sensitivity ranges, not full prediction intervals. Monotonicity constrains both models to nonnegative gains.')
    fig,axes=figure();fig.set_size_inches(10,2.75)
    for t,ax in enumerate(axes):
        for k,kind in enumerate(KINDS[:2]):
            a=windows[(windows.target==TARGETS[t])&(windows.model==kind)]
            for j,threshold in enumerate([50,75,150]):ax.scatter(a[a.smallest_anchor==threshold].gain_450_900,k+(j-1)*.1,color=COL[j],marker=['o','s','^'][j],label=f'Anchors {threshold}-450' if k==0 else None)
        ax.set_yticks([0,1],KINDS[:2]);ax.set_ylim(1.5,-.5);ax.set_xlabel('R² gain: 450 → 900 training geometries')
    legend(fig,axes,3);save(fig,'08_fit_window_sensitivity','Sensitivity to dropping early anchors before fitting. All points estimate the same doubling of training size; their dispersion shows how strongly the apparent data requirement depends on the fitted interval.')
    fig,axes=figure();grid=np.linspace(50,2000,600)
    for t,ax in enumerate(axes):
        ax.axvspan(450,2000,color='#edf0f2')
        for k,kind in enumerate(KINDS[:2]):
            a=cv[(cv.target==TARGETS[t])&(cv.model==kind)&(cv.normalization=='Standard R2')].iloc[0]
            ax.plot(grid,1-loss(kind,grid,json.loads(a.validation_parameters)),c=COL[k],label=kind+': validation')
            ax.plot(grid,1-loss(kind,grid,json.loads(a.training_parameters)),c=COL[k],ls='--',label=kind+': training')
        ax.scatter(N,1-y[:,t],s=17,c='#243643');ax.scatter(N,1-ytrain[:,t],s=17,c='#243643',marker='x')
        ax.set(xlabel='Training geometries per fold',ylabel='R²',ylim=(-.05,1.02))
    legend(fig,axes,2);save(fig,'09_training_validation_convergence','Separate power and exponential fits to the mean training R² and pooled outer R². Grey shading denotes unmeasured sizes. The two standard scores use their own target-variance denominators; a common-variance comparison is included in the numerical analysis.')
    fig,axes=figure();grid=np.geomspace(450,10000,700)
    for t,ax in enumerate(axes):
        for k,kind in enumerate(KINDS):
            a=cv[(cv.target==TARGETS[t])&(cv.model==kind)&(cv.normalization=='Standard R2')].iloc[0]
            pv=json.loads(a.validation_parameters);pt=json.loads(a.training_parameters);valid=(loss(kind,grid,pv)>=0)&(loss(kind,grid,pt)>=0)
            ax.plot(grid,np.where(valid,loss(kind,grid,pv)-loss(kind,grid,pt),np.nan),color=COL[k],label=kind)
            if np.isfinite(a.intersection_n):ax.scatter(a.intersection_n,0,color=COL[k],s=25)
        ax.axhspan(-.02,.02,color='#bde1d3',alpha=.35);ax.axhline(0,color='gray',lw=.8);ax.axvline(2000,color='gray',ls=':',lw=1)
        ax.set_xscale('log');ax.set_xticks([450,900,2000,5000,10000],['450','900','2,000','5,000','10,000']);ax.set(xlabel='Training geometries (log scale)',ylabel='Training R² minus outer R²',ylim=(-.25,.8))
        ax.xaxis.set_minor_formatter(NullFormatter())
    legend(fig,axes,5);save(fig,'10_intersection_diagnostic_log','Entirely extrapolated intersection diagnostic. Markers identify mathematical roots, not measured equality. The green band illustrates a gap of ±0.02 R²; the dotted line marks 2,000 training geometries. Values implying R² above one are omitted.')
    fig,axes=figure();grid=np.linspace(50,2000,600)
    for t,ax in enumerate(axes):
        p=json.loads(sh[sh.target==TARGETS[t]].iloc[0].parameters);a,b=shared(grid,p);ax.axvspan(450,2000,color='#edf0f2')
        ax.plot(grid,1-a,c=COL[0],label='Validation');ax.plot(grid,1-b,c=COL[1],ls='--',label='Training: reference score');ax.axhline(1-p[0],c=COL[2],ls=':',label='Assumed common limit')
        ax.scatter(N,1-y[:,t],s=17,c=COL[0]);ax.scatter(N,1-yref[:,t],s=17,c=COL[1],marker='x');ax.set(xlabel='Training geometries per fold',ylabel='R² / reference score',ylim=(-.05,1.02))
    legend(fig,axes,3);save(fig,'11_shared_limit_hypothesis','Additional hypothesis of a common asymptote on a common target-variance scale. A vanishing asymptotic gap is built into the parameterisation and is not established by the observed anchors.')
    (OUT/'plot_manifest.json').write_text(json.dumps(MAN,indent=2),encoding='utf-8')
    print('Rendered 11 English plots from the saved numerical results.',flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plots-only',action='store_true',help='Render saved results without recomputing fits.')
    args=parser.parse_args()
    make_plots() if args.plots_only else main()
