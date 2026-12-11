#!/usr/bin/env python3
"""Offline Test 0 analysis for the shared landmark measurement pipeline."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

EDGES = np.arange(1., 10.)
LABELS = [f'{i}-{i+1} m' for i in range(1, 9)]
COLS = ['true_range', 'true_bearing', 'measured_range', 'measured_bearing',
        'range_error', 'bearing_error', 'sync_dt']


def wrap(a):
    return (a + np.pi) % (2*np.pi) - np.pi


def read_data(paths):
    frames = []
    for p in paths:
        d = pd.read_csv(p)
        missing = set(COLS + ['color']) - set(d.columns)
        if missing:
            raise ValueError(f'{p}: missing columns {sorted(missing)}')
        if 'recording_id' not in d:
            d['recording_id'] = Path(p).stem
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    for c in COLS:
        d[c] = pd.to_numeric(d[c], errors='coerce')
    finite = np.isfinite(d[COLS]).all(axis=1)
    sync = d.sync_dt.between(0, .02)
    in_range = d.true_range.between(1, 9) & (d.measured_range > 0)
    consistent = (np.isclose(d.range_error, d.measured_range-d.true_range, atol=1e-7, rtol=1e-6)
                  & np.isclose(wrap(d.bearing_error-wrap(d.measured_bearing-d.true_bearing)), 0, atol=1e-7))
    valid = finite & sync & in_range & consistent & d.color.notna()
    print(f'Input rows: {len(d)}; invalid/nonfinite: {(~finite).sum()}; bad sync: {(~sync).sum()}; outside range/invalid measured range: {(~in_range).sum()}; inconsistent residual: {(~consistent).sum()} (counts may overlap)')
    d = d.loc[valid].copy()
    if 'timestamp_ns' in d:
        before = len(d)
        d = d.drop_duplicates(['recording_id','color','timestamp_ns'])
        print(f'Duplicate rows removed within recording/color: {before-len(d)}')
    if d.empty:
        raise ValueError('No valid rows in the 1-9 m calibration interval.')
    d['distance_bin'] = np.clip(np.searchsorted(EDGES, d.true_range, side='right')-1, 0, 7)
    return d


def summarize(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    sd = np.std(x, ddof=1) if n >= 2 else np.nan
    varying = n >= 2 and sd > 0
    return dict(n=n, bias=np.mean(x) if n else np.nan,
                variance=sd**2, std=sd,
                rmse=np.sqrt(np.mean(x*x)) if n else np.nan,
                skewness=stats.skew(x, bias=False) if n>=3 and varying else np.nan,
                excess_kurtosis=stats.kurtosis(x, bias=False) if n>=4 and varying else np.nan,
                normality_p=stats.normaltest(x).pvalue if n>=20 and varying else np.nan,
                q05=np.quantile(x,.05) if n else np.nan,
                q95=np.quantile(x,.95) if n else np.nan)


def corr(a,b):
    if len(a)<3 or np.std(a)==0 or np.std(b)==0:
        return np.nan
    return np.corrcoef(a,b)[0,1]


def statistics(d, out):
    rows=[]
    for i,label in enumerate(LABELS):
        q=d[d.distance_bin==i]
        row={'distance_bin':label,'n':len(q),'n_recordings':q.recording_id.nunique(),
             'range_bearing_corr':corr(q.range_error,q.bearing_error)}
        for c,prefix in [('range_error','range'),('bearing_error','bearing')]:
            row.update({prefix+'_'+k:v for k,v in summarize(q[c]).items() if k!='n'})
        rows.append(row)
    s=pd.DataFrame(rows)
    s.to_csv(out/'statistics.csv',index=False)
    print(s[['distance_bin','n','range_bias','range_std','bearing_bias','bearing_std']].to_string(index=False))
    by_color=[]
    for (color,i),q in d.groupby(['color','distance_bin']):
        row={'color':color,'distance_bin':LABELS[i],'n':len(q)}
        for c,prefix in [('range_error','range'),('bearing_error','bearing')]:
            row.update({prefix+'_'+k:v for k,v in summarize(q[c]).items() if k!='n'})
        by_color.append(row)
    pd.DataFrame(by_color).to_csv(out/'statistics_by_color.csv',index=False)
    d2=d.copy()
    d2['bearing_bin_deg']=pd.cut(np.degrees(d2.true_bearing), [-180,-20,-10,0,10,20,180],include_lowest=True)
    d2.groupby(['distance_bin','bearing_bin_deg'], observed=False).agg(n=('range_error','size'),range_bias=('range_error','mean'),range_std=('range_error','std'),bearing_bias=('bearing_error','mean'),bearing_std=('bearing_error','std')).to_csv(out/'statistics_by_bearing.csv')
    return s


def histograms(d, out, col, unit):
    fig,axes=plt.subplots(4,2,figsize=(11,12),layout='constrained')
    for i,ax in enumerate(axes.flat):
        x=d.loc[d.distance_bin==i,col].to_numpy()
        ax.set_title(f'{LABELS[i]} (n={len(x)})')
        ax.set_xlabel(f'Error ({unit})'); ax.set_ylabel('Probability density')
        if len(x)<2 or np.std(x)==0:
            ax.text(.5,.5,'Insufficient or constant data',ha='center',transform=ax.transAxes)
            continue
        ax.hist(x,bins='fd' if len(x)<100 else min(80,max(10,int(np.sqrt(len(x))))),density=True,alpha=.6,label='Empirical')
        mu,sd=stats.norm.fit(x)
        xx=np.linspace(min(x.min(),mu-4*sd,0),max(x.max(),mu+4*sd,0),500)
        ax.plot(xx,stats.norm.pdf(xx,mu,sd),label='Fitted Gaussian')
        ax.axvline(0,ls='--',lw=1,label='Zero error'); ax.legend(fontsize=8)
    fig.suptitle(f'{col.replace("_"," ").title()} distributions')
    fig.savefig(out/f'{col}_histograms.png',dpi=160); plt.close(fig)
    fig,axes=plt.subplots(4,2,figsize=(11,12),layout='constrained')
    for i,ax in enumerate(axes.flat):
        x=d.loc[d.distance_bin==i,col].to_numpy()
        if len(x)>=3 and np.std(x)>0:
            stats.probplot(x,dist='norm',plot=ax)
        else:
            ax.text(.5,.5,'Insufficient or constant data',ha='center',transform=ax.transAxes)
        ax.set_title(f'{LABELS[i]} (n={len(x)})')
    fig.suptitle(f'{col.replace("_"," ").title()} Gaussian Q-Q plots')
    fig.savefig(out/f'{col}_qq.png',dpi=160); plt.close(fig)


def overview(d,s,out):
    for col,prefix,unit in [('range_error','range','m'),('bearing_error','bearing','rad')]:
        fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
        for color,q in d.groupby('color'):
            ax.scatter(q.true_range,q[col],s=6,alpha=.25,label=color)
        centers=(EDGES[:-1]+EDGES[1:])/2
        ax.errorbar(centers,s[prefix+'_bias'],yerr=s[prefix+'_std'],fmt='o-',capsize=3,label='Bin mean ± sample SD')
        ax.axhline(0,ls='--',lw=1); ax.set(xlabel='True range (m)',ylabel=f'{prefix.title()} error ({unit})'); ax.legend()
        fig.savefig(out/f'{col}_vs_distance.png',dpi=160); plt.close(fig)
        fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
        for color,q in d.groupby('color'):
            ax.scatter(np.degrees(q.true_bearing),q[col],s=6,alpha=.3,label=color)
        ax.axhline(0,ls='--',lw=1); ax.set(xlabel='True bearing (degrees)',ylabel=f'{prefix.title()} error ({unit})'); ax.legend()
        fig.savefig(out/f'{col}_vs_bearing.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4),layout='constrained')
    ax.bar(LABELS,s.n); ax.axhline(500,ls='--',label='Suggested target (500)'); ax.set_ylabel('Samples'); ax.legend()
    fig.savefig(out/'sample_counts.png',dpi=160); plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',nargs='+',help='Independent calibration CSV file(s), not duplicate bag replays')
    parser.add_argument('--out',default='analysis_results',help='Output directory')
    args=parser.parse_args(); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    d=read_data(args.csv); d.to_csv(out/'cleaned_measurements.csv',index=False)
    print(f'Accepted samples: {len(d)}; max sync: {1000*d.sync_dt.max():.3f} ms')
    print('Samples per landmark:\n'+d.groupby('color').size().to_string())
    s=statistics(d,out)
    for col,unit in [('range_error','m'),('bearing_error','rad')]:
        histograms(d,out,col,unit)
    overview(d,s,out)
    print(f'Outputs saved to {out.resolve()}')
    print('Normality p-values are exploratory: serial correlation and multiple comparisons limit interpretation.')

if __name__=='__main__':
    main()
