"""Standalone, read-only bootstrap replay using anonymous group sums. Requires only NumPy."""
import csv
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
def weighted(file,size):
    with np.load(root/file,allow_pickle=False) as data:
        names=list(data['models']) if 'models' in data else []
        stats={k:data[k] for k in data.files if k!='models'}
    n=len(next(iter(stats.values())))
    rng=np.random.default_rng(20261123)
    weights=np.vstack([np.ones(n)]+[rng.multinomial(n,np.full(n,1/n),size=size) for _ in range(5000//size)])
    return names,{k:weights@v for k,v in stats.items()}
def stats(x):
    assert len(x)==5001 and np.isfinite(x).all()
    return np.r_[x[0],np.quantile(x[1:],[.025,.975])]
def check(x,y):
    np.testing.assert_allclose(x,y,atol=1e-10,rtol=0)
def rows(p):
    with (root/p).open(encoding='utf-8-sig',newline='') as h:
        return list(csv.DictReader(h))
intervals=rows('intervals.csv')
assert len(intervals)==45
for ds in ['GDSC2','CTRPv2']:
    labels,b=weighted(ds+'.npz',250)
    n=b['rows']
    rm=np.sqrt(b['total']/n)
    nr=1-b['total']/(b['dy2']-b['dy']**2/n)
    ir=1-b['interaction']/b['ry2']
    stats_y=b['ry2']-b['ry']**2/n
    def pcc(m):
        j=labels.index(m)
        p=b['rp'][:,j:j+1]
        prod=b['ryrp'][:,j:j+1]-b['ry']*p/n
        return (prod/np.sqrt(stats_y*(b['rp2'][:,j:j+1]-p**2/n)))[:,0]
    i,j=labels.index('M1'),labels.index('M6')
    den=b['total'][:,i]-b['total'][:,j]
    assert np.all(den>np.finfo(float).eps*b['total'][0,i])
    gain=b['interaction'][:,i]-b['interaction'][:,j]
    x={'Interaction share (%)':100*gain/den}
    for lab,name in [('M0','Drug mean'),('M1','Tuned RF'),('M2','TraceNormMTL'),('GB_DrEval','Gradient boosting')]:
        if lab in labels:x[name+' minus DV RMSE']=rm[:,labels.index(lab)]-rm[:,j]
    for m,name in [('M1','Forest'),('M6','DV-TDMTL')]:
        x[name+' interaction Pearson r']=pcc(m)
        x[name+' interaction R²']=ir[:,labels.index(m)]
    x['Difference in Pearson r']=pcc('M6')-pcc('M1')
    x['Difference in interaction R²']=ir[:,j]-ir[:,i]
    for row in intervals:
        if row['dataset']!=ds:continue
        key=row['metric']
        if ' to ' in key:
            u,_,v,field=key.split()
            a,c=labels.index(u),labels.index(v)
            x[key]=rm[:,a]-rm[:,c] if field=='pooled_RMSE' else ir[:,c]-ir[:,a]
        check(stats(x[key]),[float(row[k]) for k in ['point','low','high']])
    for row in rows('evidence/table_C.csv'):
        if row['dataset']==ds:
            k=labels.index(row['model_id'])
            check([rm[0,k],nr[0,k],ir[0,k]],[float(row[q]) for q in ['pooled_RMSE','normalized_R2','interaction_R2']])
    print(ds,'RMSE / normalized R2 / interaction R2:',rm[0,j],nr[0,j],ir[0,j])
_,d=weighted('CTRPv2_dual.npz',200)
v=stats((d['sse4']-d['sse2'])/d['den'])
orig=next(z for z in rows('evidence/paired_bootstrap.csv') if z['dataset']=='CTRPv2' and z['comparison']=='V2 − V4')
check(v,[-float(orig[k]) for k in ['delta_interaction_R2','interaction_R2_CI95_high','interaction_R2_CI95_low']])
print('CTRPv2 V2 minus V4 interaction R2 and paired 95% CI:',v)
print('PASS: 45 common-panel estimates and intervals, Table C RMSE and R2 values, and the additional V2/V4 comparison.')
