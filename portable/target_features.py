"""Target-conditioned features and exactly solved shared/private ridge."""
import re
import numpy as np

MASK = ['n_targets','n_expression','n_dependency','expression_fraction','dependency_fraction','expression_missing','dependency_missing']
BIO = ['expression_mean','expression_std','dependency_min','dependency_std']


def symbol(value):
    return re.sub(r'[^A-Z0-9]', '', re.sub(r'\s+\([^()]+\)$', '', str(value)).upper())


class Features:
    def __init__(self, expression, mapping, crispr):
        self.expression, self.mapping, self.crispr = expression, mapping, crispr
        names = expression.meta_info['gene_expression']
        lookup = {}
        for j, name in enumerate(names):
            lookup.setdefault(symbol(name), []).append(j)
        self.ambiguous = {k:v for k,v in lookup.items() if len(v)>1}
        self.genes = sorted({g for v in mapping.values() for g in v})
        self.indices = {g: lookup[symbol(g)][0] for g in self.genes
                        if symbol(g) in lookup and len(lookup[symbol(g)])==1}
        self.columns = sorted(set(self.indices.values()))
        self.position = {g:self.columns.index(j) for g,j in self.indices.items()}

    def matrix(self, cells):
        return np.asarray(self.expression.get_feature_matrix('gene_expression',np.asarray(cells,str)),np.float32)[:,self.columns].astype(np.float64)

    def fit(self, training_cells):
        self.training_cells = sorted(set(training_cells))
        values = self.matrix(self.training_cells)
        self.mean = np.nanmean(values,axis=0)
        self.scale = np.nanstd(values,axis=0)
        self.mean = np.where(np.isfinite(self.mean),self.mean,0.)
        self.scale = np.where(np.isfinite(self.scale)&(self.scale>0),self.scale,1.)
        return self

    def transform(self, frame):
        cells, inv = np.unique(frame.cell_line_name.to_numpy(str),return_inverse=True)
        x = (self.matrix(cells)-self.mean)/self.scale
        dep = self.crispr.reindex(cells)
        result = np.full((len(frame),len(MASK)+len(BIO)),np.nan,np.float64)
        for drug, positions in frame.groupby('pubchem_id',sort=False).indices.items():
            rows = np.asarray(positions,int)
            genes = sorted(set(self.mapping.get(str(drug),[])))
            ix = [self.position[g] for g in genes if g in self.position]
            xv = x[inv[rows]][:,ix] if ix else np.empty((len(rows),0))
            qv = dep.reindex(columns=genes).to_numpy(float)[inv[rows]] if genes else np.empty((len(rows),0))
            xn = np.isfinite(xv).sum(1); qn = np.isfinite(qv).sum(1); total=len(genes)
            result[rows,:7]=np.column_stack([np.full(len(rows),total),xn,qn,
                xn/max(total,1),qn/max(total,1),(xn==0).astype(float),(qn==0).astype(float)])
            if ix:
                ok=xn>0
                xx=np.where(np.isfinite(xv),xv,0.)
                mean=xx.sum(1)/np.maximum(xn,1)
                std=np.sqrt(np.maximum((xx**2).sum(1)/np.maximum(xn,1)-mean**2,0.))
                result[rows[ok],7]=mean[ok]; result[rows[ok],8]=std[ok]
            if genes:
                ok=qn>0
                qq=np.where(np.isfinite(qv),qv,0.)
                mean=qq.sum(1)/np.maximum(qn,1)
                std=np.sqrt(np.maximum((qq**2).sum(1)/np.maximum(qn,1)-mean**2,0.))
                minimum=np.where(np.isfinite(qv),qv,np.inf).min(1)
                result[rows[ok],9]=minimum[ok];result[rows[ok],10]=std[ok]
        return result

    def state(self):
        return dict(training_cells=self.training_cells,indices=self.indices,columns=self.columns,
                    position=self.position,mean=self.mean,scale=self.scale,ambiguous=self.ambiguous)

    def load(self,state):
        for k,v in state.items():setattr(self,k,v)
        return self


def preprocess(values, bio, state=None):
    raw=values if bio else values[:,:len(MASK)]
    if state is None:
        count=np.isfinite(raw).sum(0)
        fill=np.where(count>0,np.nansum(raw,0)/np.maximum(count,1),0.)
        raw=np.where(np.isfinite(raw),raw,fill)
        mean=raw.mean(0);scale=raw.std(0);scale=np.where(scale>0,scale,1.)
        state=dict(fill=fill,mean=mean,scale=scale)
    else: raw=np.where(np.isfinite(raw),raw,state['fill'])
    return np.column_stack([np.ones(len(raw)),(raw-state['mean'])/state['scale']]),state


def solve(x,y,drugs,penalty):
    tasks,inv=np.unique(np.asarray(drugs,str),return_inverse=True)
    n,p=x.shape;d=len(tasks)
    a=np.zeros((d,p,p));h=np.zeros((d,p))
    for j in range(d):
        z=x[inv==j];r=y[inv==j]
        a[j]=z.T@z/n;h[j]=z.T@r/n
    system=a+penalty/d*np.eye(p)[None,:,:]
    solved_a=np.linalg.solve(system,a)
    solved_h=np.linalg.solve(system,h[...,None])[...,0]
    schur=a.sum(0)+penalty*np.eye(p)-np.einsum('dij,djk->ik',a,solved_a)
    rhs=h.sum(0)-np.einsum('dij,dj->i',a,solved_h)
    shared=np.linalg.solve(schur,rhs)
    private=solved_h-np.einsum('dij,j->di',solved_a,shared)
    pred=np.sum(x*(shared[None,:]+private[inv]),axis=1)
    residual=pred-y
    grad_shared=x.T@residual/n+penalty*shared
    grad_private=np.stack([x[inv==j].T@residual[inv==j]/n for j in range(d)])+penalty/d*private
    stationarity=float(max(np.abs(grad_shared).max(),np.abs(grad_private).max()))
    assert stationarity<1e-9 and np.isfinite(pred).all()
    objective=float(np.mean(residual**2)/2+penalty/2*(shared@shared+np.sum(private**2)/d))
    return dict(tasks=tasks,shared=shared,private=private,penalty=float(penalty),
                objective=objective,stationarity=stationarity,training_residual_RMSE=float(np.sqrt(np.mean(residual**2))))


def predict(model,x,drugs):
    lookup={d:i for i,d in enumerate(model['tasks'])}
    inv=np.asarray([lookup.get(str(d),-1) for d in drugs]);known=inv>=0
    coefficients=np.broadcast_to(model['shared'],x.shape).copy()
    coefficients[known]+=model['private'][inv[known]]
    return np.sum(x*coefficients,1)


def self_check():
    rng=np.random.default_rng(14)
    x=np.column_stack([np.ones(19),rng.normal(size=(19,3))]);y=rng.normal(size=19)
    drugs=np.asarray(['a']*5+['b']*14)
    m=solve(x,y,drugs,1.)
    full=np.zeros((19,12));full[:,:4]=x;full[:5,4:8]=x[:5];full[5:,8:]=x[5:]
    penalty=np.diag([1.]*4+[.5]*8)
    exact=np.linalg.solve(full.T@full/19+penalty,full.T@y/19)
    packed=np.concatenate([m['shared'],m['private'].ravel()])
    assert np.max(np.abs(packed-exact))<1e-12
    assert np.max(np.abs(predict(m,x,drugs)-full@exact))<1e-12
    assert abs(predict(m,x[:1],['unknown'])[0]-x[0]@m['shared'])<1e-12
    missing=np.array([[1.,np.nan],[1.,np.nan]])
    z,st=preprocess(missing,True);assert np.isfinite(z).all() and np.array_equal(z[:,1:],np.zeros((2,2)))
    import pandas as pd
    class Toy:
        meta_info={'gene_expression':['A','B']}
        values={'t1':[0.,1.],'t2':[2.,3.],'q':[5.,2.]}
        def get_feature_matrix(self,view,cells):return np.asarray([self.values[c] for c in cells],np.float32)
    dep=pd.DataFrame({'A (1)':[-1.,-.5,-1.],'B (2)':[0.,-1.,np.nan]},index=['t1','t2','q'])
    ff=Features(Toy(),{'d':['A (1)','B (2)'],'single':['A (1)']},dep).fit(['t1','t2'])
    frame=pd.DataFrame({'cell_line_name':['q','q','q'],'pubchem_id':['d','single','absent']})
    v=ff.transform(frame)
    assert np.allclose(v[0],[2,2,1,1,.5,0,0,2,2,-1,0])
    assert np.allclose(v[1],[1,1,1,1,1,0,0,4,0,-1,0])
    assert np.allclose(v[2,:7],[0,0,0,0,0,1,1]) and np.isnan(v[2,7:]).all()
    assert np.array_equal(ff.mean,[1.,2.])
    return dict(passed=True,normal_equation_max_abs=float(np.max(np.abs(packed-exact))),
                checks=['unequal_drug_counts_full_normal_equations','unknown_private_zero','constant_and_all_missing_columns',
                        'feature_aggregation_known_values','training_only_gene_statistics','singleton_and_missing_targets'])
