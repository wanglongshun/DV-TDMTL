"""Forward inference for the DV-TDMTL evaluation-fold models."""
from pathlib import Path
import argparse
import csv
import hashlib
import json

import numpy as np
import pandas as pd
import torch

import target_features

HERE = Path(__file__).resolve().parent
KEY = ["cell_line_name", "pubchem_id"]
PRE = ("top_indices","feature_means","scaler_mean","scaler_scale","components","coordinate_mean","coordinate_scale")

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def input_csv(path, *, columns=None, string_columns=("cell_line_name",)):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        heading = next(csv.reader(stream), None)
    if not heading or len(set(heading)) != len(heading) or any(not name.strip() for name in heading):
        raise ValueError(f"Expected a nonempty CSV with unique, nonblank column names: {path}")
    return pd.read_csv(path, usecols=columns, dtype=dict.fromkeys(string_columns, str))

class Expression:
    def __init__(self, matrix, cells, names):
        self.matrix = pd.DataFrame(matrix,index=cells)
        self.meta_info = {"gene_expression":np.array(names,dtype=str)}

    def get_feature_matrix(self, view, cells):
        return self.matrix.loc[cells].to_numpy()

def encode(values, weights, prefix):
    index, fill, mean, scale, pcs, center, sd = [weights[f"{prefix}_{k}"] for k in PRE]
    selected=values[:,index]
    scaled=(np.where(np.isfinite(selected),selected,fill)-mean)/scale
    coordinates=torch.from_numpy(np.ascontiguousarray(scaled)) @ torch.from_numpy(np.ascontiguousarray(pcs))
    return torch.from_numpy(((coordinates.numpy()-center)/sd).astype(np.float32,copy=False))

class Model:
    def __init__(self, dataset, fold, assets=HERE):
        if dataset not in ("GDSC2", "CTRPv2") or fold not in range(7):
            raise ValueError("Choose GDSC2 or CTRPv2 and an evaluation fold from 0 to 6")
        self.ds=dataset
        self.fold=fold
        stem=f"{dataset}_fold_{fold}"
        registry=read_json(assets/"registry.json")
        for name in (f"{stem}.npz",f"{stem}.json",f"{dataset}_inputs.json"):
            if sha(assets/"weights"/name)!=registry[name]:
                raise ValueError(f"Asset checksum mismatch for {name}")
        self.meta=read_json(assets/"weights"/f"{stem}.json")
        self.input=read_json(assets/"weights"/f"{dataset}_inputs.json")
        with np.load(assets/"weights"/f"{stem}.npz",allow_pickle=False) as f:
            self.weights={k:f[k] for k in f.files}

    @classmethod
    def from_fit(cls, dataset, fold, inputs, meta, weights):
        """In-memory model used during nested cross-fitting."""
        model = cls.__new__(cls)
        model.ds, model.fold = dataset, fold
        model.input, model.meta, model.weights = inputs, meta, weights
        return model

    def prepare(self, data):
        if data.columns.has_duplicates:
            raise ValueError("Expression column names, including gene identifiers, must be unique")
        if "cell_line_name" not in data or data.empty or data.cell_line_name.isna().any():
            raise ValueError("Expression requires nonempty cell_line_name identifiers")
        expected=self.input["expression_genes"]
        missing=[g for g in expected if g not in data.columns]
        if missing:
            raise ValueError(f"Missing {len(missing)} fitted input columns, including {missing[:3]}")
        try:
            cells=data.groupby("cell_line_name",sort=True)[expected].mean()
        except (TypeError, ValueError) as exc:
            raise ValueError("Expected numeric expression in the selected dataset's input units") from exc
        values=cells.to_numpy(dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("The upstream expression matrix must contain finite values after duplicate aggregation")
        if self.ds=="CTRPv2":
            if (values<0).any():
                raise ValueError("CTRPv2 requires nonnegative linear TPM")
            values=np.log2(values.astype(np.float64)+1).astype(np.float32)
        return Expression(values,cells.index,expected)

    def predict(self, keys, expression, dependency, stage="full"):
        if stage not in ("primary", "expression", "direct", "full"):
            raise ValueError("Unknown prediction stage")
        keys=keys[KEY].copy().reset_index(drop=True)
        if keys.empty or keys.isna().any().any() or keys.duplicated().any():
            raise ValueError("Expected nonempty, unique, nonmissing query pairs")
        if set(keys.cell_line_name)&set(self.meta["train_cells"]):
            raise ValueError("A query cell appears in the fitting set of this fold")
        w=self.weights
        m=self.meta
        indices={d:i for i,d in enumerate(m["drug_ids"])}
        if set(keys.pubchem_id)-indices.keys():
            raise ValueError("Each query drug must belong to the fitted drug vocabulary")
        cells,ix=np.unique(keys.cell_line_name.to_numpy(str),return_inverse=True)
        if set(cells)-set(expression.matrix.index):
            raise ValueError("Expression is missing for a query cell")
        if dependency.index.has_duplicates:
            raise ValueError("Dependency input must have unique cell names")
        dependencies=dependency.reindex(index=cells,columns=self.input["dependency_genes"])
        if np.isinf(dependencies.to_numpy(float)).any():
            raise ValueError("Dependency input may contain missing values; infinities are invalid")
        drugs=np.array([indices[d] for d in keys.pubchem_id])
        cell_rows,drug_cols=torch.as_tensor(ix),torch.as_tensor(drugs)
        raw=expression.get_feature_matrix("gene_expression",cells)
        entries=[]
        views = [("primary", raw)]
        if stage != "primary":
            views.append(("auxiliary", raw[:, self.input["union_indices"]]))
        for prefix,values in views:
            x=encode(values,w,prefix)
            coeff=torch.from_numpy(w[f"{prefix}_weight"])
            shared=torch.from_numpy(w[f"{prefix}_cell_weight"])
            mu=torch.from_numpy(w[f"{prefix}_means"])
            sig=torch.from_numpy(w[f"{prefix}_scales"])
            entries.append(mu[drug_cols]+sig[drug_cols]*(x[cell_rows]*(shared[:,None]+coeff[:,drug_cols]).T).sum(1))
        if stage == "primary":
            return keys.assign(prediction=entries[0].numpy(), dataset=self.ds, model_fold=self.fold)
        alpha=torch.tensor(m["alpha"],dtype=torch.float32)
        base=alpha*entries[0]+(1-alpha)*entries[1]
        if stage == "expression":
            return keys.assign(prediction=base.numpy(), dataset=self.ds, model_fold=self.fold)
        mapping=self.input["targets"]
        scale=torch.from_numpy(w["primary_scales"])[drug_cols]
        z=np.zeros(len(keys),dtype=np.float32)
        beta=np.zeros(len(keys),dtype=np.float32)
        available=np.zeros(len(keys),dtype=bool)
        for drug, pos in keys.groupby("pubchem_id",sort=False).indices.items():
            if drug not in m["target_parameters"]:
                continue
            mean,sd,slope=m["target_parameters"][drug]
            genes=mapping.get(drug,[])
            if not genes:
                continue
            raw_scores=dependencies[genes].mean(axis=1,skipna=True).to_numpy(dtype=np.float32)[ix[pos]]
            ok=np.isfinite(raw_scores)
            valid=np.asarray(pos)[ok]
            z[valid]=(raw_scores[ok]-mean)/sd
            beta[valid]=slope
            available[valid]=True
        correction=scale*torch.where(torch.from_numpy(available),
                                    torch.from_numpy(z)*(torch.from_numpy(beta)/scale),torch.zeros_like(scale))
        direct=(base+correction).numpy().astype(float)
        if stage == "direct":
            return keys.assign(prediction=direct, dataset=self.ds, model_fold=self.fold)
        state=dict(m["target_feature_state"],mean=w["target_mean"],scale=w["target_scale"])
        feats=target_features.Features(expression,mapping,dependencies).load(state).transform(keys)
        design,_=target_features.preprocess(feats,True,{k:w[f"head_preprocess_{k}"] for k in ("fill","mean","scale")})
        head=dict(tasks=m["head_drugs"],shared=w["head_shared"],private=w["head_private"])
        response_scale=np.array([m["response_scales"]["drugs"].get(d,m["response_scales"]["global_scale"])
                                 for d in keys.pubchem_id])
        predicted=direct+response_scale*target_features.predict(head,design,keys.pubchem_id)
        if not np.isfinite(predicted).all():
            raise ValueError("Nonfinite prediction")
        return keys.assign(prediction=predicted,dependency_observed=feats[:,2]>0,dataset=self.ds,model_fold=self.fold)

def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--dataset",required=True,choices=["GDSC2","CTRPv2"])
    args.add_argument("--fold",required=True,type=int,choices=range(7))
    args.add_argument("--keys",required=True,type=Path)
    args.add_argument("--expression",required=True,type=Path)
    args.add_argument("--stage",choices=("full","direct","expression","primary"),default="full")
    args.add_argument("--assets",type=Path,default=HERE,help="Directory containing registry.json and weights/")
    dep=args.add_mutually_exclusive_group(required=True)
    dep.add_argument("--dependencies",type=Path)
    dep.add_argument("--missing-dependencies",action="store_true")
    args.add_argument("--output",required=True,type=Path)
    options=args.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    model=Model(options.dataset,options.fold,options.assets)
    keys=input_csv(options.keys,columns=KEY,string_columns=KEY)
    expression=model.prepare(input_csv(options.expression))
    if options.dependencies:
        dependencies=input_csv(options.dependencies).set_index("cell_line_name")
    else:
        dependencies=pd.DataFrame()
    result=model.predict(keys,expression,dependencies,stage=options.stage)
    with options.output.open("x",encoding="utf-8",newline="") as stream:
        result.to_csv(stream,index=False)
    print(f"Wrote {len(result)} predictions to {options.output}")

if __name__=="__main__":
    main()

