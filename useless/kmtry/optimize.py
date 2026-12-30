"""Validation-selected Km calibration and train-only neighbour augmentation.

Run select first, then evaluate. No test labels/predictions are read by select.
All generated files are under kmtry. Existing inputs are never overwritten.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.isotonic import IsotonicRegression
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, Lipinski, rdMolDescriptors

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from srckcatkmkiv1.data.utils import is_catpred_valid_smiles

CACHE = ROOT / 'diagnostics/km_weighted_ensemble_20260923'
OLD = ROOT / 'checkpoints/kcatkmkiv1/km/0909_195741_Ensemble_km_DICAN_Layer3_kcatkmki_v1_n10_seed20_pk'


def dump(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def metrics(y, p):
    mse = float(np.mean((y-p)**2))
    return dict(n=len(y), r2=float(1-mse/np.var(y)), mse=mse,
                rmse=float(mse**0.5), mae=float(np.mean(np.abs(y-p))))


def frame(split):
    df = pd.read_csv(ROOT / f'dataset/km-random_{split}.csv')
    valid = df.substrate_smiles.map(is_catpred_valid_smiles)
    valid &= np.isfinite(pd.to_numeric(df.log10km_mean, errors='coerce'))
    return df.loc[valid].reset_index(drop=True)


def row_hash(df):
    h = hashlib.sha256()
    for s, m in zip(df.sequence, df.substrate_smiles):
        h.update((s+'\t'+m+'\n').encode())
    return h.hexdigest()


def load_base(split, df):
    tag = 'validation' if split == 'val' else 'test'
    old = np.load(CACHE / f'old10_{tag}.npz')
    hub = np.load(CACHE / f'huber5_{tag}.npz')
    target = df.log10km_mean.to_numpy(np.float32)
    assert np.array_equal(old['target'].astype(np.float32), target)
    assert np.array_equal(hub['target'].astype(np.float32), target)
    a, b = old['predictions'].astype(float), hub['predictions'].astype(float)
    bases = {'mse10': a.mean(1), 'huber5': b.mean(1),
             'mixed15': np.column_stack([a,b]).mean(1)}
    for i in range(10):
        bases[f'mse_seed{20+i}'] = a[:,i]
    for i in range(5):
        bases[f'huber_seed{20+i}'] = b[:,i]
    return bases


class TrainFeatures:
    """Reference labels come exclusively from official train, never query rows.

    Only sequence and SMILES are input features; pH, EC, taxonomy, source and
    target-derived CSV fields are deliberately not features.
    """
    def __init__(self, train):
        self.y = train.log10km_mean.to_numpy(float)
        self.mean = float(self.y.mean())
        self.sequences = train.sequence.tolist()
        self.smiles = train.substrate_smiles.tolist()
        self.seq_index, self.mol_index = defaultdict(list), defaultdict(list)
        for i,(s,m) in enumerate(zip(self.sequences, self.smiles)):
            self.seq_index[s].append(i)
            self.mol_index[m].append(i)
        self.unique_seq = list(self.seq_index)
        self.seq_id = {s:i for i,s in enumerate(self.unique_seq)}
        self.seq_rows = np.array([self.seq_id[s] for s in self.sequences])
        self.vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(3,3),
                                          lowercase=False, dtype=np.float32)
        self.seq_vectors = self.vectorizer.fit_transform(self.unique_seq)
        self.fp, self.desc = {}, {}
        for m in self.mol_index:
            self.molecule(m)

    def molecule(self, m):
        if m not in self.fp:
            mol = Chem.MolFromSmiles(m)
            self.fp[m] = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
            self.desc[m] = [np.log1p(mol.GetNumAtoms()), Descriptors.MolLogP(mol),
                np.log1p(Descriptors.MolWt(mol)), rdMolDescriptors.CalcTPSA(mol)/100,
                Lipinski.NumHDonors(mol), Lipinski.NumHAcceptors(mol),
                Lipinski.NumRotatableBonds(mol), rdMolDescriptors.CalcNumRings(mol)]
        return self.fp[m], self.desc[m]

    def transform(self, query):
        rows=[]
        vectors=self.vectorizer.transform(query.sequence)
        for qi,(s,m) in enumerate(zip(query.sequence,query.substrate_smiles)):
            fp, desc = self.molecule(m)
            same_s=self.seq_index.get(s,[])
            same_m=self.mol_index.get(m,[])
            row=[np.log1p(len(s)), np.log1p(len(same_s)),np.log1p(len(same_m)),*desc]
            # Numeric descriptors are target-independent, while each neighbour
            # target below is from the fixed, filtered TRAIN reference only.
            for idx, kind in ((same_s,'ligand'),(same_m,'protein')):
                if idx:
                    if kind=='ligand':
                        sims=np.asarray(DataStructs.BulkTanimotoSimilarity(fp,
                                             [self.fp[self.smiles[i]] for i in idx]))
                    else:
                        sims=(self.seq_vectors[self.seq_rows[idx]] @ vectors[qi].T).toarray().ravel()
                    # Stable tie handling and fixed top-k; no query label access.
                    order=np.argsort(-sims,kind='stable')[:5]
                    sims=sims[order]; ys=self.y[np.asarray(idx)[order]]
                    for k in (1,3,5):
                        sk=sims[:k]; yk=ys[:k]; w=np.maximum(sk,0)**4
                        pred=float(w@yk/w.sum()) if w.sum()>1e-10 else self.mean
                        row.extend([pred,float(sk.max()),float(sk.mean()),len(sk)])
                    row.extend([float(np.mean(self.y[idx])),len(idx)])
                else:
                    row.extend([self.mean,0.,0.,0.]*3+[self.mean,0.])
            rows.append(row)
        return np.asarray(rows,float)


def feature_matrix(p, raw, kind):
    # Use residual coordinates so all neighbour corrections vanish when absent.
    if kind=='affine':
        return p[:,None]
    if kind=='quadratic':
        return np.column_stack([p,p*p])
    numeric=np.column_stack([p,raw[:,:11]])
    extras=[]
    for start in (11,25):
        for j in (0,4,8):
            target, sim, _, count = raw[:,start+j:start+j+4].T
            for threshold in (0.,0.5,0.8,0.95):
                confidence=np.maximum((sim-threshold)/(1-threshold),0)**2
                extras.append((target-p)*confidence*(count>0))
        avg=raw[:,start+12]; n=raw[:,start+13]
        extras.append((avg-p)*n/(n+10))
    if kind=='neighbors':
        return np.column_stack([p,*extras])
    return np.column_stack([numeric,*extras])


def fit_predict(spec, p, raw, cats, y, fit, hold):
    if spec['kind']=='identity': return p[hold], None
    if spec['kind']=='isotonic':
        model=IsotonicRegression(out_of_bounds='clip').fit(p[fit],y[fit])
        return model.predict(p[hold]),model
    kind=spec['kind']
    x=feature_matrix(p,raw,kind)
    scaler=StandardScaler().fit(x[fit]); xf=scaler.transform(x[fit]); xh=scaler.transform(x[hold])
    enc=None
    if kind=='substrate_residual':
        enc=OneHotEncoder(handle_unknown='ignore',sparse_output=True)
        cf=enc.fit_transform(cats[fit,None]); ch=enc.transform(cats[hold,None])
        xf=sparse.hstack([xf,cf],format='csr'); xh=sparse.hstack([xh,ch],format='csr')
    model=Ridge(alpha=spec['alpha'],solver='lsqr').fit(xf,y[fit]-p[fit])
    return p[hold]+model.predict(xh),(scaler,enc,model)


def predict_fitted(spec, artifact, p, raw, cats):
    if spec['kind']=='identity': return p
    if spec['kind']=='isotonic': return artifact.predict(p)
    scaler,enc,model=artifact
    x=scaler.transform(feature_matrix(p,raw,spec['kind']))
    if enc is not None:
        x=sparse.hstack([x,enc.transform(cats[:,None])],format='csr')
    return p+model.predict(x)


def specs():
    out=[dict(kind='identity'),dict(kind='isotonic')]
    for kind in ('affine','quadratic','neighbors','descriptor_neighbors','substrate_residual'):
        for alpha in (1.,10.,100.,1000.):
            out.append(dict(kind=kind,alpha=alpha))
    return out


def select(out):
    if (out/'locked_selection.json').exists():
        raise FileExistsError('This selection is already locked; use a new run name')
    train,val=frame('train'),frame('val')
    y=val.log10km_mean.to_numpy(np.float32).astype(float)
    bases=load_base('val',val)
    plan={'base_predictors':list(bases),'candidate_calibrations':specs(),
          'selection':'5-fold GroupKFold(sequence_40cluster), minimum OOF MSE',
          'test_access_before_lock':False,'train_hash':row_hash(train),'val_hash':row_hash(val),
          'note':'Validation previously used to select network checkpoints; exploratory CV.'}
    dump(plan,out/'plan.json')
    cache=WORK/'reference_features.joblib'
    if cache.exists():
        payload=joblib.load(cache)
        assert payload['train_hash']==row_hash(train)
        ref=payload['reference']
    else:
        ref=TrainFeatures(train)
        joblib.dump({'train_hash':row_hash(train),'reference':ref},cache)
    raw=ref.transform(val); np.save(out/'validation_features.npy',raw)
    cats=val.substrate_smiles.to_numpy()
    folds=list(GroupKFold(5).split(raw,y,val.sequence_40cluster.to_numpy()))
    scores=[]; oofs={}
    for name,p in bases.items():
        for spec in specs():
            oof=np.empty(len(y))
            for fit,hold in folds:
                oof[hold],_=fit_predict(spec,p,raw,cats,y,fit,hold)
            key=name+'__'+spec['kind']+'__'+str(spec.get('alpha',0))
            row={'key':key,'base':name,**spec,**metrics(y,oof)}
            scores.append(row); oofs[key]=oof
        best=min((r for r in scores if r['base']==name),key=lambda r:r['mse'])
        print('VALIDATION',name,json.dumps(best),flush=True)
    winners={}
    for group in ('ensemble','single'):
        candidates=[r for r in scores if ('seed' in r['base'])==(group=='single')]
        win=min(candidates,key=lambda r:r['mse'])
        _,artifact=fit_predict(win,bases[win['base']],raw,cats,y,np.arange(len(y)),np.arange(len(y)))
        joblib.dump(artifact,out/f'{group}_calibrator.joblib')
        winners[group]=win
        np.save(out/f'{group}_validation_oof.npy',oofs[win['key']])
    # Continuous seed20-29 ensemble is also retained independently of mixed candidates.
    win=min((r for r in scores if r['base']=='mse10'),key=lambda r:r['mse'])
    _,art=fit_predict(win,bases['mse10'],raw,cats,y,np.arange(len(y)),np.arange(len(y)))
    joblib.dump(art,out/'continuous10_calibrator.joblib'); winners['continuous10']=win
    pd.DataFrame(scores).sort_values('mse').to_csv(out/'validation_candidates.csv',index=False)
    dump(winners,out/'locked_selection.json')
    print('LOCKED',json.dumps(winners),flush=True)


def evaluate(out):
    if (out/'test_report.json').exists(): raise FileExistsError('Test already evaluated')
    locked=json.loads((out/'locked_selection.json').read_text())
    test=frame('test'); bases=load_base('test',test)
    ref=joblib.load(WORK/'reference_features.joblib')['reference']
    raw=ref.transform(test); y=test.log10km_mean.to_numpy(np.float32).astype(float)
    output={'target':y}; report={'n':len(test),'test_hash':row_hash(test),'locked':locked,'results':{}}
    for key,spec in locked.items():
        p=bases[spec['base']]
        art=joblib.load(out/f'{key}_calibrator.joblib')
        pred=predict_fitted(spec,art,p,raw,test.substrate_smiles.to_numpy())
        output[key]=pred
        report['results'][key]={'raw':metrics(y,p),'calibrated':metrics(y,pred)}
    pd.DataFrame(output).to_csv(out/'locked_test_predictions.csv',index=False)
    dump(report,out/'test_report.json')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    RDLogger.DisableLog('rdApp.*')
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['select','evaluate'])
    parser.add_argument('--run',default='calibration_v1')
    args=parser.parse_args(); out=WORK/args.run; out.mkdir(exist_ok=True,parents=True)
    if args.action=='select': select(out)
    else: evaluate(out)
