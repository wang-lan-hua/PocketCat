"""Training-neighbor features and validation-fitted residual correction."""
from __future__ import annotations
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.isotonic import IsotonicRegression
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, Lipinski, rdMolDescriptors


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
