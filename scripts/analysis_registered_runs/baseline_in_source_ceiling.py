# Purpose : Within-source ceiling of the baseline with bootstrap intervals.
# Inputs  : <clean file> <split list> <out csv>.
# Produces: results/registered_run_analyses/baseline_in_source_ceiling.csv. Table S26.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""TF-IDF logistic-regression baseline (recipe of run_tfidf_baseline.py): the within-source ceiling.
For each source S and each of the two folds that train on it: (a) ceiling: train on the S rows of that fold's training part ONLY (C by validation macro-F1 on the S rows of its validation part),
score the S rows of the fold's in-source reference part; (b) seen: the registered fold model (training on both sources) scored on the same S reference rows; (c) unseen: the model of the fold that holds S out scored on S.
Macro-F1 and AUROC, mean of the two folds for (a) and (b); 95% percentile bootstrap (2,000 resamples, seed 20260101; test rows resampled independently) for each figure.
Reads the private clean file; prints and writes scores and counts only, never text.
Usage: python3 -I script.py CLEAN_CSV SPLIT_LISTS_CSV OUT_CSV"""
import sys,numpy as np,pandas as pd
from scipy.sparse import hstack
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
CLEAN,SPL,OUT=sys.argv[1:4];FOLDS=['AraDepSu','DCAT10','AMG'];B=2000
df=pd.read_csv(CLEAN,encoding='utf-8-sig',usecols=['source','row_id','text','label_A']);df['text']=df.text.astype(str)
sp=pd.read_csv(SPL);df['k']=list(zip(df.source,df.row_id.astype(str)));idx={k:i for i,k in enumerate(df.k)}
def part(f,p,src=None):
    s=sp[(sp.fold_test_source==f)&(sp.part==p)]
    if src:s=s[s.source==src]
    return df.iloc[[idx[(a,str(b))] for a,b in zip(s.source,s.row_id)]]
def auc(l,s):
    n1=int(l.sum());n0=len(l)-n1;return (rankdata(s)[l==1].sum()-n1*(n1+1)/2)/(n1*n0)
def fit(tr,va):
    w=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True);c=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=3,sublinear_tf=True,max_features=300000)
    Xt=hstack([w.fit_transform(tr.text),c.fit_transform(tr.text)]).tocsr();T=lambda d:hstack([w.transform(d.text),c.transform(d.text)]).tocsr();best=None
    for C in[0.1,1,10]:
        m=LogisticRegression(C=C,class_weight='balanced',max_iter=3000).fit(Xt,tr.label_A);s=f1_score(va.label_A,m.predict(T(va)),average='macro')
        if best is None or s>best[0]:best=(s,C,m)
    return best[2],T
def score(m,T,d):
    X=T(d);return d.label_A.values,m.predict(X),m.decision_function(X)
def ci(l,p,s):
    rng=np.random.default_rng(20260101);f=[];a=[]
    for _ in range(B):
        i=rng.integers(0,len(l),len(l));f.append(f1_score(l[i],p[i],average='macro'));a.append(auc(l[i],s[i]))
    return np.percentile(f,[2.5,97.5]),np.percentile(a,[2.5,97.5])
rows=[]
for S in FOLDS:
    res={'ceiling':[], 'seen':[]}
    for F in FOLDS:
        if F==S:continue
        # registered fold model (both sources)
        m2,T2=fit(part(F,'train'),part(F,'validation'));ref=part(F,'in_source_reference',S)
        l,p,s=score(m2,T2,ref);res['seen'].append((l,p,s))
        m1,T1=fit(part(F,'train',S),part(F,'validation',S));l,p,s=score(m1,T1,ref);res['ceiling'].append((l,p,s))
        print('fold',F,'source',S,'train rows S',len(part(F,'train',S)),'ref rows',len(ref),flush=True)
    mu,Tu=fit(part(S,'train'),part(S,'validation'));res['unseen']=[score(mu,Tu,part(S,'test_unseen_source'))]
    for k,v in res.items():
        f1=float(np.mean([f1_score(l,p,average='macro') for l,p,s in v]));au=float(np.mean([auc(l,s) for l,p,s in v]))
        cf,ca=ci(*[np.concatenate([x[j] for x in v]) for j in range(3)]) if len(v)>1 else ci(*v[0])
        rows.append(dict(source=S,role=k,n_rows=int(sum(len(x[0]) for x in v)),macro_f1=round(f1,4),auroc=round(au,4),f1_lo=round(cf[0],4),f1_hi=round(cf[1],4),auc_lo=round(ca[0],4),auc_hi=round(ca[1],4)));print(rows[-1],flush=True)
pd.DataFrame(rows).to_csv(OUT,index=False)
