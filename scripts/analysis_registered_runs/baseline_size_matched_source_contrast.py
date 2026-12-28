# Purpose : Baseline trained on 2,454 texts of the source itself against 2,454 texts of the partner source, on identical test texts.
# Inputs  : <clean file> <split list> <out csv>.
# Produces: results/registered_run_analyses/baseline_size_matched_source_contrast.csv. Table S26.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""TF-IDF logistic-regression baseline: a training-size-matched contrast of the source of the training texts, on identical test texts.
For each source S and each of the two folds that train on it (the fold's other training source Q is the partner): the S rows of the fold's in-source reference part are scored by (a) a model trained on
n texts drawn at random from the S rows of the fold's training part and (b) a model trained on n texts drawn from the Q rows of the same training part, n = min(2,454, rows of S, rows of Q), same recipe
(C by validation macro-F1 on the same source's validation rows). Five random draws per cell (seeds 20260101 to 20260105); mean over draws and folds; the difference (a) minus (b) is paired on the same test rows,
95% percentile interval of 2,000 resamples of the test rows. Reads the private clean file; writes scores and counts only.
Usage: python3 -I script.py CLEAN_CSV SPLIT_LISTS_CSV OUT_CSV"""
import sys,numpy as np,pandas as pd
from scipy.sparse import hstack
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
CLEAN,SPL,OUT=sys.argv[1:4];FOLDS=['AraDepSu','DCAT10','AMG'];B=2000;N=2454
df=pd.read_csv(CLEAN,encoding='utf-8-sig',usecols=['source','row_id','text','label_A']);df['text']=df.text.astype(str)
sp=pd.read_csv(SPL);df['k']=list(zip(df.source,df.row_id.astype(str)));idx={k:i for i,k in enumerate(df.k)}
def part(f,p,src):
    s=sp[(sp.fold_test_source==f)&(sp.part==p)&(sp.source==src)];return df.iloc[[idx[(a,str(b))] for a,b in zip(s.source,s.row_id)]]
def auc(l,s):
    n1=int(l.sum());n0=len(l)-n1;return (rankdata(s)[l==1].sum()-n1*(n1+1)/2)/(n1*n0)
def fit_score(tr,va,te):
    w=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True);c=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=3,sublinear_tf=True,max_features=300000)
    Xt=hstack([w.fit_transform(tr.text),c.fit_transform(tr.text)]).tocsr();T=lambda d:hstack([w.transform(d.text),c.transform(d.text)]).tocsr();best=None
    for C in[0.1,1,10]:
        m=LogisticRegression(C=C,class_weight='balanced',max_iter=3000).fit(Xt,tr.label_A);s=f1_score(va.label_A,m.predict(T(va)),average='macro')
        if best is None or s>best[0]:best=(s,m)
    X=T(te);return best[1].predict(X),best[1].decision_function(X)
rows=[]
for S in FOLDS:
    cells=[]
    for F in FOLDS:
        if F==S:continue
        Q=[x for x in FOLDS if x not in(S,F)][0]
        trS,trQ=part(F,'train',S),part(F,'train',Q);vaS,vaQ=part(F,'validation',S),part(F,'validation',Q);te=part(F,'in_source_reference',S);n=min(N,len(trS),len(trQ))
        y=te.label_A.values;res={'S':[],'Q':[]}
        for d in range(5):
            r=np.random.RandomState(20260101+d)
            for k,(tr,va) in{'S':(trS,vaS),'Q':(trQ,vaQ)}.items():
                p,s=fit_score(tr.iloc[r.choice(len(tr),n,replace=False)],va,te);res[k].append((p,s))
        cells.append((y,res,n,Q,F));print('S',S,'fold',F,'partner',Q,'n',n,flush=True)
    for k,name in(('S','trained on the source itself'),('Q','trained on the partner source')):
        f1=np.mean([np.mean([f1_score(y,p,average='macro') for p,s in res[k]]) for y,res,n,Q,F in cells]);au=np.mean([np.mean([auc(y,s) for p,s in res[k]]) for y,res,n,Q,F in cells])
        rows.append(dict(source=S,training=name,n_train=cells[0][2],test_rows=int(sum(len(c[0]) for c in cells)),macro_f1=round(float(f1),4),auroc=round(float(au),4)));print(rows[-1],flush=True)
    rng=np.random.default_rng(20260101);df1=[];da=[]
    for _ in range(B):
        a=[];b=[]
        for y,res,n,Q,F in cells:
            i=rng.integers(0,len(y),len(y))
            a.append(np.mean([f1_score(y[i],p[i],average='macro')-0 for p,s in res['S']])-np.mean([f1_score(y[i],p[i],average='macro') for p,s in res['Q']]))
            b.append(np.mean([auc(y[i],s[i]) for p,s in res['S']])-np.mean([auc(y[i],s[i]) for p,s in res['Q']]))
        df1.append(np.mean(a));da.append(np.mean(b))
    pt1=rows[-2]['macro_f1']-rows[-1]['macro_f1'];pta=rows[-2]['auroc']-rows[-1]['auroc']
    rows.append(dict(source=S,training='difference (itself minus partner)',n_train=cells[0][2],test_rows=rows[-1]['test_rows'],macro_f1=round(pt1,4),auroc=round(pta,4),f1_lo=round(float(np.percentile(df1,2.5)),4),f1_hi=round(float(np.percentile(df1,97.5)),4),auc_lo=round(float(np.percentile(da,2.5)),4),auc_hi=round(float(np.percentile(da,97.5)),4)));print(rows[-1],flush=True)
pd.DataFrame(rows).to_csv(OUT,index=False)
