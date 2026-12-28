# Purpose : Baseline with the suicidal-ideation class set aside (label B) and the three-class AraDepSu analysis; also the prediction cache of the baseline.
# Inputs  : Private cleaned file and split list (paths at the top).
# Produces: results/registered_run_analyses/baseline_three_class_and_ideation_excluded.json. Section 3.2 / Table S21 (baseline).
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Re-run of the TF-IDF + logistic-regression baseline: (1) prediction cache for the LLM analysis (label_A, registered recipe);
(2) label-B sensitivity (suicidal-ideation texts set aside, train and test); (3) three-class AraDepSu on its in-source reference part.
Usage: python3 -I baseline_three_class_and_ideation_excluded.py <private cleaned file> <split_lists.csv>. Writes lr_cache.json, secondary_results.json. No text is written."""
import pandas as pd,numpy as np,json,sys
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from scipy.sparse import hstack
sp=pd.read_csv(sys.argv[2] if len(sys.argv)>2 else 'split_lists.csv',dtype={'row_id':str}); cl=pd.read_csv(sys.argv[1] if len(sys.argv)>1 else 'clean_sources_INTERNAL_not_for_release.csv',encoding='utf-8-sig',dtype={'row_id':str}); cl['text']=cl.text.astype(str)
idx={(s,str(r)):i for i,(s,r) in enumerate(zip(cl.source,cl.row_id))}
def part(f,p):
    s=sp[(sp.fold_test_source==f)&(sp.part==p)]; return cl.iloc[[idx[(a,str(b))] for a,b in zip(s.source,s.row_id)]]
def boot(y,p,fn=lambda a,b:f1_score(a,b,average='macro')):
    rng=np.random.RandomState(20260101); n=len(y); v=[fn(y[i],p[i]) for i in (rng.randint(0,n,n) for _ in range(1000))]
    lo,hi=np.percentile(v,[2.5,97.5]); return [round(fn(y,p),4),round(float(lo),4),round(float(hi),4)]
def fit(P,lab,Cs=[0.1,1,10],train=None):
    tr=P['train'] if train is None else train
    w=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True); c=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=3,max_features=300000,sublinear_tf=True)
    Xtr=hstack([w.fit_transform(tr.text),c.fit_transform(tr.text)]).tocsr(); T=lambda d:hstack([w.transform(d.text),c.transform(d.text)]).tocsr()
    return Xtr,T
cache={}; res={'labelB':{},'threeclass':{}}
for f in ['AraDepSu','DCAT10','AMG']:
    P={p:part(f,p) for p in ['train','validation','in_source_reference','test_unseen_source','extra_test_Alhuri']}
    # (1) label_A cache
    Xtr,T=fit(P,'label_A'); X={p:T(d) for p,d in P.items()}; best=None
    for C in [0.1,1,10]:
        m=LogisticRegression(C=C,class_weight='balanced',max_iter=2000).fit(Xtr,P['train'].label_A); v=f1_score(P['validation'].label_A,m.predict(X['validation']),average='macro')
        if best is None or v>best[0]: best=(v,C,m)
    m=best[2]; cache[f]={p:[[s,r,int(q)] for s,r,q in zip(P[p].source,P[p].row_id,m.predict(X[p]))] for p in ['test_unseen_source','extra_test_Alhuri']}
    print('cache',f,best[1],flush=True)
    # (2) label B
    tr=P['train'][P['train'].label_B.notna()]; Xb,Tb=fit(P,'label_B',train=tr); XB={p:Tb(d[d.label_B.notna()]) for p,d in P.items() if p!='train'}; bb=None
    vd=P['validation'][P['validation'].label_B.notna()]
    for C in [0.1,1,10]:
        m=LogisticRegression(C=C,class_weight='balanced',max_iter=2000).fit(Xb,tr.label_B.astype(int)); v=f1_score(vd.label_B.astype(int),m.predict(XB['validation']),average='macro')
        if bb is None or v>bb[0]: bb=(v,C,m)
    m=bb[2]; res['labelB'][f]={'C':bb[1]}
    for p in ['test_unseen_source','extra_test_Alhuri']:
        d=P[p][P[p].label_B.notna()]; y=d.label_B.astype(int).values; res['labelB'][f][p]={'n':len(y),'f1_ci':boot(y,m.predict(XB[p]))}
    print('B',f,res['labelB'][f],flush=True)
    # (3) three-class on AraDepSu in-source reference (non-AraDepSu folds), AraDepSu train only
    if f!='AraDepSu':
        a_tr=P['train'][P['train'].source=='AraDepSu']; ref=P['in_source_reference'][P['in_source_reference'].source=='AraDepSu']; va=P['validation'][P['validation'].source=='AraDepSu']
        Xa,Ta=fit(P,'x',train=a_tr); out={}
        for name,col,mk in [('three_class','label_3class',lambda d:d.label_3class.values),('two_class','label_A',lambda d:d.label_A.values)]:
            bt=None
            for C in [0.1,1,10]:
                m=LogisticRegression(C=C,class_weight='balanced',max_iter=2000).fit(Xa,mk(a_tr)); v=f1_score(mk(va),m.predict(Ta(va)),average='macro')
                if bt is None or v>bt[0]: bt=(v,C,m)
            pr=bt[2].predict(Ta(ref)); y=mk(ref); out[name]={'C':bt[1],'n':len(y),'f1_ci':boot(y,pr)}
            if name=='three_class': out[name]['per_class']={c:round(f1_score(y==c,pr==c),3) for c in np.unique(y)}
        # two-class with SI set aside
        keep=ref.label_B.notna().values; trb=a_tr[a_tr.label_B.notna()]; Xt,Tt=fit(P,'x',train=trb); bt=None; vb=va[va.label_B.notna()]
        for C in [0.1,1,10]:
            m=LogisticRegression(C=C,class_weight='balanced',max_iter=2000).fit(Xt,trb.label_B.astype(int)); v=f1_score(vb.label_B.astype(int),m.predict(Tt(vb)),average='macro')
            if bt is None or v>bt[0]: bt=(v,C,m)
        rb=ref[keep]; out['two_class_SI_set_aside']={'C':bt[1],'n':len(rb),'f1_ci':boot(rb.label_B.astype(int).values,bt[2].predict(Tt(rb)))}
        res['threeclass'][f]=out; print('3c',f,out,flush=True)
json.dump(cache,open('lr_cache.json','w')); json.dump(res,open('secondary_results.json','w'),indent=1); print('done')
