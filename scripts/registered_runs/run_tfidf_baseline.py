# Purpose : Fits the TF-IDF + logistic-regression baseline on each fold and stores its predictions.
# Inputs  : <build dir> holding the private cleaned file and the split list.
# Produces: Baseline predictions of the registered runs (results/registered_runs/predictions/TFIDF_LR__*).
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""E1 (in-source reference) and E2 (leave-one-source-out) with the TF-IDF + logistic regression baseline. Usage: python3 -I run_tfidf_baseline.py <build dir>
C chosen on validation part (macro-F1) from {0.1,1,10}; bootstrap 1000 resamples for 95% CI."""
import sys,json,numpy as np,pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score,precision_recall_fscore_support,confusion_matrix
B=sys.argv[1]; rng=np.random.RandomState(20260101)
df=pd.read_csv(f'{B}/clean_sources_INTERNAL_not_for_release.csv',encoding='utf-8-sig'); df['text']=df.text.astype(str)
sp=pd.read_csv(f'{B}/split_lists.csv'); key=lambda s,r:(s,str(r)); df['k']=list(zip(df.source,df.row_id.astype(str)))
idx={k:i for i,k in enumerate(df.k)}
def part(f,p):
    s=sp[(sp.fold_test_source==f)&(sp.part==p)]; return df.iloc[[idx[(a,str(b))] for a,b in zip(s.source,s.row_id)]]
def ci(y,p):
    n=len(y); v=[f1_score(y[i],p[i],average='macro') for i in (rng.randint(0,n,n) for _ in range(1000))]; return [float(np.percentile(v,2.5)),float(np.percentile(v,97.5))]
def ev(y,p):
    pr,rc,_,_=precision_recall_fscore_support(y,p,labels=[0,1],zero_division=0)
    return {'n':int(len(y)),'macro_f1':float(f1_score(y,p,average='macro')),'ci95':ci(y,p),'precision_neg_pos':[float(x) for x in pr],'recall_neg_pos':[float(x) for x in rc],'confusion[[tn,fp],[fn,tp]]':confusion_matrix(y,p,labels=[0,1]).tolist()}
res={}
for f in ['AraDepSu','DCAT10','AMG']:
    tr,va=part(f,'train'),part(f,'validation')
    w=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True); c=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=3,sublinear_tf=True,max_features=300000)
    Xt=hstack([w.fit_transform(tr.text),c.fit_transform(tr.text)]).tocsr(); T=lambda d:hstack([w.transform(d.text),c.transform(d.text)]).tocsr()
    best=None
    for C in [0.1,1,10]:
        m=LogisticRegression(C=C,class_weight='balanced',max_iter=3000).fit(Xt,tr.label_A)
        s=f1_score(va.label_A,m.predict(T(va)),average='macro')
        if best is None or s>best[0]: best=(s,C,m)
    s,C,m=best; res[f]={'chosen_C':C,'validation_macro_f1':float(s)}
    for name,d in [('E1_in_source_reference',part(f,'in_source_reference')),('E2_unseen_source',part(f,'test_unseen_source')),('E2_extra_Alhuri',part(f,'extra_test_Alhuri'))]:
        res[f][name]=ev(d.label_A.values,m.predict(T(d))); print(f,name,round(res[f][name]['macro_f1'],3),[round(x,3) for x in res[f][name]['ci95']],flush=True)
json.dump(res,open(f'{B}/baseline_E1_E2_results.json','w'),indent=1)
