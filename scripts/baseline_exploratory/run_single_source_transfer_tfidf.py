# Purpose : Baseline trained on one source and tested on another (all nine pairs), with equal-size and balanced controls.
# Inputs  : <build dir> <out dir>.
# Produces: results/baseline_exploratory/single_source_transfer/*. Tables S3 and S4, Figure S2.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Post-registration EXPLORATORY analysis, version 2: single-source -> single-source transfer, TF-IDF + logistic regression (CPU only).
Pairs, splits, features, C grid and bootstrap are exactly those of run_single_source_matrix.py (v1); v2 adds, per pair:
  1. AUROC (threshold-free) with 95% bootstrap CI, predicted-positive share, and an ORACLE best-threshold macro-F1 (uses test labels; upper bound only, never a result).
  2. Equal-size control: the training source is randomly subsampled to the smallest training size of any source (5 seeds, mean and sd of macro-F1 and AUROC).
  3. Equal-size AND balanced control: equal numbers of positive and negative training rows (5 seeds).
  4. Predictions saved per pair (own sequential index within the test part, label, score, prediction). No text, no row ids, no hashes.
  5. Cross-check: for each target, agreement between the models of the different training sources (explains identical confusion cells if any).
Outputs: <out>/single_source_matrix_v2_results.json, <out>/predictions/<S>__<T>.csv, <out>/single_source_matrix_v2_summary.csv. Resumable.
Usage: python3 -I run_single_source_transfer_tfidf.py <build dir> <out dir>"""
import sys,os,json,time,zlib,numpy as np,pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score,roc_auc_score,precision_recall_fscore_support,confusion_matrix
B,OUT=sys.argv[1],sys.argv[2]; os.makedirs(f'{OUT}/predictions',exist_ok=True)
df=pd.read_csv(f'{B}/clean_sources_INTERNAL_not_for_release.csv',encoding='utf-8-sig'); df['text']=df.text.astype(str)
sp=pd.read_csv(f'{B}/split_lists.csv'); df['k']=list(zip(df.source,df.row_id.astype(str))); idx={k:i for i,k in enumerate(df.k)}
def rows(f,p,src=None):
    s=sp[(sp.fold_test_source==f)&(sp.part==p)]
    if src is not None: s=s[s.source==src]
    return df.iloc[[idx[(a,str(b))] for a,b in zip(s.source,s.row_id)]]
LOSO=['AraDepSu','DCAT10','AMG']; PAIRS=[(S,T) for S in LOSO for T in [t for t in LOSO if t!=S]+['Alhuri']]
fold=lambda S,T: T if T!='Alhuri' else [x for x in LOSO if x!=S][0]
def parts(S,T):
    f=fold(S,T); tr,va=rows(f,'train',S),rows(f,'validation',S)
    te=rows(f,'test_unseen_source') if T!='Alhuri' else rows(f,'extra_test_Alhuri')
    if T!='Alhuri': assert set(te.source)=={T},(S,T)
    assert not (set(tr.k)&set(te.k)),(S,T); assert not (set(va.k)&set(te.k)),(S,T)
    te=te.assign(_o=te.row_id.astype(str)).sort_values(['source','_o']).drop(columns='_o')   # fixed row order, so predictions of different models are comparable
    return tr,va,te
M=min(len(parts(S,T)[0]) for S,T in PAIRS)                       # equal-size target (smallest training size)
NB=min(int(parts(S,T)[0].label_A.value_counts().min()) for S,T in PAIRS)   # smallest class count of any training source
def fit(tr,va,te):
    w=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True); c=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=3,sublinear_tf=True,max_features=300000)
    Xt=hstack([w.fit_transform(tr.text),c.fit_transform(tr.text)]).tocsr(); Tx=lambda d:hstack([w.transform(d.text),c.transform(d.text)]).tocsr()
    Xv,Xe=Tx(va),Tx(te); best=None
    for C in [0.1,1,10]:
        m=LogisticRegression(C=C,class_weight='balanced',max_iter=3000).fit(Xt,tr.label_A)
        s=f1_score(va.label_A,m.predict(Xv),average='macro')
        if best is None or s>best[0]: best=(s,C,m)
    s,C,m=best; return float(s),C,m.predict_proba(Xe)[:,1]
def mf1(y,pred): return float(f1_score(y,pred,average='macro'))
def oracle(y,s):
    best=0.0
    for t in np.unique(np.quantile(s,np.linspace(0.01,0.99,197))): best=max(best,mf1(y,(s>=t).astype(int)))
    return best
def boot(y,s,rng):
    n=len(y); f,a=[],[]
    for _ in range(1000):
        i=rng.randint(0,n,n); f.append(mf1(y[i],(s[i]>=.5).astype(int)))
        a.append(roc_auc_score(y[i],s[i]) if 0<y[i].sum()<n else np.nan)
    q=lambda v:[float(np.nanpercentile(v,2.5)),float(np.nanpercentile(v,97.5))]; return q(f),q(a)
path=f'{OUT}/single_source_matrix_v2_results.json'; res=json.load(open(path)) if os.path.exists(path) else {}
res['_design']={'equal_size_rows':int(M),'balanced_rows_per_class':int(NB),'seeds':5,'note':'exploratory, post-registration; oracle_threshold_macro_f1 uses test labels and is an upper bound only'}
for S,T in PAIRS:
    key=f'{S}->{T}'
    if key in res: print('skip',key,flush=True); continue
    t0=time.time(); tr,va,te=parts(S,T); y=te.label_A.values
    vf,C,sc=fit(tr,va,te); pr=(sc>=.5).astype(int); rng=np.random.RandomState(zlib.crc32(key.encode()))
    fci,aci=boot(y,sc,rng); p_,r_,_,_=precision_recall_fscore_support(y,pr,labels=[0,1],zero_division=0)
    r={'n_test':int(len(y)),'n_train':int(len(tr)),'chosen_C':C,'validation_macro_f1':vf,'macro_f1':mf1(y,pr),'macro_f1_ci95':fci,'auroc':float(roc_auc_score(y,sc)),'auroc_ci95':aci,
       'oracle_threshold_macro_f1':oracle(y,sc),'predicted_positive_share':float(pr.mean()),'test_positive_share':float(y.mean()),'train_positive_share':float(tr.label_A.mean()),
       'precision_neg_pos':[float(x) for x in p_],'recall_neg_pos':[float(x) for x in r_],'confusion[[tn,fp],[fn,tp]]':confusion_matrix(y,pr,labels=[0,1]).tolist()}
    pd.DataFrame({'idx':np.arange(len(y)),'y':y,'score':np.round(sc,6),'pred':pr}).to_csv(f'{OUT}/predictions/{S}__{T}.csv',index=False)
    for name,mk in [('equal_size',lambda rs:tr.iloc[rs.choice(len(tr),M,replace=False)]),
                    ('equal_size_balanced',lambda rs:pd.concat([g.iloc[rs.choice(len(g),NB,replace=False)] for _,g in tr.groupby('label_A')]))]:
        fs,as_=[],[]
        for seed in range(1,6):
            rs=np.random.RandomState(1000+seed); sub=mk(rs); _,_,s2=fit(sub,va,te); fs.append(mf1(y,(s2>=.5).astype(int))); as_.append(float(roc_auc_score(y,s2)))
        r[name]={'n_train':int(len(sub)),'macro_f1_mean':float(np.mean(fs)),'macro_f1_sd':float(np.std(fs,ddof=1)),'auroc_mean':float(np.mean(as_)),'auroc_sd':float(np.std(as_,ddof=1))}
    r['seconds']=round(time.time()-t0,1); res[key]=r; json.dump(res,open(path,'w'),indent=1)
    print(key,'F1',round(r['macro_f1'],3),'AUROC',round(r['auroc'],3),'oracleF1',round(r['oracle_threshold_macro_f1'],3),'equalF1',round(r['equal_size']['macro_f1_mean'],3),'balF1',round(r['equal_size_balanced']['macro_f1_mean'],3),r['seconds'],'s',flush=True)
chk={}
for T in LOSO+['Alhuri']:
    ss=[S for S,T2 in PAIRS if T2==T]
    for i in range(len(ss)):
        for j in range(i+1,len(ss)):
            a=pd.read_csv(f'{OUT}/predictions/{ss[i]}__{T}.csv'); b=pd.read_csv(f'{OUT}/predictions/{ss[j]}__{T}.csv')
            if len(a)!=len(b) or not (a.y.values==b.y.values).all(): chk[f'{T}: {ss[i]} vs {ss[j]}']={'note':'test rows differ between the two folds; not comparable'}; continue
            chk[f'{T}: {ss[i]} vs {ss[j]}']={'prediction_agreement':float((a.pred==b.pred).mean()),'both_negative_correct':int(((a.pred==0)&(b.pred==0)&(a.y==0)).sum()),'negative_correct_model1':int(((a.pred==0)&(a.y==0)).sum()),'negative_correct_model2':int(((b.pred==0)&(b.y==0)).sum())}
res['_cross_check_models_same_target']=chk; json.dump(res,open(path,'w'),indent=1)
rowsout=[]
for S,T in PAIRS:
    r=res[f'{S}->{T}']; rowsout.append({'train':S,'test':T,'n_train':r['n_train'],'n_test':r['n_test'],'macro_f1':round(r['macro_f1'],3),'macro_f1_ci95':[round(x,3) for x in r['macro_f1_ci95']],'auroc':round(r['auroc'],3),'auroc_ci95':[round(x,3) for x in r['auroc_ci95']],
      'oracle_threshold_macro_f1':round(r['oracle_threshold_macro_f1'],3),'predicted_pos_share':round(r['predicted_positive_share'],3),'test_pos_share':round(r['test_positive_share'],3),
      'equal_size_macro_f1':f"{r['equal_size']['macro_f1_mean']:.3f}+-{r['equal_size']['macro_f1_sd']:.3f}",'equal_size_auroc':f"{r['equal_size']['auroc_mean']:.3f}+-{r['equal_size']['auroc_sd']:.3f}",
      'balanced_macro_f1':f"{r['equal_size_balanced']['macro_f1_mean']:.3f}+-{r['equal_size_balanced']['macro_f1_sd']:.3f}",'balanced_auroc':f"{r['equal_size_balanced']['auroc_mean']:.3f}+-{r['equal_size_balanced']['auroc_sd']:.3f}"})
pd.DataFrame(rowsout).to_csv(f'{OUT}/single_source_matrix_v2_summary.csv',index=False); print('done v2; equal-size rows =',M); print(json.dumps(chk,indent=1))
