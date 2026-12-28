# Purpose : Pooled versus single-source training with paired bootstrap, full and equal size.
# Inputs  : <build dir> <out dir>.
# Produces: results/baseline_exploratory/pooled_vs_single_source_paired/*. Tables S5 and S6.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Post-registration EXPLORATORY analysis, part 3: pooled versus single-source training, with paired bootstrap (TF-IDF + logistic regression, CPU only).
Models (same features, C grid on the training source's validation rows, as in run_single_source_matrix*.py):
  single(S, f): trained on the rows of source S in the registered split list of fold f (f = a LOSO fold other than S);
  pooled(f): trained on the registered training part of fold f (two sources), i.e. the registered baseline.
Each model is also fitted on 5 random subsets of M rows (M = smallest single-source training size) and scored on the same test rows.
Test sets: the unseen source of the fold (rows sorted by source and row id) and, for the first fold of each source, Alhuri.
Outputs (aggregates and per-row scores with own sequential index, no text): <out>/transfer_paired_results.json, <out>/transfer_paired_summary.csv, <out>/scores/*.csv.
Paired bootstrap (1000 resamples of the shared test rows, seed fixed): difference in AUROC between two models on the same texts, full training and equal-size (mean over the 5 draws).
Usage: python3 -I run_pooled_vs_single_source_paired_tfidf.py <build dir> <out dir>"""
import sys,os,json,time,zlib,numpy as np,pandas as pd
from scipy.sparse import hstack
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
B,OUT=sys.argv[1],sys.argv[2]; os.makedirs(f'{OUT}/scores',exist_ok=True)
df=pd.read_csv(f'{B}/clean_sources_INTERNAL_not_for_release.csv',encoding='utf-8-sig'); df['text']=df.text.astype(str)
sp=pd.read_csv(f'{B}/split_lists.csv'); df['k']=list(zip(df.source,df.row_id.astype(str))); idx={k:i for i,k in enumerate(df.k)}
def rows(f,p,src=None,sort=False):
    s=sp[(sp.fold_test_source==f)&(sp.part==p)]
    if src is not None: s=s[s.source==src]
    d=df.iloc[[idx[(a,str(b))] for a,b in zip(s.source,s.row_id)]]
    return d.assign(_o=d.row_id.astype(str)).sort_values(['source','_o']).drop(columns='_o') if sort else d
LOSO=['AraDepSu','DCAT10','AMG']; others=lambda S:[x for x in LOSO if x!=S]; f0=lambda S:others(S)[0]
SPECS=[('single',S,f) for S in LOSO for f in others(S)]+[('pooled',None,f) for f in LOSO]
def train_rows(sp_):
    kind,S,f=sp_
    return (rows(f,'train',S),rows(f,'validation',S)) if kind=='single' else (rows(f,'train'),rows(f,'validation'))
M=min(len(train_rows(s)[0]) for s in SPECS if s[0]=='single')
def tests(sp_):
    kind,S,f=sp_; t={'unseen':rows(f,'test_unseen_source',sort=True)}
    if kind=='pooled' or f==f0(S): t['Alhuri']=rows(f,'extra_test_Alhuri',sort=True)
    return t
def fit(tr,va,te):
    w=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True); c=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=3,sublinear_tf=True,max_features=300000)
    Xt=hstack([w.fit_transform(tr.text),c.fit_transform(tr.text)]).tocsr(); Tx=lambda d:hstack([w.transform(d.text),c.transform(d.text)]).tocsr(); Xv=Tx(va); best=None
    for C in [0.1,1,10]:
        m=LogisticRegression(C=C,class_weight='balanced',max_iter=3000).fit(Xt,tr.label_A); s=f1_score(va.label_A,m.predict(Xv),average='macro')
        if best is None or s>best[0]: best=(s,C,m)
    return best[0],best[1],{k:best[2].predict_proba(Tx(d))[:,1] for k,d in te.items()}
mf1=lambda y,p:float(f1_score(y,p,average='macro'))
def auc(y,s):
    r=rankdata(s); n1=int(y.sum()); n0=len(y)-n1; return float((r[y==1].sum()-n1*(n1+1)/2)/(n1*n0))
def oracle(y,s):
    return max(mf1(y,(s>=t).astype(int)) for t in np.unique(np.quantile(s,np.linspace(0.01,0.99,197))))
path=f'{OUT}/transfer_paired_results.json'; res=json.load(open(path)) if os.path.exists(path) else {}
name=lambda sp_:f"{sp_[0]}__{sp_[1] or 'pool'}__fold_{sp_[2]}"
for sp_ in SPECS:
    nm=name(sp_)
    if all(os.path.exists(f'{OUT}/scores/{nm}__{t}.csv') for t in tests(sp_)): print('skip',nm,flush=True); continue
    t0=time.time(); tr,va=train_rows(sp_); te=tests(sp_); vf,C,sc=fit(tr,va,te); draws={k:[] for k in te}
    for seed in range(1,6):
        rs=np.random.RandomState(1000+seed); sub=tr.iloc[rs.choice(len(tr),M,replace=False)]; _,_,s2=fit(sub,va,te)
        for k in te: draws[k].append(s2[k])
    for k in te:
        d=pd.DataFrame({'idx':np.arange(len(te[k])),'y':te[k].label_A.values,'full':np.round(sc[k],6)})
        for i,x in enumerate(draws[k],1): d[f'eq{i}']=np.round(x,6)
        d.to_csv(f'{OUT}/scores/{nm}__{k}.csv',index=False)
    res[nm]={'validation_macro_f1':float(vf),'chosen_C':C,'n_train':int(len(tr)),'seconds':round(time.time()-t0,1)}; json.dump(res,open(path,'w'),indent=1)
    print(nm,'n_train',len(tr),'C',C,round(time.time()-t0,1),'s',flush=True)
# ---------- analysis
def load(nm,k): return pd.read_csv(f'{OUT}/scores/{nm}__{k}.csv')
targets={T:[(('single',S,T),'unseen') for S in others(T)]+[(('pooled',None,T),'unseen')] for T in LOSO}
targets['Alhuri']=[(('single',S,f0(S)),'Alhuri') for S in LOSO]+[(('pooled',None,f),'Alhuri') for f in LOSO]
label=lambda sp_:(f"{sp_[1]} alone (fold {sp_[2]})" if sp_[0]=='single' else f"pooled (fold {sp_[2]})")
analysis={}; rowsout=[]
for T,ms in targets.items():
    D={name(s):load(name(s),k) for s,k in ms}; ys=[d.y.values for d in D.values()]; assert all((y==ys[0]).all() for y in ys),T; y=ys[0]; n=len(y)
    rng=np.random.RandomState(zlib.crc32(T.encode())); I=[rng.randint(0,n,n) for _ in range(1000)]
    A={nm:{'full':np.array([auc(y[i],d.full.values[i]) for i in I]),'eq':np.mean([[auc(y[i],d[f'eq{j}'].values[i]) for i in I] for j in range(1,6)],axis=0)} for nm,d in D.items()}
    info={}
    for (s,k) in ms:
        nm=name(s); d=D[nm]; pr=(d.full.values>=.5).astype(int); eqa=[auc(y,d[f'eq{j}'].values) for j in range(1,6)]; eqf=[mf1(y,(d[f'eq{j}'].values>=.5).astype(int)) for j in range(1,6)]
        info[nm]={'label':label(s),'macro_f1':mf1(y,pr),'auroc':auc(y,d.full.values),'auroc_ci95':[float(np.percentile(A[nm]['full'],2.5)),float(np.percentile(A[nm]['full'],97.5))],'oracle_threshold_macro_f1':oracle(y,d.full.values),'predicted_positive_share':float(pr.mean()),
                  'equal_size_macro_f1_mean':float(np.mean(eqf)),'equal_size_macro_f1_sd':float(np.std(eqf,ddof=1)),'equal_size_auroc_mean':float(np.mean(eqa)),'equal_size_auroc_sd':float(np.std(eqa,ddof=1)),'equal_size_auroc_ci95':[float(np.percentile(A[nm]['eq'],2.5)),float(np.percentile(A[nm]['eq'],97.5))]}
    comps=[]; names=list(D)
    for a in range(len(names)):
        for b in range(a+1,len(names)):
            na,nb=names[a],names[b]
            if na.startswith('pooled') and nb.startswith('pooled'): continue
            r={}
            for kind in ['full','eq']:
                dd=A[na][kind]-A[nb][kind]; r[kind]={'diff':float(np.mean(A[na][kind])-np.mean(A[nb][kind])),'ci95':[float(np.percentile(dd,2.5)),float(np.percentile(dd,97.5))],'excludes_zero':bool(np.percentile(dd,2.5)>0 or np.percentile(dd,97.5)<0)}
            comps.append({'a':info[na]['label'],'b':info[nb]['label'],'auroc_full':r['full'],'auroc_equal_size':r['eq']})
    analysis[T]={'n_test':int(n),'models':info,'paired_differences':comps}
    for nm,v in info.items(): rowsout.append({'target':T,'model':v['label'],'macro_f1':round(v['macro_f1'],3),'auroc':round(v['auroc'],3),'auroc_ci95':[round(x,3) for x in v['auroc_ci95']],'oracle_f1':round(v['oracle_threshold_macro_f1'],3),'pred_pos_share':round(v['predicted_positive_share'],3),'equal_size_auroc':f"{v['equal_size_auroc_mean']:.3f}+-{v['equal_size_auroc_sd']:.3f}",'equal_size_f1':f"{v['equal_size_macro_f1_mean']:.3f}+-{v['equal_size_macro_f1_sd']:.3f}"})
    print('analysed',T,flush=True)
res['_analysis']=analysis; res['_design']={'equal_size_rows':int(M),'draws':5,'bootstrap':1000,'note':'exploratory, post-registration'}; json.dump(res,open(path,'w'),indent=1)
pd.DataFrame(rowsout).to_csv(f'{OUT}/transfer_paired_summary.csv',index=False)
for T,a in analysis.items():
    print('==',T,'(n=%d)'%a['n_test'])
    for c in a['paired_differences']: print(f"  {c['a']} minus {c['b']}: full {c['auroc_full']['diff']:+.3f} {[round(x,3) for x in c['auroc_full']['ci95']]}  equal-size {c['auroc_equal_size']['diff']:+.3f} {[round(x,3) for x in c['auroc_equal_size']['ci95']]}")
print('done; equal-size rows =',M)
