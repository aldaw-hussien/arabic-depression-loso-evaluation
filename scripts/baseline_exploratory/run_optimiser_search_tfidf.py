# Purpose : Random search over the features and regularisation of the baseline (in-source and across-source selection).
# Inputs  : <build dir> <out dir>.
# Produces: results/baseline_exploratory/optimiser_search/fold_*.json. Tables S12 and S13.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Post-registration EXPLORATORY analysis: does an optimiser that chooses the features and C of the TF-IDF + logistic-regression baseline narrow the gap on an unseen source? (CPU only)
Per fold (unseen source U, the other two sources S1, S2 are the training sources):
  registered   : the registered baseline (fixed features, C chosen on the validation part).
  in-source    : a random search of N_CFG settings, the best by macro-F1 on the validation part (the part that pools S1 and S2).
  across-source: the same search, each setting scored by training on the train rows of one training source and testing on the train rows of the other, both directions (mean macro-F1); the best is refitted on the whole train part.
  The unseen source and Alhuri are scored once per variant after the choice; they never enter a choice.
Usage: python3 -I run_optimiser_search_tfidf.py <build dir> <out dir>   Resumable (one json per fold)."""
import sys,os,json,time,numpy as np,pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score,roc_auc_score
B,OUT=sys.argv[1],sys.argv[2]; os.makedirs(OUT,exist_ok=True)
N_CFG=int(os.environ.get('N_CFG','10')); SEED=20260101
df=pd.read_csv(f'{B}/clean_sources_INTERNAL_not_for_release.csv',encoding='utf-8-sig'); df['text']=df.text.astype(str)
sp=pd.read_csv(f'{B}/split_lists.csv'); df['k']=list(zip(df.source,df.row_id.astype(str))); idx={k:i for i,k in enumerate(df.k)}
def part(f,p):
    s=sp[(sp.fold_test_source==f)&(sp.part==p)]; return df.iloc[[idx[(a,str(b))] for a,b in zip(s.source,s.row_id)]]
DEFAULT=dict(w_ng=(1,2),w_df=2,c_ng=(2,5),c_df=3,c_max=300000,C=None)   # C of the registered baseline is chosen on validation from {0.1,1,10}
rng=np.random.RandomState(SEED)
SPACE=dict(w_ng=[(1,1),(1,2),(1,3)],w_df=[1,2,5],c_ng=[None,(2,4),(2,5),(3,6)],c_df=[2,3,5],c_max=[100000,300000],C=[0.03,0.1,0.3,1,3,10])
def sample():
    return {k:v[rng.randint(len(v))] for k,v in SPACE.items()}
CFGS=[sample() for _ in range(N_CFG)]
def feats(cfg,tr_text,others):
    w=TfidfVectorizer(ngram_range=cfg['w_ng'],min_df=cfg['w_df'],sublinear_tf=True); Xs=[w.fit_transform(tr_text)]; fs=[w]
    if cfg['c_ng'] is not None:
        c=TfidfVectorizer(analyzer='char_wb',ngram_range=cfg['c_ng'],min_df=cfg['c_df'],sublinear_tf=True,max_features=cfg['c_max']); Xs[0]=hstack([Xs[0],c.fit_transform(tr_text)]).tocsr(); fs.append(c)
    T=lambda t:(hstack([v.transform(t) for v in fs]).tocsr() if len(fs)>1 else fs[0].transform(t))
    return Xs[0],T
def fit_eval(cfg,C,tr,evals):
    X,T=feats(cfg,tr.text,None); m=LogisticRegression(C=C,class_weight='balanced',max_iter=3000).fit(X,tr.label_A)
    out=[]
    for d in evals:
        Z=T(d.text); out.append((f1_score(d.label_A,m.predict(Z),average='macro'),roc_auc_score(d.label_A,m.decision_function(Z)),m.predict(Z)))
    return out
def boot(y,p,q,n=1000):  # 95% CI of macro-F1 of p, and of p minus q on identical texts
    r=np.random.RandomState(SEED); N=len(y); a=[];b=[]
    for _ in range(n):
        i=r.randint(0,N,N); fp=f1_score(y[i],p[i],average='macro'); a.append(fp); b.append(fp-f1_score(y[i],q[i],average='macro'))
    return [float(np.percentile(a,2.5)),float(np.percentile(a,97.5))],[float(np.percentile(b,2.5)),float(np.percentile(b,97.5))]
for f in ['AraDepSu','DCAT10','AMG']:
    fn=f'{OUT}/fold_{f}.json'
    if os.path.exists(fn): print('skip',f); continue
    t0=time.time(); tr,va=part(f,'train'),part(f,'validation'); ref,un,al=part(f,'in_source_reference'),part(f,'test_unseen_source'),part(f,'extra_test_Alhuri')
    srcs=sorted(set(tr.source)); assert len(srcs)==2 and f not in srcs
    assert not (set(tr.k)&set(un.k)) and not (set(va.k)&set(un.k))
    evals=[va,ref,un,al]; res={'fold':f,'configs':[{k:(list(v) if isinstance(v,tuple) else v) for k,v in c.items()} for c in CFGS]}
    # registered baseline
    best=None
    for C in [0.1,1,10]:
        r=fit_eval(DEFAULT,C,tr,[va]); 
        if best is None or r[0][0]>best[0]: best=(r[0][0],C)
    reg=fit_eval(DEFAULT,best[1],tr,evals); res['registered']={'C':best[1],'val':reg[0][0],'ref':reg[1][0],'unseen':reg[2][0],'alhuri':reg[3][0],'unseen_auroc':reg[2][1],'ref_auc':reg[1][1],'alhuri_auroc':reg[3][1]}; pred_reg=reg[2][2]
    print(f,'registered',res['registered'],round(time.time()-t0),flush=True)
    # in-source search: score on validation
    ins=[]
    for i,c in enumerate(CFGS):
        ins.append(fit_eval(c,c['C'],tr,[va])[0][0]); print(f,'in-source cfg',i,round(ins[-1],4),round(time.time()-t0),flush=True)
    # across-source search
    acr=[]
    a,b=[tr[tr.source==s] for s in srcs]
    for i,c in enumerate(CFGS):
        s1=fit_eval(c,c['C'],a,[b])[0][0]; s2=fit_eval(c,c['C'],b,[a])[0][0]; acr.append((s1+s2)/2); print(f,'across-source cfg',i,round(acr[-1],4),round(time.time()-t0),flush=True)
    res['inner_scores']={'in_source_validation':ins,'across_source':acr}
    for name,sc in [('in_source_search',ins),('across_source_search',acr)]:
        j=int(np.argmax(sc)); c=CFGS[j]; r=fit_eval(c,c['C'],tr,evals)
        ci,dci=boot(un.label_A.values,r[2][2],pred_reg)
        res[name]={'chosen_cfg_index':j,'val':r[0][0],'ref':r[1][0],'unseen':r[2][0],'unseen_ci':ci,'diff_vs_registered_unseen':r[2][0]-res['registered']['unseen'],'diff_ci':dci,'alhuri':r[3][0],'unseen_auroc':r[2][1],'ref_auc':r[1][1],'alhuri_auroc':r[3][1]}
        print(f,name,res[name],flush=True)
    res['seconds']=round(time.time()-t0); json.dump(res,open(fn,'w'),indent=1)
print('done')
