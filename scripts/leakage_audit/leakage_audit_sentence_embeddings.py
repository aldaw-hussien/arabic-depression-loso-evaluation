# Purpose : Same audit with multilingual sentence embeddings.
# Inputs  : --clean, --splits, --preds, --out.
# Produces: results/leakage_audit/semantic_*.csv. Table S1, Figure S1.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Semantic near-duplicate audit (paraphrase level) for the leave-one-source-out study. CPU is enough.
Never prints or saves text. Embeddings are saved only to the private output folder (do not release them).
Steps: embed all clean texts once with a multilingual sentence encoder, then for each fold find the highest cosine
similarity of every evaluation text (unseen source, in-source reference, Alhuri) to the fold's TRAIN part;
count at thresholds; re-score the saved predictions without the flagged texts (no retraining); positive control.
Usage: python leakage_audit_sentence_embeddings.py --clean <clean csv> --splits split_lists.csv --preds <predictions dir> --out <dir> [--smoke]
Needs: pip install sentence-transformers  (model: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2, Apache-2.0)
"""
import argparse,glob,json,os,re,unicodedata as U
import numpy as np,pandas as pd
from sklearn.metrics import f1_score
ap=argparse.ArgumentParser()
ap.add_argument('--clean',required=True);ap.add_argument('--splits',required=True);ap.add_argument('--preds',required=True);ap.add_argument('--out',required=True)
ap.add_argument('--model',default='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
ap.add_argument('--thresholds',nargs='+',type=float,default=[0.95,0.90,0.85,0.80]);ap.add_argument('--smoke',action='store_true')
ap.add_argument('--backend',default='st',choices=['st','test']);ap.add_argument('--batch',type=int,default=128)
a=ap.parse_args(); os.makedirs(a.out,exist_ok=True)
FOLDS=['AraDepSu','DCAT10','AMG']; PARTS=['test_unseen_source','in_source_reference','extra_test_Alhuri']
TASH=re.compile('[\u064B-\u0670\u06D6-\u06ED\u0640]')
def n(s):
    s=U.normalize('NFKC',str(s).replace('_x000D_','\r').replace('\\n','\n')); s=TASH.sub('',s); s=re.sub('[\u0623\u0625\u0622\u0671]','\u0627',s).replace('\u0649','\u064a'); s=re.sub(r'https?://\S+|@\w+|#',' ',s); return re.sub(r'\s+',' ',s).strip()
df=pd.read_csv(a.clean,encoding='utf-8-sig'); df['text']=df.text.astype(str); df['row_id']=df.row_id.astype(str)
sp=pd.read_csv(a.splits,dtype={'row_id':str}); df['t']=df.text.map(n)
if a.smoke:
    keys=set()
    for f in FOLDS:
        for p in ['train']+PARTS:
            s=sp[(sp.fold_test_source==f)&(sp.part==p)].sample(300,random_state=1); keys|=set(zip(s.source,s.row_id))
    df=df[[k in keys for k in zip(df.source,df.row_id)]].reset_index(drop=True)
pos={k:i for i,k in enumerate(zip(df.source,df.row_id))}
cache=f'{a.out}/embeddings_PRIVATE{"_smoke" if a.smoke else ""}.npy'
def embed(texts):
    if a.backend=='test':  # offline test only: hashed bag of characters, not a semantic model
        from sklearn.feature_extraction.text import HashingVectorizer
        X=HashingVectorizer(analyzer='char_wb',ngram_range=(3,4),n_features=512,norm='l2').transform(texts).toarray().astype(np.float32); return X
    from sentence_transformers import SentenceTransformer
    m=SentenceTransformer(a.model); m.max_seq_length=128
    return m.encode(texts,batch_size=a.batch,show_progress_bar=False,normalize_embeddings=True).astype(np.float32)
if os.path.exists(cache) and np.load(cache).shape[0]==len(df): E=np.load(cache)
else:
    E=embed(df.t.tolist()); np.save(cache,E)
E=E/np.maximum(np.linalg.norm(E,axis=1,keepdims=True),1e-9); print('embedded',E.shape,flush=True)
def idxs(f,p):
    s=sp[(sp.fold_test_source==f)&(sp.part==p)]; return np.array([pos[k] for k in zip(s.source,s.row_id) if k in pos]),[k for k in zip(s.source,s.row_id) if k in pos]
def maxsim(tr,ev,exclude_self=False):
    T=E[tr]; out=np.zeros(len(ev),np.float32)
    for i in range(0,len(ev),2000): out[i:i+2000]=(E[ev[i:i+2000]]@T.T).max(1)
    return out
rows=[];SIM={}
for f in FOLDS:
    tr,_=idxs(f,'train')
    for p in PARTS:
        ev,keys=idxs(f,p); ms=maxsim(tr,ev); SIM[(f,p)]=pd.Series(ms,index=pd.MultiIndex.from_tuples([(s,str(r)) for s,r in keys]))
        pd.DataFrame({'source':[k[0] for k in keys],'row_id':[k[1] for k in keys],'max_cos':ms.round(4)}).to_csv(f'{a.out}/semantic_max_{f}_{p}_PRIVATE.csv',index=False)
        for src in sorted({k[0] for k in keys}):
            m=np.array([k[0]==src for k in keys]); r={'fold':f,'part':p,'source':src,'n':int(m.sum()),'median_max_cos':round(float(np.median(ms[m])),3),'p99_max_cos':round(float(np.percentile(ms[m],99)),3)}
            for t in a.thresholds: r[f'n_ge_{t:.2f}']=int((ms[m]>=t).sum())
            rows.append(r)
    print('sim',f,flush=True)
pd.DataFrame(rows).to_csv(f'{a.out}/semantic_counts.csv',index=False)
def mf1(y,p): return f1_score(y,p,average='macro')
def load(f,part_):
    d=json.load(open(f))[part_]; return d['rows'] if isinstance(d,dict) else d
res=[]
for f in FOLDS:
    for m in ['TFIDF_LR','aubmindlab_bert-base-arabertv02','UBC-NLP_MARBERT','CAMeL-Lab_bert-base-arabic-camelbert-mix']:
        fs=[f'{a.preds}/TFIDF_LR__original__{f}.json'] if m=='TFIDF_LR' else sorted(glob.glob(f'{a.preds}/{m}__original__{f}__seed*.json'))
        if not fs: continue
        for p in PARTS:
            R=[load(x,p) for x in fs]; key=[(r[0],str(r[1])) for r in R[0]]
            y=np.array([r[2] for r in R[0]]); pr=(np.mean([[r[3] for r in X] for X in R],0)>=0.5).astype(int)
            sim=SIM[(f,p)].reindex(key)
            if a.smoke: sim=sim.fillna(0)
            assert sim.notna().all(),('unmatched rows',f,p); sim=sim.values
            for t in a.thresholds:
                keep=sim<t; rs=np.random.RandomState(20260101); N=len(y); d=[]
                for _ in range(1000):
                    b=rs.randint(0,N,N); k=keep[b]; d.append(mf1(y[b][k],pr[b][k])-mf1(y[b],pr[b]))
                res.append({'fold':f,'model':m,'part':p,'threshold':t,'n_all':N,'n_dropped':int((~keep).sum()),'f1_all':round(mf1(y,pr),4),'f1_kept':round(mf1(y[keep],pr[keep]),4),
                            'change':round(mf1(y[keep],pr[keep])-mf1(y,pr),4),'ci95_low':round(np.percentile(d,2.5),4),'ci95_high':round(np.percentile(d,97.5),4)})
        print('sens',f,m,flush=True)
t=pd.DataFrame(res); t.to_csv(f'{a.out}/semantic_sensitivity.csv',index=False)
g=t[t.part.isin(['test_unseen_source','in_source_reference'])].pivot_table(index=['fold','model','threshold'],columns='part',values='f1_kept').reset_index()
g['gap_after_dropping']=(g.in_source_reference-g.test_unseen_source).round(4); g.to_csv(f'{a.out}/semantic_gap_after_dropping.csv',index=False)
# positive control: perturbed copies of training texts, and a negative baseline (random unrelated texts of the same fold)
rs=np.random.RandomState(20260101); rows=[]
def perturb(s,kind):
    w=s.split()
    if kind=='drop_word' and len(w)>3: del w[rs.randint(len(w))]
    elif kind=='swap_adjacent' and len(w)>3: i=rs.randint(len(w)-1); w[i],w[i+1]=w[i+1],w[i]
    elif kind=='add_words': w=w+['\u0647\u0647\u0647','\u062c\u062f\u0627']
    elif kind=='drop_two_words' and len(w)>5:
        for _ in range(2): del w[rs.randint(len(w))]
    return ' '.join(w)
for f in FOLDS:
    tr,_=idxs(f,'train'); base=rs.choice(tr,min(500,len(tr)),replace=False)
    for kind in ['exact','drop_word','swap_adjacent','add_words','drop_two_words']:
        pert=[perturb(df.t[i],kind) if kind!='exact' else df.t[i] for i in base]; P=embed(pert) if kind!='exact' else E[base]
        P=P/np.maximum(np.linalg.norm(P,axis=1,keepdims=True),1e-9); ms=(P@E[tr].T).max(1)
        r={'fold':f,'perturbation':kind,'n':len(base)}
        for t in a.thresholds: r[f'detected_at_{t:.2f}']=round(float((ms>=t).mean()),3)
        rows.append(r)
pd.DataFrame(rows).to_csv(f'{a.out}/semantic_control.csv',index=False)
print('done; semantic_counts.csv, semantic_sensitivity.csv, semantic_gap_after_dropping.csv and semantic_control.csv are the aggregate results (files with PRIVATE in the name hold per-text numbers and are not released)')
