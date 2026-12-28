# Purpose : Similarity audit with character 5-gram TF-IDF: counts, re-scored macro-F1 without flagged texts, detector control.
# Inputs  : --clean, --splits, --preds, --out (private cleaned file stays private).
# Produces: results/leakage_audit/similarity_counts.csv, sensitivity_table.csv, gap_after_dropping.csv, control_table.csv. Table S1, Figure S1.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Leakage audit for the leave-one-source-out study (CPU only; Colab or local).
Never prints or saves any text. Outputs hold only own row indices, numbers and counts.

Inputs
  --clean   clean_sources_INTERNAL_not_for_release.csv (columns: source,row_id,text,label_A ...)  [stays private]
  --splits  split_lists.csv (fold_test_source,part,source,row_id)
  --preds   folder with the released prediction files (TFIDF_LR__original__<fold>.json, <model>__original__<fold>__seed<k>.json)
  --out     output folder
Steps (run all with --steps all, or e.g. --steps sim sens control surface)
  sim      nearest-neighbour character 5-gram TF-IDF cosine of every evaluation text against the fold's TRAIN part
           (parts: test_unseen_source, in_source_reference, extra_test_Alhuri) -> max_sim_<fold>_<part>.csv (own index, max similarity, length) and counts at thresholds
  sens     re-score the saved predictions after dropping evaluation texts with max similarity >= threshold -> sensitivity_table.csv
  control  positive control: perturbed copies of random training texts must be found by the same detector -> control_table.csv
  surface  non-text artifact check: length/punctuation/emoji features predicting the label, within and across sources -> surface_table.csv
  counts   retweet / link / mention / hashtag shares per source and label -> template_counts.csv
"""
import argparse,glob,json,os,re,unicodedata as U,sys,random
import numpy as np,pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
ap=argparse.ArgumentParser()
ap.add_argument('--clean',required=True);ap.add_argument('--splits',required=True);ap.add_argument('--preds',required=True);ap.add_argument('--out',required=True)
ap.add_argument('--steps',nargs='+',default=['all']);ap.add_argument('--thresholds',nargs='+',type=float,default=[0.95,0.90,0.80,0.70])
ap.add_argument('--chunk',type=int,default=1500);ap.add_argument('--smoke',action='store_true',help='use 300 texts per part to test the pipeline')
a=ap.parse_args(); os.makedirs(a.out,exist_ok=True)
S=set(a.steps); ALL='all' in S
FOLDS=['AraDepSu','DCAT10','AMG']; PARTS=['test_unseen_source','in_source_reference','extra_test_Alhuri']
TASH=re.compile('[\u064B-\u0670\u06D6-\u06ED\u0640]')
def n(s):
    s=U.normalize('NFKC',str(s).replace('_x000D_','\r').replace('\\n','\n')); s=TASH.sub('',s); s=re.sub('[\u0623\u0625\u0622\u0671]','\u0627',s).replace('\u0649','\u064a'); return re.sub(r'\s+',' ',s).strip()
def simtext(s):  # text used for similarity: no links, mentions, hashtag marks, digits/latin/emoji; repeated letters collapsed
    s=re.sub(r'https?://\S+|@\w+|#','',n(s)); s=re.sub(r'[^\u0621-\u064A ]',' ',s); s=re.sub(r'(.)\1+',r'\1',s); return re.sub(r'\s+',' ',s).strip()
df=pd.read_csv(a.clean,encoding='utf-8-sig'); df['text']=df.text.astype(str); df['row_id']=df.row_id.astype(str)
sp=pd.read_csv(a.splits); sp['row_id']=sp.row_id.astype(str)
df['st']=df.text.map(simtext); df['len']=df.st.str.len(); idx=df.set_index(['source','row_id'])
def part(fold,p):
    s=sp[(sp.fold_test_source==fold)&(sp.part==p)]
    d=idx.loc[list(zip(s.source,s.row_id))].reset_index()
    return d.sample(min(300,len(d)),random_state=1) if a.smoke else d
def maxsim(train_txt,eval_txt):
    v=TfidfVectorizer(analyzer='char_wb',ngram_range=(5,5),sublinear_tf=True,min_df=1,dtype=np.float32)
    Xt=v.fit_transform(train_txt); Xe=v.transform(eval_txt); XtT=Xt.T.tocsr(); out=np.zeros(Xe.shape[0],np.float32); nn=np.zeros(Xe.shape[0],np.int64)
    for i in range(0,Xe.shape[0],a.chunk):
        M=(Xe[i:i+a.chunk]@XtT).tocsr()
        for r in range(M.shape[0]):
            row=M.getrow(r)
            if row.nnz: j=row.data.argmax(); out[i+r]=row.data[j]; nn[i+r]=row.indices[j]
    return out,nn
# ---------------- sim
def run_sim():
    rows=[]
    for f in FOLDS:
        tr=part(f,'train')
        for p in PARTS:
            ev=part(f,p); ms,nn=maxsim(tr.st.tolist(),ev.st.tolist())
            pd.DataFrame({'source':ev.source,'row_id':ev.row_id,'max_sim':ms.round(4),'len':ev.len,'nn_train_source':tr.source.values[nn]}).to_csv(f'{a.out}/max_sim_{f}_{p}.csv',index=False)
            for src,g in pd.DataFrame({'s':ev.source.values,'m':ms,'l':ev.len.values}).groupby('s'):
                r={'fold':f,'part':p,'source':src,'n':len(g),'n_len_ge20':int((g.l>=20).sum())}
                for t in a.thresholds: r[f'n_ge_{t:.2f}']=int((g.m>=t).sum()); r[f'n_ge_{t:.2f}_len_ge20']=int(((g.m>=t)&(g.l>=20)).sum())
                rows.append(r); print('sim',f,p,src,len(g),flush=True)
    pd.DataFrame(rows).to_csv(f'{a.out}/similarity_counts.csv',index=False)
# ---------------- sens
def mf1(y,p): return f1_score(y,p,average='macro')
def load(f,part_):
    d=json.load(open(f))[part_]; return d['rows'] if isinstance(d,dict) else d
def run_sens():
    rng_seed=20260101; res=[]
    for f in FOLDS:
        ms={p:pd.read_csv(f'{a.out}/max_sim_{f}_{p}.csv',dtype={'source':str,'row_id':str}) for p in PARTS}
        for m in ['TFIDF_LR','aubmindlab_bert-base-arabertv02','UBC-NLP_MARBERT','CAMeL-Lab_bert-base-arabic-camelbert-mix']:
            fs=[f'{a.preds}/TFIDF_LR__original__{f}.json'] if m=='TFIDF_LR' else sorted(glob.glob(f'{a.preds}/{m}__original__{f}__seed*.json'))
            if not fs: continue
            for p in PARTS:
                R=[load(x,p) for x in fs]; key=[(r[0],str(r[1])) for r in R[0]]
                y=np.array([r[2] for r in R[0]]); pr=(np.mean([[r[3] for r in X] for X in R],0)>=0.5).astype(int)
                sim=ms[p].set_index(['source','row_id']).max_sim; sim=sim.reindex([(k[0],k[1]) for k in key]); assert sim.notna().all(),('unmatched rows',f,p,int(sim.isna().sum())); sim=sim.values
                for t in a.thresholds:
                    keep=sim<t; rs=np.random.RandomState(rng_seed); N=len(y); d=[]
                    for _ in range(1000):
                        b=rs.randint(0,N,N); k=keep[b]; d.append(mf1(y[b][k],pr[b][k])-mf1(y[b],pr[b]))
                    res.append({'fold':f,'model':m,'part':p,'threshold':t,'n_all':N,'n_dropped':int((~keep).sum()),'f1_all':round(mf1(y,pr),4),'f1_kept':round(mf1(y[keep],pr[keep]),4),
                                'change':round(mf1(y[keep],pr[keep])-mf1(y,pr),4),'ci95_low':round(np.percentile(d,2.5),4),'ci95_high':round(np.percentile(d,97.5),4)})
            print('sens',f,m,flush=True)
    t=pd.DataFrame(res); t.to_csv(f'{a.out}/sensitivity_table.csv',index=False)
    g=t[t.part.isin(['test_unseen_source','in_source_reference'])].pivot_table(index=['fold','model','threshold'],columns='part',values='f1_kept').reset_index()
    g['gap_after_dropping']=(g.in_source_reference-g.test_unseen_source).round(4); g.to_csv(f'{a.out}/gap_after_dropping.csv',index=False)
# ---------------- control (positive control for the detector)
def perturb(s,kind,rs):
    w=s.split()
    if kind=='drop_word' and len(w)>3: del w[rs.randint(len(w))]
    elif kind=='swap_adjacent' and len(w)>3: i=rs.randint(len(w)-1); w[i],w[i+1]=w[i+1],w[i]
    elif kind=='add_words': w=w+['\u0647\u0647\u0647','\u062c\u062f\u0627']
    elif kind=='drop_two_words' and len(w)>5:
        for _ in range(2): del w[rs.randint(len(w))]
    return ' '.join(w)
def run_control():
    rs=np.random.RandomState(20260101); rows=[]
    for f in FOLDS:
        tr=part(f,'train'); tr=tr[tr.len>=20].reset_index(drop=True); base=tr.sample(min(500,len(tr)),random_state=2)
        for kind in ['exact','drop_word','swap_adjacent','add_words','drop_two_words']:
            pert=[perturb(s,kind,rs) if kind!='exact' else s for s in base.st]
            ms=maxsim(tr.st.tolist(),pert)[0]
            r={'fold':f,'perturbation':kind,'n':len(pert)}
            for t in a.thresholds: r[f'detected_at_{t:.2f}']=round(float((ms>=t).mean()),3)
            rows.append(r); print('control',f,kind,flush=True)
        # negative control: unrelated pairs (texts from the unseen source vs train, already in sim step) are reported there
    pd.DataFrame(rows).to_csv(f'{a.out}/control_table.csv',index=False)
# ---------------- surface artefacts
def feats(t):
    t=str(t); return [len(t),len(t.split()),t.count('!'),t.count('?'),t.count('.'),t.count('\u060c')+t.count(','),sum(ord(c)>0x1F000 for c in t),sum(c.isdigit() for c in t),int('http' in t),t.count('@'),t.count('#'),sum(c.isascii() and c.isalpha() for c in t)]
def run_surface():
    X=np.array([feats(t) for t in df.text]); X=np.log1p(X); y=df.label_A.values; src=df.source.values; rows=[]
    for s in FOLDS+['Alhuri']:
        k=src==s; m=LogisticRegression(max_iter=2000,class_weight='balanced')
        from sklearn.model_selection import cross_val_predict
        pr=cross_val_predict(m,X[k],y[k],cv=5); rows.append({'setting':'within source (5-fold CV)','source':s,'macro_f1':round(mf1(y[k],pr),4)})
    for s in FOLDS:
        tr=(src!=s)&(src!='Alhuri'); te=src==s; m=LogisticRegression(max_iter=2000,class_weight='balanced').fit(X[tr],y[tr]); rows.append({'setting':'trained on the other two sources','source':s,'macro_f1':round(mf1(y[te],m.predict(X[te])),4)})
    pd.DataFrame(rows).to_csv(f'{a.out}/surface_table.csv',index=False)
def run_counts():
    d=df.copy(); d['rt']=d.text.str.match(r'^\s*RT\b'); d['url']=d.text.str.contains('http'); d['mention']=d.text.str.contains('@'); d['hashtag']=d.text.str.contains('#'); d['short']=d.len<20
    d.groupby(['source','label_A'])[['rt','url','mention','hashtag','short']].mean().round(4).reset_index().to_csv(f'{a.out}/template_counts.csv',index=False)
if ALL or 'sim' in S: run_sim()
if ALL or 'sens' in S: run_sens()
if ALL or 'control' in S: run_control()
if ALL or 'surface' in S: run_surface()
if ALL or 'counts' in S: run_counts()
print('done; the CSV files in',a.out,'that do NOT start with max_sim_ are the aggregate results (max_sim_* files hold per-text numbers and are not released)')
