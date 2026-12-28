# Purpose : Random-word control for the baseline (retrained without the listed words and without five random lists).
# Inputs  : <build dir> <list dir> <out dir>.
# Produces: results/random_word_control/tfidf_baseline_random_control_*. Table S10, Figure 7.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Post-registration EXPLORATORY analysis, part 4: random-word control for the TF-IDF + logistic regression baseline (CPU only).
Same design and the same word lists as the encoder control (make_random_word_lists.py; nothing is redrawn): for each fold and each condition
(all50 = first list, clinical, dialect = dialect and function words of the reviewed list) the baseline is retrained
  (a) on unmodified texts, (b) with the listed words removed from training, validation and evaluation texts, (c) with each of the 5 random lists removed.
Removal is the one used for the encoders (maximal Arabic-letter tokens of length >= 2, lower-cased, matched against the list).
C is the value chosen on the validation part for the unmodified texts and is kept fixed for all removals (so the removals differ only in the texts).
Reported per fold and condition: macro-F1 and AUROC on the unseen source, the drop of the listed words and of each random list, and the decision rule fixed for the encoders:
the removal is called specific if its macro-F1 drop is larger than the drop after every one of the 5 random lists (probability 1/6 per cell if exchangeable).
Output: <out>/tfidf_random_control_results.json and <out>/tfidf_random_control_table.csv. Resumable.
Usage: python3 -I run_tfidf_random_control.py <build dir> <lists dir> <out dir>
  <lists dir> holds cue_lists_per_fold.json, cue_lists_v2_clinical.json, cue_lists_v2_dialect_function.json and randctl_lists/random_<cond>_draw<d>.json"""
import sys,os,re,json,time,numpy as np,pandas as pd
from scipy.sparse import hstack
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
B,LD,OUT=sys.argv[1:4]; os.makedirs(OUT,exist_ok=True)
df=pd.read_csv(f'{B}/clean_sources_INTERNAL_not_for_release.csv',encoding='utf-8-sig'); df['text']=df.text.astype(str)
sp=pd.read_csv(f'{B}/split_lists.csv'); df['k']=list(zip(df.source,df.row_id.astype(str))); idx={k:i for i,k in enumerate(df.k)}
TOK=re.compile(r'[ء-ي]{2,}')
def part(f,p):
    s=sp[(sp.fold_test_source==f)&(sp.part==p)]; return df.iloc[[idx[(a,str(b))] for a,b in zip(s.source,s.row_id)]]
first=json.load(open(f'{LD}/cue_lists_per_fold.json')); clin=json.load(open(f'{LD}/cue_lists_v2_clinical.json')); dia=json.load(open(f'{LD}/cue_lists_v2_dialect_function.json'))
ACT={'all50':first,'clinical':clin,'dialect':dia}; FOLDS=['AraDepSu','DCAT10','AMG']; D=5
def remove(d,words):
    cs=set(words); d=d.copy(); d['text']=d.text.map(lambda t:TOK.sub(lambda m:'' if m.group(0).lower() in cs else m.group(0),t)); return d
def auc(y,s):
    r=rankdata(s); n1=int(y.sum()); return float((r[y==1].sum()-n1*(n1+1)/2)/(n1*(len(y)-n1)))
def fit_eval(tr,va,te,C=None):
    w=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True); c=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=3,sublinear_tf=True,max_features=300000)
    Xt=hstack([w.fit_transform(tr.text),c.fit_transform(tr.text)]).tocsr(); Tx=lambda d:hstack([w.transform(d.text),c.transform(d.text)]).tocsr()
    if C is None:
        Xv=Tx(va); best=None
        for Cc in [0.1,1,10]:
            m=LogisticRegression(C=Cc,class_weight='balanced',max_iter=3000).fit(Xt,tr.label_A); s=f1_score(va.label_A,m.predict(Xv),average='macro')
            if best is None or s>best[0]: best=(s,Cc,m)
        C,m=best[1],best[2]
    else: m=LogisticRegression(C=C,class_weight='balanced',max_iter=3000).fit(Xt,tr.label_A)
    sc=m.predict_proba(Tx(te))[:,1]; y=te.label_A.values; return C,float(f1_score(y,(sc>=.5).astype(int),average='macro')),auc(y,sc)
path=f'{OUT}/tfidf_random_control_results.json'; R=json.load(open(path)) if os.path.exists(path) else {}
for f in FOLDS:
    tr,va,te=part(f,'train'),part(f,'validation'),part(f,'test_unseen_source'); t0=time.time()
    if f'{f}|none' not in R:
        C,F,A=fit_eval(tr,va,te); R[f'{f}|none']={'C':C,'macro_f1':F,'auroc':A}; json.dump(R,open(path,'w'),indent=1); print(f,'unmodified',round(F,3),round(A,3),'C',C,flush=True)
    C=R[f'{f}|none']['C']
    for cond in ACT:
        for tag,words in [('listed',ACT[cond][f])]+[(f'draw{d}',json.load(open(f'{LD}/randctl_lists/random_{cond}_draw{d}.json'))[f]) for d in range(1,D+1)]:
            key=f'{f}|{cond}|{tag}'
            if key in R: continue
            _,F,A=fit_eval(remove(tr,words),remove(va,words),remove(te,words),C=C); R[key]={'n_words':len(words),'macro_f1':F,'auroc':A}; json.dump(R,open(path,'w'),indent=1)
            print(key,round(F,3),round(A,3),round(time.time()-t0),'s',flush=True)
rows=[]
for f in FOLDS:
    b=R[f'{f}|none']
    for cond in ACT:
        L=R[f'{f}|{cond}|listed']; rd=[R[f'{f}|{cond}|draw{d}'] for d in range(1,D+1)]
        dl=b['macro_f1']-L['macro_f1']; dr=[b['macro_f1']-x['macro_f1'] for x in rd]; al=b['auroc']-L['auroc']; ar=[b['auroc']-x['auroc'] for x in rd]
        rows.append({'fold_unseen':f,'condition':cond,'n_words':L['n_words'],'unmodified_f1':round(b['macro_f1'],4),'listed_drop_f1':round(dl,4),'random_drops_f1':[round(x,4) for x in dr],'random_mean_f1':round(float(np.mean(dr)),4),'specific_f1':bool(dl>max(dr)),
                     'unmodified_auroc':round(b['auroc'],4),'listed_drop_auroc':round(al,4),'random_drops_auroc':[round(x,4) for x in ar],'specific_auroc':bool(al>max(ar))})
T=pd.DataFrame(rows); T.to_csv(f'{OUT}/tfidf_random_control_table.csv',index=False); print(T[['fold_unseen','condition','n_words','listed_drop_f1','random_mean_f1','specific_f1','listed_drop_auroc','specific_auroc']].to_string(index=False))
print('cells specific by the registered-style rule (F1):',int(T.specific_f1.sum()),'of',len(T),'; by AUROC:',int(T.specific_auroc.sum()),'of',len(T)); print('done')
