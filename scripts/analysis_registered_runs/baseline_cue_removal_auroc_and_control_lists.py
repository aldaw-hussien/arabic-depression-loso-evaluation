# Purpose : Baseline retrained without the clinical terms, without the 50 listed words and without control words: macro-F1 and AUROC on the unseen source.
# Inputs  : <build dir> <registered baseline results> <cue lists> <out csv>; needs the private cleaned file.
# Produces: results/registered_run_analyses/baseline_removal_auroc_and_control_lists.csv. Table S10 and Section 4.6 (text).
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Threshold-free effect of removal (AUROC) and control with other words of the same list size for the TF-IDF + logistic regression baseline (additional analyses, not registered).
Removal as in the registered cue-removal runs: the listed words are deleted (the paper's word expression; every token equal to a listed word) from EVERY part (train, validation, reference, unseen) before the baseline is fitted; C is the value chosen in the registered run for that fold (no re-tuning), so conditions differ only in the deleted words.
Conditions per fold: original; clinical; all_listed (the 50-word first list); five control lists of the same size as the clinical list, drawn at random (fixed generator) from the non-clinical words of the fold's approved 50-word list (feeling/symptom and dialect/function words together; the AraDepSu list has only 16 feeling/symptom words for 18 clinical ones, so the two classes are pooled in every fold; the clinical words are excluded by construction).
Stored on the unseen source (the held-out source): macro-F1 (decision threshold 0) and AUROC; and for the original and clinical-removed baselines the same two numbers on the unseen texts that DO contain a clinical word of the fold and on those that do not (split fixed by the original text).
Numbers only. Usage: python3 -I baseline_cue_removal_auroc_and_control_lists.py <dir with clean csv and split_lists.csv> <registered baseline json> <approved cue lists json> <out csv>"""
import sys,json,re,csv,numpy as np,pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score,roc_auc_score
B,REG,CUE,OUT=sys.argv[1:5]; TOK=re.compile(r'[\u0621-\u064A]{2,}')
df=pd.read_csv(f'{B}/clean_sources_INTERNAL_not_for_release.csv',encoding='utf-8-sig'); df['text']=df.text.astype(str)
sp=pd.read_csv(f'{B}/split_lists.csv'); df['k']=list(zip(df.source,df.row_id.astype(str))); idx={k:i for i,k in enumerate(df.k)}
C_REG={f:v['chosen_C'] for f,v in json.load(open(REG)).items()}; cues=json.load(open(CUE))
def part(f,p): s=sp[(sp.fold_test_source==f)&(sp.part==p)]; return df.iloc[[idx[(a,str(b))] for a,b in zip(s.source,s.row_id)]].copy()
def remove(d,W): d=d.copy(); d['text']=d.text.map(lambda t:TOK.sub(lambda m:'' if m.group(0) in W else m.group(0),t)); return d
def fit(tr,C):
    w=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True); c=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=3,sublinear_tf=True,max_features=300000)
    X=hstack([w.fit_transform(tr.text),c.fit_transform(tr.text)]).tocsr(); m=LogisticRegression(C=C,class_weight='balanced',max_iter=3000).fit(X,tr.label_A)
    return lambda d:m.decision_function(hstack([w.transform(d.text),c.transform(d.text)]).tocsr())
def sc(s,y): return round(float(f1_score(y,(s>0).astype(int),average='macro')),4),round(float(roc_auc_score(y,s)),4)
rows=[['fold','condition','n_words','unseen_macro_f1','unseen_auroc','with_term_n','with_term_macro_f1','with_term_auroc','without_term_n','without_term_macro_f1','without_term_auroc']]
for f in ['AraDepSu','DCAT10','AMG']:
    tr,te=part(f,'train'),part(f,'test_unseen_source'); y=te.label_A.values; cl=set(cues[f]['clinical']); fsw=sorted((set(cues[f]['feeling_symptom'])|set(cues[f]['dialect_function']))-cl); assert len(fsw)>=len(cl)
    has=np.array([any(w in cl for w in TOK.findall(t)) for t in te.text])
    conds=[('original',set()),('clinical',cl),('all_listed',set(cues[f]['all_listed']))]
    rs=np.random.RandomState(20260101); n=len(cl)
    conds+=[(f'non_clinical_listed_control_draw{i}',set(rs.choice(fsw,n,replace=False))) for i in range(1,6)]
    for name,W in conds:
        sc_=fit(remove(tr,W) if W else tr,C_REG[f]); s=sc_(remove(te,W) if W else te); m,a=sc(s,y); r=[f,name,len(W),m,a]
        if name in('original','clinical'):
            for k in (has,~has): mm,aa=sc(s[k],y[k]); r+=[int(k.sum()),mm,aa]
        else: r+=['','','','','','']
        rows.append(r); print(r,flush=True); csv.writer(open(OUT,'w',newline='')).writerows(rows)
print('done')
