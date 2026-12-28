# Purpose : Unseen-source texts split by presence of a clinical term of the fold's list: share, positives and scores for the baseline and the encoders.
# Inputs  : Private cleaned file, cue_lists_per_fold.json, registered predictions (paths at the top).
# Produces: results/registered_run_analyses/errors_by_clinical_term_presence.csv. Table S14.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

import json,re,glob,sys,csv
import os as _os; ROOT = _os.environ.get('LOSO_RELEASE_ROOT', _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))  # package root
# the private cleaned file (texts) is NOT released; give its path as argument 1
CLEAN = sys.argv[1]; OUT = sys.argv[2] if len(sys.argv) > 2 else 'errors_by_clinical_term_presence.csv'
from collections import Counter
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
Z=_os.path.join(ROOT,'results','registered_runs','predictions')+_os.sep
cl=json.load(open(_os.path.join(ROOT,'results','cue_word_lists','cue_lists_per_fold.json'),encoding='utf-8'))
df=pd.read_csv(CLEAN,encoding='utf-8-sig',dtype=str)
df['key']=df.source+'|'+df.row_id
text=dict(zip(df.key,df.text)); 
tok=lambda s:set(re.findall(r'[\u0621-\u064A\u0671-\u06D3]{2,}',s))
models={'AraBERT':'aubmindlab_bert-base-arabertv02','MARBERT':'UBC-NLP_MARBERT','CAMeLBERT':'CAMeL-Lab_bert-base-arabic-camelbert-mix'}
out=[]
for fold in ['AraDepSu','DCAT10','AMG']:
    terms=set(cl[fold]['clinical'])
    for name,pref in models.items()+[('TF-IDF LR','TFIDF_LR')] if False else list(models.items())+[('TF-IDF LR','TFIDF_LR')]:
        if name=='TF-IDF LR':
            runs=[json.load(open(f'{Z}TFIDF_LR__original__{fold}.json'))]
        else:
            runs=[json.load(open(f)) for f in sorted(glob.glob(f'{Z}{pref}__original__{fold}__seed*.json'))]
        rows=[r['test_unseen_source']['rows'] for r in runs]
        ids=[(x[0],x[1]) for x in rows[0]]; y=np.array([x[2] for x in rows[0]])
        P=np.array([[x[3] for x in r] for r in rows]); vote=(P.mean(0)>0.5).astype(int) if len(rows)>1 else P[0]
        has=np.array([bool(tok(text[f'{s}|{i}'])&terms) for s,i in ids])
        res=dict(fold=fold,model=name,runs=len(rows),n=len(y),share_with=round(has.mean(),3))
        for tag,m in [('with',has),('without',~has),('all',np.ones_like(has))]:
            res[f'pos_{tag}']=round(float(y[m].mean()),3); res[f'f1_{tag}']=round(f1_score(y[m],vote[m],average='macro'),4)
            res[f'recall_pos_{tag}']=round(float(((vote==1)&(y==1)&m).sum()/max(1,((y==1)&m).sum())),3)
            res[f'recall_neg_{tag}']=round(float(((vote==0)&(y==0)&m).sum()/max(1,((y==0)&m).sum())),3)
        out.append(res)
pd.DataFrame(out).to_csv(OUT,index=False)
print(pd.DataFrame(out)[['fold','model','runs','n','share_with','pos_with','pos_without','f1_all','f1_with','f1_without','recall_pos_with','recall_pos_without','recall_neg_with','recall_neg_without']].to_string())
