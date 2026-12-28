# Purpose : Builds the leave-one-source-out split lists (80/10/10 per training source) and the per-fold 50-word cue lists.
# Inputs  : <clean file>, <out dir>.
# Produces: split_lists.csv, cue_lists_per_fold.json, split_summary.json. Figure 1; Tables 1 and 5.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Phase 1, step 6: leave-one-source-out split lists and per-fold cue lists. Usage: python3 -I build_splits_and_cue_lists.py <clean csv> <out dir>
Folds: test source in {AraDepSu, DCAT10, AMG}; Alhuri is an extra test set in every fold and never trained on.
Training sources are split 80/10/10 (train/validation/in-source reference), stratified by source x label_A, seed 20260101.
Cue list: per fold, the K=50 words with the largest positive logistic-regression weights on the TRAIN part only
(word unigrams, doc frequency >= 20, class_weight balanced, C=1). No test or Alhuri text is used."""
import sys,json,re,pandas as pd,numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
C,O=sys.argv[1],sys.argv[2]; SEED=20260101; K=50
df=pd.read_csv(C,encoding='utf-8-sig'); df['text']=df.text.astype(str)
out=[];cues={};summ={}
for test in ['AraDepSu','DCAT10','AMG']:
    tr=df[df.source.isin(set(['AraDepSu','DCAT10','AMG'])-{test})].copy()
    tr['strat']=tr.source+'_'+tr.label_A.astype(str)
    a,rest=train_test_split(tr,test_size=0.2,random_state=SEED,stratify=tr.strat)
    v,ref=train_test_split(rest,test_size=0.5,random_state=SEED,stratify=rest.strat)
    for name,part in [('train',a),('validation',v),('in_source_reference',ref)]:
        for _,r in part.iterrows(): out.append((test,name,r.source,r.row_id,r.sha256_16_of_normalised_text))
    for name,part in [('test_unseen_source',df[df.source==test]),('extra_test_Alhuri',df[df.source=='Alhuri'])]:
        for _,r in part.iterrows(): out.append((test,name,r.source,r.row_id,r.sha256_16_of_normalised_text))
    vec=TfidfVectorizer(min_df=20,token_pattern=r'[ء-ي]{2,}',sublinear_tf=True); X=vec.fit_transform(a.text)
    m=LogisticRegression(C=1,class_weight='balanced',max_iter=2000).fit(X,a.label_A)
    w=m.coef_[0]; idx=np.argsort(-w)[:K]; cues[test]=[vec.get_feature_names_out()[i] for i in idx]
    summ[test]={n:{'n':int(len(p)),'pos':int(p.label_A.sum())} for n,p in [('train',a),('validation',v),('in_source_reference',ref),('test_unseen_source',df[df.source==test]),('extra_test_Alhuri',df[df.source=='Alhuri'])]}
pd.DataFrame(out,columns=['fold_test_source','part','source','row_id','sha256_16']).to_csv(f'{O}/split_lists.csv',index=False)
json.dump(cues,open(f'{O}/cue_lists_per_fold.json','w'),ensure_ascii=False,indent=1)
json.dump(summ,open(f'{O}/split_summary.json','w'),indent=1); print(json.dumps(summ,indent=1)); 
for k,v in cues.items(): print(k,' '.join(v[:25]))
