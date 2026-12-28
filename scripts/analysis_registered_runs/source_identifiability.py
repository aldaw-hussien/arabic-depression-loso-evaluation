# Purpose : Within one label class, a TF-IDF classifier names the source of a text (cross-validated).
# Inputs  : <clean file> <out json>.
# Produces: results/registered_run_analyses/source_identifiability.json. Table S18.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Exploratory source-identifiability diagnostic (registered description): within ONE label class, a TF-IDF logistic regression predicts the source of a text;
up to 1,500 randomly sampled texts per source and class; 5-fold stratified CV; compared with majority-class accuracy. Seed 20260101. Usage: -I source_identifiability.py <clean csv> <out json>. No text is written."""
import sys,json,numpy as np,pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
df=pd.read_csv(sys.argv[1],encoding='utf-8-sig'); df['text']=df.text.astype(str); out={}
for lab in (1,0):
    parts=[g.sample(min(len(g),1500),random_state=20260101) for _,g in df[df.label_A==lab].groupby('source')]
    d=pd.concat(parts).reset_index(drop=True); y=d.source.values; n=d.source.value_counts().to_dict()
    accs=[]
    for tr,te in StratifiedKFold(5,shuffle=True,random_state=20260101).split(d,y):
        w=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True); c=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=3,sublinear_tf=True,max_features=300000)
        Xt=hstack([w.fit_transform(d.text[tr]),c.fit_transform(d.text[tr])]).tocsr(); Xe=hstack([w.transform(d.text[te]),c.transform(d.text[te])]).tocsr()
        m=LogisticRegression(C=1,max_iter=3000).fit(Xt,y[tr]); accs.append(float((m.predict(Xe)==y[te]).mean()))
    maj=max(n.values())/sum(n.values())
    out['label_%d'%lab]={'n_per_source':n,'cv_accuracy_mean':round(float(np.mean(accs)),4),'cv_accuracy_folds':[round(a,4) for a in accs],'majority_class_accuracy':round(maj,4),'chance_4_sources':0.25}
    print(lab,out['label_%d'%lab],flush=True)
json.dump(out,open(sys.argv[2],'w'),indent=1)
