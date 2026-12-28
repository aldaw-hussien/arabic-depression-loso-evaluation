# Purpose : Baseline trained within one source (ceiling) and size-matched same-source loss.
# Inputs  : <build dir> <registered baseline results> <out json>; needs the private cleaned file.
# Produces: results/registered_run_analyses/baseline_ceiling_and_size_matched_results.json. Table S26 and Section 4.1 (text).
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""TF-IDF + logistic regression baseline, two additional analyses (reported as additional, not registered):
(1) In-source ceiling: the baseline trained on source S alone (its own train part), scored on S's own in-source reference part. S is taken from ONE fold that contains it (AraDepSu from the DCAT10 fold, DCAT10 from the AMG fold, AMG from the AraDepSu fold), as in the encoder ceiling run.
(2) Size-matched same-source loss (E1): every model is trained on the same number of rows (the smallest training size of the registered folds, 10,372), drawn at random without replacement from its training part (stratification not forced; same draw seeds for all sources), with the C chosen in the registered run for that fold (no re-tuning).
    seen = mean over the two folds that contain S of the macro-F1 / AUROC on S's in-source reference rows; unseen = the model trained without S, scored on S; loss = seen - unseen. Draws repeated DRAWS times; the mean and the spread over draws are stored.
Numbers only; no text is written. Usage: python3 -I baseline_ceiling_and_size_matched_loss.py <dir with clean csv and split_lists.csv> <registered baseline json> <out json>"""
import sys,json,numpy as np,pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score,roc_auc_score
B,REG,OUT=sys.argv[1],sys.argv[2],sys.argv[3]; DRAWS=5; N_MATCH=10372
df=pd.read_csv(f'{B}/clean_sources_INTERNAL_not_for_release.csv',encoding='utf-8-sig'); df['text']=df.text.astype(str)
sp=pd.read_csv(f'{B}/split_lists.csv'); df['k']=list(zip(df.source,df.row_id.astype(str))); idx={k:i for i,k in enumerate(df.k)}
C_REG={f:v['chosen_C'] for f,v in json.load(open(REG)).items()}
def rows(f,p,S=None):
    s=sp[(sp.fold_test_source==f)&(sp.part==p)]
    if S: s=s[s.source==S]
    return df.iloc[[idx[(a,str(b))] for a,b in zip(s.source,s.row_id)]]
def fit(tr,C):
    w=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True); c=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=3,sublinear_tf=True,max_features=300000)
    X=hstack([w.fit_transform(tr.text),c.fit_transform(tr.text)]).tocsr(); m=LogisticRegression(C=C,class_weight='balanced',max_iter=3000).fit(X,tr.label_A)
    return lambda d:m.decision_function(hstack([w.transform(d.text),c.transform(d.text)]).tocsr())
def score(sc,d): s=sc(d); y=d.label_A.values; return float(f1_score(y,(s>0).astype(int),average='macro')),float(roc_auc_score(y,s))
FOLD_OF={'AraDepSu':'DCAT10','DCAT10':'AMG','AMG':'AraDepSu'}; res={'in_source_ceiling':{},'size_matched':{},'n_match':N_MATCH,'draws':DRAWS}
for S in ['AraDepSu','DCAT10','AMG']:
    f=FOLD_OF[S]; tr=rows(f,'train',S); ref=rows(f,'in_source_reference',S); sc=fit(tr,C_REG[f]); m,a=score(sc,ref)
    res['in_source_ceiling'][S]={'fold_used':f,'C':C_REG[f],'n_train':int(len(tr)),'n_reference':int(len(ref)),'macro_f1':m,'auroc':a}; print('ceiling',S,round(m,4),round(a,4),flush=True)
for S in ['AraDepSu','DCAT10','AMG']:
    out={'seen_f1':[],'seen_auc':[],'unseen_f1':[],'unseen_auc':[],'seen_per_fold':{}}
    for dr in range(DRAWS):
        rs=np.random.RandomState(20260101+dr); seen=[]
        for f in ['AraDepSu','DCAT10','AMG']:
            tr=rows(f,'train'); n=len(tr); tr=tr.iloc[rs.permutation(n)[:min(n,N_MATCH)]]
            if f==S:   # unseen model
                m,a=score(fit(tr,C_REG[f]),rows(f,'test_unseen_source')); out['unseen_f1'].append(m); out['unseen_auc'].append(a)
            else:      # model trained with S: scored on S's own reference rows of that fold
                m,a=score(fit(tr,C_REG[f]),rows(f,'in_source_reference',S)); seen.append((m,a)); out['seen_per_fold'].setdefault(f,[]).append(m)
        out['seen_f1'].append(float(np.mean([x[0] for x in seen]))); out['seen_auc'].append(float(np.mean([x[1] for x in seen])))
        print('E1',S,'draw',dr,round(out['seen_f1'][-1],4),round(out['unseen_f1'][-1],4),flush=True)
    for k in ['f1','auc']:
        L=np.array(out[f'seen_{k}'])-np.array(out[f'unseen_{k}']); out[f'loss_{k}_mean']=float(L.mean()); out[f'loss_{k}_sd_over_draws']=float(L.std(ddof=1))
    res['size_matched'][S]=out
    json.dump(res,open(OUT,'w'),indent=1)
print('done')
