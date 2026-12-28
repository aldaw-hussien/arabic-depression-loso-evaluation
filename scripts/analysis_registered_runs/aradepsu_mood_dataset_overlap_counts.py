# Purpose : Counts of AraDepSu texts that coincide with the public mood dataset and the encoders' scores on them (counts and scores only).
# Inputs  : <clean file> <mood dataset zip> <stored-score dir> <out csv>.
# Produces: results/registered_run_analyses/aradepsu_composite_match_counts.csv. Table S25.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Counts-only check of how many AraDepSu texts coincide with the public MSA Mood Changing and Depression dataset (1,230 records), and how the encoders score those texts on the unseen AraDepSu part
(sensitivity, specificity, AUROC for matched against all other texts). Matching: SHA-256 (first 16 hex) of the normalised text, the normalisation of the cleaning step (NFKC, diacritics and tatweel removed, alef and ya unified, spaces collapsed).
No text is printed or written; the output holds counts and scores only.
Usage: python3 -I script.py CLEAN_CSV MAGHRABY_ZIP PROBS_DIR OUT_CSV"""
import sys,csv,io,zipfile,re,json,glob,hashlib,unicodedata as U,numpy as np,pandas as pd
from scipy.stats import rankdata
CLEAN,Z,P,OUT=sys.argv[1:5]
TASH=re.compile('[\u064B-\u0670\u06D6-\u06ED\u0640]')
def norm(s):
    s=U.normalize('NFKC',str(s));s=TASH.sub('',s);s=re.sub('[أإآٱ]','ا',s).replace('ى','ي');return re.sub(r'\s+',' ',s).strip()
H=lambda s:hashlib.sha256(s.encode('utf-8')).hexdigest()[:16]
zf=zipfile.ZipFile(Z);rows=list(csv.reader(io.StringIO(zf.read(zf.namelist()[0]).decode('utf-8-sig'))))[1:]
mh={H(norm(r[0])) for r in rows if r[0].strip()};print('Maghraby records',len(rows),'distinct normalised',len(mh))
df=pd.read_csv(CLEAN,encoding='utf-8-sig',usecols=['source','row_id','label_A','sha256_16_of_normalised_text'])
a=df[df.source=='AraDepSu'].copy();a['m']=a.sha256_16_of_normalised_text.isin(mh)
print('AraDepSu clean rows',len(a),'matched',int(a.m.sum()),'matched label_A=1',int(a[a.m].label_A.sum()))
other=df[(df.source!='AraDepSu')&df.sha256_16_of_normalised_text.isin(mh)];print('matches in other sources',len(other))
mset=set(a[a.m].row_id.astype(str))
def auc(l,s):
    n1=int((l==1).sum());n0=len(l)-n1
    return float('nan') if n1==0 or n0==0 else (rankdata(s)[l==1].sum()-n1*(n1+1)/2)/(n1*n0)
out=[]
for enc,d,pre in(('AraBERT','AraBERT_Colab','aubmindlab_bert-base-arabertv02'),('MARBERT','MARBERT','UBC-NLP_MARBERT'),('CAMeLBERT','CAMeLBERT','CAMeL-Lab_bert-base-arabic-camelbert-mix')):
    rs=[json.load(open(f'{P}/{d}/{pre}__probs__AraDepSu__seed{s}.json')) for s in range(1,6)]
    rowsu=rs[0]['test_unseen_source']['rows'];ids=[str(x[1]) for x in rowsu];lab=np.array([x[3] for x in rowsu])
    vote=(np.array([[x[4] for x in r['test_unseen_source']['rows']] for r in rs]).sum(0)>=3).astype(int);sc=np.array([[x[5] for x in r['test_unseen_source']['rows']] for r in rs]).mean(0)
    mm=np.array([i in mset for i in ids])
    for name,k in(('matched',mm),('other',~mm)):
        l,v,s=lab[k],vote[k],sc[k];tp=((l==1)&(v==1)).sum();fn=((l==1)&(v==0)).sum();tn=((l==0)&(v==0)).sum();fp=((l==0)&(v==1)).sum()
        out.append(dict(encoder=enc,subset=name,n=len(l),positive_share=round(float(l.mean()),4),sensitivity=round(float(tp/(tp+fn)),4) if tp+fn else None,specificity=round(float(tn/(tn+fp)),4) if tn+fp else None,auroc=round(auc(l,s),4)))
        print(out[-1])
pd.DataFrame(out).to_csv(OUT,index=False)
