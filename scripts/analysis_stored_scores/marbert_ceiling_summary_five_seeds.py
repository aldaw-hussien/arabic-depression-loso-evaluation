# Purpose : MARBERT within-source ceiling over five seeds: per-seed F1 and AUROC, mean and SD.
# Inputs  : Stored-score files of the ceiling runs (paths at the top).
# Produces: Printed output (saved as results/stored_score_analyses/marbert_ceiling_five_seeds.txt). Table S33.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

import json,glob,os,sys,numpy as np
from sklearn.metrics import f1_score,roc_auc_score
# argument 1: folder of the stored-score files of the ceiling runs (results/stored_scores/in_source_ceiling_MARBERT; all five seeds)
S1=S2=sys.argv[1].rstrip('/')+'/'
for src in ['AraDepSu','DCAT10','AMG']:
    F=[];A=[];tag=[]
    for seed in range(1,6):
        fn=(S1 if seed==1 else S2)+f'UBC-NLP_MARBERT__in_source_ceiling__{src}__seed{seed}.json'
        r=json.load(open(fn)); R=r['in_source_reference']['rows']
        y=np.array([x[3] for x in R]);p=np.array([x[4] for x in R]);m=np.array([x[5] for x in R])
        f=f1_score(y,p,average='macro');a=roc_auc_score(y,m)
        assert round(f,4)==r['in_source_reference']['macro_f1'] and round(a,4)==r['in_source_reference']['auroc'] and not r['smoke']
        F.append(f);A.append(a);tag.append((seed,r['in_source_reference']['macro_f1'],r['sizes']['in_source_reference']))
    F=np.array(F);A=np.array(A)
    print(src,"AUC1=",[round(x,4) for x in A],'per-seed F1',[round(x,4) for x in F],'mean %.4f SD %.4f (ddof=1) min %.4f max %.4f'%(F.mean(),F.std(ddof=1),F.min(),F.max()),'| AUROC mean %.4f SD %.4f'%(A.mean(),A.std(ddof=1)),'| n_ref',set(t[2] for t in tag))
