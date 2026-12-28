# Purpose : Seed-aware two-level bootstrap interval of the same-source loss of the three encoders.
# Inputs  : <predictions dir> <out csv> [resamples; 2,000 by default, as used for the released file].
# Produces: results/registered_run_analyses/seed_aware_loss_intervals.csv. Section 4.1 (text).
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Additional analysis (not registered): seed-aware intervals for the same-source loss of the three encoders, on the REGISTERED released predictions.
Same definitions as Table 3 (seen = rows of the source in the in-source reference part of the two folds that train on it, mean of the two fold values; unseen = the fold that holds it out; loss = seen - unseen; macro-F1; encoder prediction = vote of the seeds).
Two-level bootstrap: in every resample the five seeds are drawn with replacement (the vote is the mean of the drawn seeds > 0.5), then the texts are drawn with replacement (seen parts of the two folds and the unseen part independently, as registered).
For comparison the texts-only interval (the five seeds fixed) is computed with the same number of resamples and the same generator. 95% percentile intervals. Reads ids, labels and predictions only; numbers only are written.
Usage: python3 -I seed_aware_loss_intervals.py PREDICTIONS_DIR OUT_CSV [B]"""
import sys,json,numpy as np,csv
P,OUT=sys.argv[1],sys.argv[2];B=int(sys.argv[3]) if len(sys.argv)>3 else 2000
TAGS={'AraBERT':'aubmindlab_bert-base-arabertv02','MARBERT':'UBC-NLP_MARBERT','CAMeLBERT':'CAMeL-Lab_bert-base-arabic-camelbert-mix'}; F=['AraDepSu','DCAT10','AMG']
def f1m(l,p):
    s=0
    for c in(0,1):
        tp=((l==c)&(p==c)).sum();fp=((l!=c)&(p==c)).sum();fn=((l==c)&(p!=c)).sum();s+=2*tp/max(2*tp+fp+fn,1)
    return s/2
def load(tag,fold):
    runs=[json.load(open(f'{P}/{tag}__original__{fold}__seed{s}.json')) for s in range(1,6)]; out={}
    for part in('in_source_reference','test_unseen_source'):
        rows=runs[0][part]['rows']; ids=[(r[0],str(r[1])) for r in rows]
        for r in runs[1:]: assert [(x[0],str(x[1])) for x in r[part]['rows']]==ids
        out[part]=(np.array([r[2] for r in rows]),np.array([r[0] for r in rows]),np.array([[x[3] for x in r[part]['rows']] for r in runs]))
    return out
rng=np.random.default_rng(20260101); res=[]
for model,tag in TAGS.items():
    D={f:load(tag,f) for f in F}
    for U in F:
        lu,_,Pu=D[U]['test_unseen_source']; seen=[]
        for f in F:
            if f==U: continue
            l,s,Pp=D[f]['in_source_reference']; k=s==U; seen.append((l[k],Pp[:,k]))
        vote=lambda A,sd:(A[sd].mean(0)>0.5).astype(int); allseeds=np.arange(5)
        pt=np.mean([f1m(l,vote(Pp,allseeds)) for l,Pp in seen])-f1m(lu,vote(Pu,allseeds))
        L1=[];L2=[]
        for _ in range(B):
            sd=rng.integers(0,5,5)
            for lst,use in ((L1,allseeds),(L2,sd)):
                ui=rng.integers(0,len(lu),len(lu)) if lst is L1 else ui_keep
                if lst is L1: ui_keep=ui; si=[rng.integers(0,len(l),len(l)) for l,_ in seen]; si_keep=si
                else: si=si_keep
                un=f1m(lu[ui],vote(Pu,use)[ui]); sn=np.mean([f1m(l[i],vote(Pp,use)[i]) for (l,Pp),i in zip(seen,si)]); lst.append(sn-un)
        lo1,hi1=np.percentile(L1,[2.5,97.5]); lo2,hi2=np.percentile(L2,[2.5,97.5])
        res.append([model,U,round(float(pt),4),round(float(lo1),4),round(float(hi1),4),round(float(lo2),4),round(float(hi2),4),round(float(hi1-lo1),4),round(float(hi2-lo2),4)]); print(res[-1],flush=True)
csv.writer(open(OUT,'w',newline='')).writerows([['encoder','source','loss','texts_only_lo','texts_only_hi','seed_aware_lo','seed_aware_hi','texts_only_width','seed_aware_width']]+res)
