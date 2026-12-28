# Purpose : Cue-removal changes (4 conditions x 3 encoders x 3 folds x 3 parts) and encoder/baseline comparisons on identical texts, 10,000 paired resamples, Holm correction for word removal.
# Inputs  : <predictions dir> <out dir>.
# Produces: cue_removal_changes_10000_resamples_holm.csv and model_comparisons_10000_resamples.csv (written under the names cue_removal_10000_holm.csv and model_comparisons_10000_unadjusted.csv). Table 4, Section 4.6, Table S2 comparisons.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Cue-removal intervals (4 conditions x 3 encoders x 3 folds x 3 parts = 108) and encoder/baseline comparisons on identical texts (unseen and Alhuri parts)
recomputed on the REGISTERED released predictions with 10,000 paired bootstrap resamples (RandomState(20260101) restarted per comparison, as registered) and a Holm correction.
Holm family for word removal: the nine encoder x fold cells, separately for each condition and test part. Model comparisons are reported unadjusted (not in the approved family).
Majority vote of five seeds; baseline single prediction. Reads ids, labels, predictions only.
Usage: python3 -I script.py PREDICTIONS_DIR OUT_DIR"""
import sys,json,glob,csv,os,numpy as np
P,O=sys.argv[1].rstrip('/')+'/',sys.argv[2];B=10000
MS={'AraBERT':'aubmindlab_bert-base-arabertv02','MARBERT':'UBC-NLP_MARBERT','CAMeLBERT':'CAMeL-Lab_bert-base-arabic-camelbert-mix'}
PARTS={'unseen':'test_unseen_source','alhuri':'extra_test_Alhuri','reference':'in_source_reference'};F=['AraDepSu','DCAT10','AMG']
def f1w(y,p,w):
    tp=(w*((y==1)&(p==1))).sum(-1);fp=(w*((y==0)&(p==1))).sum(-1);fn=(w*((y==1)&(p==0))).sum(-1);tn=(w*((y==0)&(p==0))).sum(-1)
    return (2*tp/(2*tp+fp+fn)+2*tn/(2*tn+fn+fp))/2
def load(m,tag,fold):
    rs=[json.load(open(f)) for f in sorted(glob.glob(P+f'{MS[m]}__{tag}__{fold}__seed*.json'))];assert len(rs)==5;return rs
def vote(rs,part):return (np.array([[x[3] for x in r[part]['rows']] for r in rs]).mean(0)>=0.5).astype(int)
def boot(y,pa,pb):
    """difference f1(pb)-f1(pa) on identical resamples"""
    n=len(y);rng=np.random.RandomState(20260101);d=[]
    for c0 in range(0,B,200):
        nb=min(200,B-c0);w=np.stack([np.bincount(rng.randint(0,n,n),minlength=n) for _ in range(nb)]).astype(float)
        d.append(f1w(y,pb,w)-f1w(y,pa,w))
    d=np.concatenate(d);pt=float(f1w(y,pb,np.ones(n))-f1w(y,pa,np.ones(n)))
    p=min(1.0,2*min((d<=0).mean(),(d>=0).mean())+2/(B+1))
    return pt,float(np.percentile(d,2.5)),float(np.percentile(d,97.5)),p
def holm(ps):
    o=np.argsort(ps);adj=np.empty(len(ps));run=0
    for rank,i in enumerate(o):run=max(run,(len(ps)-rank)*ps[i]);adj[i]=min(1,run)
    return adj
rows=[]
for m in MS:
    for fold in F:
        a=load(m,'original',fold)
        for cond in['clinical','dialect_function','first_list','all_listed']:
            b=load(m,cond,fold)
            for pk,part in PARTS.items():
                assert [tuple(x[:2]) for x in a[0][part]['rows']]==[tuple(x[:2]) for x in b[0][part]['rows']]
                y=np.array([x[2] for x in a[0][part]['rows']]);pt,lo,hi,p=boot(y,vote(a,part),vote(b,part))
                rows.append(dict(model=m,fold=fold,condition=cond,part=pk,n=len(y),vote_diff=pt,ci_lo=lo,ci_hi=hi,p=p))
        print('cue',m,fold,flush=True)
for cond in['clinical','dialect_function','first_list','all_listed']:
    for pk in PARTS:
        idx=[i for i,r in enumerate(rows) if r['condition']==cond and r['part']==pk];a=holm(np.array([rows[i]['p'] for i in idx]))
        for i,x in zip(idx,a):rows[i]['holm_p']=x
os.makedirs(O,exist_ok=True)
with open(O+'/cue_removal_10000_holm.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
# model comparisons
def single(fold):return json.load(open(P+f'TFIDF_LR__original__{fold}.json'))
mc=[]
for fold in F:
    V={m:{pk:vote(load(m,'original',fold),part) for pk,part in PARTS.items() if pk!='reference'} for m in MS}
    S=single(fold);V['TF-IDF LR']={pk:np.array([x[3] for x in S[PARTS[pk]]['rows']]) for pk in('unseen','alhuri')}
    ref=load('MARBERT','original',fold)
    names=list(V)
    for pk in('unseen','alhuri'):
        part=PARTS[pk];y=np.array([x[2] for x in ref[0][part]['rows']])
        for i,ma in enumerate(names):
            for mb in names[i+1:]:
                pt,lo,hi,p=boot(y,V[mb][pk],V[ma][pk])  # A minus B
                mc.append(dict(fold=fold,part=pk,comparison=f'{ma} minus {mb}',n=len(y),diff=-pt if False else pt,ci_lo=lo,ci_hi=hi,p=p))
    print('pairs',fold,flush=True)
with open(O+'/model_comparisons_10000_unadjusted.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(mc[0]));w.writeheader();w.writerows(mc)
print('done')
