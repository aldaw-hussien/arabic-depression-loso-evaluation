# Purpose : Recomputes Table 3 (same-source loss and pooled gap, with Holm correction) from the registered predictions, 10,000 resamples.
# Inputs  : <predictions dir> <out csv> [resamples; 2,000 by default, as used for the released file].
# Produces: results/registered_run_analyses/same_source_loss_and_pooled_gap.csv. Table 3, Figures 3 and 4.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Table 3 of the paper (same-source loss and pooled gap) recomputed on the REGISTERED released predictions with 10,000 bootstrap resamples and a Holm correction.
Conventions of the registered analysis: encoder prediction = majority vote of the five seeds (mean > 0.5); baseline = its single prediction; seen = rows of the source inside the in-source
reference part of the two folds that train on it (mean of the two fold values); unseen = test part of the fold that holds it out; loss = seen - unseen; pooled gap = whole reference part minus unseen
of the same fold; balanced-accuracy gap likewise. Seen part and unseen part resampled independently (each fold's seen part separately, as registered), generator seed 20260101.
Holm: over the nine encoder x source cells, separately for the loss and for the pooled gap; the baseline's three cells are reported unadjusted (separate family). Reads ids, labels and predictions only.
Usage: python3 -I same_source_loss_and_pooled_gap.py PREDICTIONS_DIR OUT_CSV [B]"""
import sys,glob,json,numpy as np,csv
P,OUT=sys.argv[1],sys.argv[2];B=int(sys.argv[3]) if len(sys.argv)>3 else 10000
TAGS={'AraBERT':'aubmindlab_bert-base-arabertv02','MARBERT':'UBC-NLP_MARBERT','CAMeLBERT':'CAMeL-Lab_bert-base-arabic-camelbert-mix','TF-IDF LR':None}
F=['AraDepSu','DCAT10','AMG']
def f1m(l,p):
    s=0
    for c in(0,1):
        tp=((l==c)&(p==c)).sum();fp=((l!=c)&(p==c)).sum();fn=((l==c)&(p!=c)).sum();s+=2*tp/(2*tp+fp+fn)
    return s/2
def bacc(l,p):return (((p==1)&(l==1)).sum()/(l==1).sum()+((p==0)&(l==0)).sum()/(l==0).sum())/2
def load(model,fold):
    if TAGS[model] is None:
        runs=[json.load(open(f'{P}/TFIDF_LR__original__{fold}.json'))];vote=lambda a:a[0].astype(int)
    else:
        runs=[json.load(open(f'{P}/{TAGS[model]}__original__{fold}__seed{s}.json')) for s in range(1,6)];vote=lambda a:(a.mean(0)>0.5).astype(int)
    out={}
    for part in('in_source_reference','test_unseen_source'):
        rows=runs[0][part]['rows'];ids=[(r[0],str(r[1])) for r in rows]
        for r in runs[1:]:assert [(x[0],str(x[1])) for x in r[part]['rows']]==ids
        lab=np.array([r[2] for r in rows]);src=np.array([r[0] for r in rows])
        pred=np.array([[x[3] for x in r[part]['rows']] for r in runs])
        out[part]=(lab,src,vote(pred))
    return out
rng=np.random.default_rng(20260101);res=[]
for model in TAGS:
    D={f:load(model,f) for f in F}
    for U in F:
        lu,_,pu=D[U]['test_unseen_source'];seen=[]
        for f in F:
            if f==U:continue
            l,s,p=D[f]['in_source_reference'];k=s==U;seen.append((l[k],p[k]))
        ref=D[U]['in_source_reference'] if False else None
        # pooled gap uses the reference part of the fold that holds U out
        lr_,_,pr_=D[U]['in_source_reference']
        pt_seen=np.mean([f1m(l,p) for l,p in seen]);pt_un=f1m(lu,pu);pt_loss=pt_seen-pt_un
        pt_gap=f1m(lr_,pr_)-pt_un;pt_bgap=bacc(lr_,pr_)-bacc(lu,pu)
        L=[];G=[];BG=[]
        for _ in range(B):
            ui=rng.integers(0,len(lu),len(lu));un=f1m(lu[ui],pu[ui]);bun=bacc(lu[ui],pu[ui])
            sv=[]
            for l,p in seen:
                i=rng.integers(0,len(l),len(l));sv.append(f1m(l[i],p[i]))
            ri=rng.integers(0,len(lr_),len(lr_))
            L.append(np.mean(sv)-un);G.append(f1m(lr_[ri],pr_[ri])-un);BG.append(bacc(lr_[ri],pr_[ri])-bun)
        def pv(a):a=np.array(a);return min(1,2*min((a<=0).mean(),(a>=0).mean())+2/(B+1))
        res.append(dict(model=model,unseen=U,seen=pt_seen,unseen_f1=pt_un,loss=pt_loss,loss_lo=np.percentile(L,2.5),loss_hi=np.percentile(L,97.5),p_loss=pv(L),gap=pt_gap,gap_lo=np.percentile(G,2.5),gap_hi=np.percentile(G,97.5),p_gap=pv(G),bacc_gap=pt_bgap))
        print(model,U,round(pt_seen,3),round(pt_un,3),round(pt_loss,3),round(pt_gap,3),round(pt_bgap,3),flush=True)
def holm(ps):
    o=np.argsort(ps);adj=np.empty(len(ps));run=0
    for rank,i in enumerate(o):run=max(run,(len(ps)-rank)*ps[i]);adj[i]=min(1,run)
    return adj
for key in('loss','gap'):
    enc=[r for r in res if r['model']!='TF-IDF LR'];a=holm(np.array([r['p_'+key] for r in enc]))
    for r,x in zip(enc,a):r['holm_'+key]=x
    for r in res:
        if r['model']=='TF-IDF LR':r['holm_'+key]=float('nan')
with open(OUT,'w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(res[0]));w.writeheader();w.writerows(res)
print('done B=',B)
