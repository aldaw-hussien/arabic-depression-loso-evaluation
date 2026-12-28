# Purpose : Sensitivity, specificity, AUROC and predicted-positive share on the same source seen and unseen, with distinct-text bootstrap and Holm correction.
# Inputs  : <stored-score dir> <out dir>.
# Produces: results/stored_score_analyses/seen_part_sens_spec_auroc_by_encoder.csv. Table S20, Figure 5.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Seen-part analysis from stored encoder predictions (second-platform re-run, not the registered runs).
For each encoder and held-out source U: the same source scored seen (inside the reference part of the
two folds that train on it) and unseen. Reports macro-F1, AUROC, sensitivity, specificity, predicted-positive share;
losses (seen minus unseen) with 10,000-resample percentile intervals, where the seen part is resampled by UNIQUE TEXT
(texts that appear in both folds' reference parts are one cluster) and the unseen part independently. Holm over nine cells.
Predictions only: no text is read. Majority vote of five seeds; AUROC from the mean margin of the five seeds.
Usage: python3 -I script.py PROBS_DIR OUT_DIR"""
import json,sys,glob,os,numpy as np,csv
P,O=sys.argv[1],sys.argv[2]; B=10000; rng=np.random.default_rng(20260101)
ENC={'AraBERT':('AraBERT_Colab','aubmindlab_bert-base-arabertv02'),'MARBERT':('MARBERT','UBC-NLP_MARBERT'),'CAMeLBERT':('CAMeLBERT','CAMeL-Lab_bert-base-arabic-camelbert-mix')}
SRC=['AraDepSu','DCAT10','AMG']
def load(enc,fold):
    d,pre=ENC[enc]; runs=[json.load(open(f'{P}/{d}/{pre}__probs__{fold}__seed{s}.json')) for s in range(1,6)]
    out={}
    for part in('in_source_reference','test_unseen_source'):
        base=runs[0][part]['rows']; keys=[(r[0],r[1]) for r in base]
        for r in runs[1:]: assert [(x[0],x[1]) for x in r[part]['rows']]==keys,(enc,fold,part)
        lab=np.array([r[3] for r in base]); 
        for r in runs: assert (np.array([x[3] for x in r[part]['rows']])==lab).all()
        pred=np.array([[x[4] for x in r[part]['rows']] for r in runs]); marg=np.array([[x[5] for x in r[part]['rows']] for r in runs])
        out[part]=dict(keys=keys,src=np.array([k[0] for k in keys]),lab=lab,vote=(pred.sum(0)>=3).astype(int),score=marg.mean(0))
    return out
def counts(lab,vote,w):
    tp=(w*((lab==1)&(vote==1))).sum(-1);fn=(w*((lab==1)&(vote==0))).sum(-1);fp=(w*((lab==0)&(vote==1))).sum(-1);tn=(w*((lab==0)&(vote==0))).sum(-1);return tp,fn,fp,tn
def f1m(tp,fn,fp,tn):
    f1p=2*tp/(2*tp+fp+fn);f1n=2*tn/(2*tn+fn+fp);return (f1p+f1n)/2
def met(lab,vote,w):
    tp,fn,fp,tn=counts(lab,vote,w);return dict(f1=f1m(tp,fn,fp,tn),sens=tp/(tp+fn),spec=tn/(tn+fp),pos=(tp+fp)/(tp+fn+fp+tn))
def auc_w(lab,score,w):
    o=np.argsort(score,kind='stable');l=lab[o];ww=w[...,o];neg=ww*(l==0);pos=ww*(l==1)
    cn=np.cumsum(neg,-1)-neg*0.5  # ties ignored: half weight of own position irrelevant for positives (neg weight at own index is zero)
    cn=np.cumsum(neg,-1)
    return (pos*cn).sum(-1)/(pos.sum(-1)*neg.sum(-1))
res=[];rows=[]
for enc in ENC:
    L={f:load(enc,f) for f in SRC}
    for U in SRC:
        un=L[U]['test_unseen_source']; folds=[f for f in SRC if f!=U]
        seen=[];ids={}
        for f in folds:
            r=L[f]['in_source_reference'];m=r['src']==U
            ks=[r['keys'][i] for i in np.where(m)[0]]
            for k in ks: ids.setdefault(k,len(ids))
            seen.append(dict(lab=r['lab'][m],vote=r['vote'][m],score=r['score'][m],idx=np.array([ids[k] for k in ks])))
        nu=len(ids);nun=len(un['lab'])
        def seen_point(w_by_fold=None):
            return None
        # point estimates
        pt={}
        for nm,fn_ in(('f1',lambda s,w:met(s['lab'],s['vote'],w)['f1']),('sens',lambda s,w:met(s['lab'],s['vote'],w)['sens']),('spec',lambda s,w:met(s['lab'],s['vote'],w)['spec']),('pos',lambda s,w:met(s['lab'],s['vote'],w)['pos']),('auc',lambda s,w:auc_w(s['lab'],s['score'],w))):
            pt['seen_'+nm]=float(np.mean([fn_(s,np.ones(len(s['lab']))) for s in seen]))
        wu=np.ones(nun);mu=met(un['lab'],un['vote'],wu)
        for nm in('f1','sens','spec','pos'):pt['uns_'+nm]=float(mu[nm])
        pt['uns_auc']=float(auc_w(un['lab'],un['score'],wu))
        # bootstrap
        acc={k:[] for k in('f1','sens','spec','pos','auc')}
        for c0 in range(0,B,250):
            nb=min(250,B-c0)
            ci=rng.integers(0,nu,(nb,nu));cw=np.stack([np.bincount(r,minlength=nu) for r in ci]).astype(float)
            ui=rng.integers(0,nun,(nb,nun));uw=np.stack([np.bincount(r,minlength=nun) for r in ui]).astype(float)
            sv={k:[] for k in acc}
            for s in seen:
                w=cw[:,s['idx']];m_=met(s['lab'],s['vote'],w)
                for k in('f1','sens','spec','pos'):sv[k].append(m_[k])
                sv['auc'].append(auc_w(s['lab'],s['score'],w))
            mu_=met(un['lab'],un['vote'],uw);ua=auc_w(un['lab'],un['score'],uw)
            for k in('f1','sens','spec','pos'):acc[k].append(np.mean(sv[k],0)-mu_[k])
            acc['auc'].append(np.mean(sv['auc'],0)-ua)
        r=dict(encoder=enc,unseen=U,n_seen_rows=sum(len(s['lab']) for s in seen),n_seen_unique=nu,n_unseen=nun,**pt)
        for k in acc:
            a=np.concatenate(acc[k]);d=pt['seen_'+k]-pt['uns_'+k]
            p=min(1.0,2*min((a<=0).mean(),(a>=0).mean())+2/(B+1))
            r[f'loss_{k}']=d;r[f'loss_{k}_lo']=float(np.percentile(a,2.5));r[f'loss_{k}_hi']=float(np.percentile(a,97.5));r[f'p_{k}']=p
        res.append(r);print(enc,U,round(r['seen_f1'],3),round(r['uns_f1'],3),round(r['loss_f1'],3),round(r['loss_auc'],3),flush=True)
for k in('f1','auc'):
    ps=np.array([r[f'p_{k}'] for r in res]);o=np.argsort(ps);adj=np.empty(len(ps));run=0
    for rank,i in enumerate(o):run=max(run,(len(ps)-rank)*ps[i]);adj[i]=min(1,run)
    for r,a in zip(res,adj):r[f'holm_{k}']=float(a)
os.makedirs(O,exist_ok=True)
with open(f'{O}/seen_part_sens_spec_auroc_by_encoder.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(res[0]));w.writeheader();w.writerows(res)
print('done')
