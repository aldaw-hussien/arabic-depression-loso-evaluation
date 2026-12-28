# Purpose : Encoders trained with the suicidal-ideation class set aside (label B) on the main folds, storing scores.
# Inputs  : --clean, --splits, --out, --model, --label label_B, --folds, --seeds.
# Produces: results/stored_scores/label_B/*. Table S21.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""LABEL-B VARIANT of finetune_loso_stored_scores.py (same recipe, seeds, hyper-parameters, loss, epochs, best epoch on the validation part only). The ONLY change: with --label label_B, every AraDepSu text of the class "depression with suicidal ideation" is set aside from ALL parts (train, validation, in-source reference, unseen source, extra test), so models are trained and scored without that class. Output files are named ...__labelB__... so they can never be mixed with the registered runs.
Original description follows. Re-run of the ORIGINAL-text encoder runs of Paper Two, storing probabilities (for AUROC) and, optionally, test-time-only word masking on the unseen source.
Same protocol as the paper (same data order, seeds, hyper-parameters, class-weighted loss, 3 epochs, best epoch chosen on the VALIDATION part only).
The only differences: (1) the best-epoch weights are kept in CPU memory and all predictions are produced from them after training (so hard predictions equal those of the best epoch);
(2) probabilities of the positive class are stored; (3) --mask_eval also scores the unseen source after deleting the words of each cue set (the model is NOT retrained);
(4) --check_dir compares the new hard predictions with the stored ones of the same model, fold and seed.
Resumable: one JSON per (model, fold, seed); existing files are skipped. No text is written to any output.
Usage: python3 finetune_loso_ideation_excluded.py --clean clean_sources_INTERNAL_not_for_release.csv --splits split_lists.csv --out <dir> --model aubmindlab/bert-base-arabertv02 --folds AraDepSu DCAT10 AMG --seeds 1 2 3 4 5 --fp16 [--mask_eval --cues cue_lists_per_fold.json] [--check_dir predictions] [--smoke]"""
import argparse,json,os,re,time,copy,numpy as np,pandas as pd,torch
from sklearn.metrics import f1_score,roc_auc_score
from transformers import AutoTokenizer,AutoModelForSequenceClassification,get_linear_schedule_with_warmup
ap=argparse.ArgumentParser(); ap.add_argument('--clean');ap.add_argument('--splits');ap.add_argument('--cues',default=None);ap.add_argument('--out');ap.add_argument('--model')
ap.add_argument('--folds',nargs='+',default=['AraDepSu','DCAT10','AMG']);ap.add_argument('--seeds',nargs='+',type=int,default=[1,2,3,4,5])
ap.add_argument('--epochs',type=int,default=3);ap.add_argument('--lr',type=float,default=2e-5);ap.add_argument('--bs',type=int,default=32);ap.add_argument('--max_len',type=int,default=128)
ap.add_argument('--label',default='label_B',choices=['label_A','label_B']);ap.add_argument('--smoke',action='store_true');ap.add_argument('--fp16',action='store_true');ap.add_argument('--mask_eval',action='store_true');ap.add_argument('--check_dir',default=None);ap.add_argument('--rand_dir',default=None);ap.add_argument('--save_dir',default=None);ap.add_argument('--rand_draws',type=int,default=5);ap.add_argument('--rand_conds',nargs='+',default=['all50','clinical','dialect']);ap.add_argument('--save_seed',type=int,default=1)
a=ap.parse_args(); os.makedirs(a.out,exist_ok=True); dev='cuda' if torch.cuda.is_available() else 'cpu'
df=pd.read_csv(a.clean,encoding='utf-8-sig'); df['text']=df.text.astype(str); sp=pd.read_csv(a.splits)
df['k']=list(zip(df.source,df.row_id.astype(str))); idx={k:i for i,k in enumerate(df.k)}
cues=json.load(open(a.cues)) if (a.mask_eval and a.cues) else None
TOK=re.compile(r'[\u0621-\u064A]{2,}')   # the paper's word definition (same as finetune_loso_encoders.py and the cue-list builder)
def mask_stats(d,S):   # how much a word set removes: texts that change, word tokens removed, share of all word tokens
    n=0;ch=0;tot=0
    for t in d.text:
        ws=TOK.findall(t); k=sum(w in S for w in ws); n+=k; tot+=len(ws); ch+=(k>0)
    return {'texts_changed':int(ch),'share_texts_changed':round(ch/max(len(d),1),4),'tokens_removed':int(n),'share_tokens_removed':round(n/max(tot,1),5)}
def mask_text(d,S): return d.text.map(lambda t:TOK.sub(lambda m:'' if m.group(0) in S else m.group(0),t))
def part(f,p):
    s=sp[(sp.fold_test_source==f)&(sp.part==p)]; d=df.iloc[[idx[(x,str(y))] for x,y in zip(s.source,s.row_id)]].copy()
    if a.label=='label_B':
        d=d[d.label_B.notna()].copy(); d['label_A']=d['label_B'].astype(int)   # label_A now holds the label-B coding; rows of the set-aside class are gone
    if a.smoke: d=d.sample(min(len(d),96),random_state=0)
    return d
assert (not a.save_dir) or a.save_seed in a.seeds,'--save_seed must be one of --seeds, or nothing is saved'
if a.mask_eval and cues is not None:   # fail in seconds, not after a trained seed
    for f in a.folds:
        assert f in cues,f'no cue lists for fold {f}'
        if a.rand_dir:
            for cond in a.rand_conds:
                for dr in range(1,a.rand_draws+1):
                    fp=f'{a.rand_dir}/random_{cond}_draw{dr}.json'; assert os.path.exists(fp),fp; assert f in json.load(open(fp)),(fp,f)
tk=AutoTokenizer.from_pretrained(a.model)
def enc(texts): return tk(list(texts),truncation=True,max_length=a.max_len,padding=True,return_tensors='pt')
@torch.no_grad()
def predict(model,texts):
    """hard prediction = argmax of the logits (identical to the original script); score = logit margin l1-l0 (rank-equivalent to the probability, but does not saturate)."""
    model.eval(); H=[]; M=[]; texts=list(texts)
    for i in range(0,len(texts),128):
        b=enc(texts[i:i+128]); b={k:v.to(dev) for k,v in b.items()}
        with torch.autocast(dev,enabled=a.fp16 and dev=='cuda'): lg=model(**b).logits
        lg=torch.nan_to_num(lg.float(),nan=0.0,posinf=30.0,neginf=-30.0); H.append(lg.argmax(-1).cpu()); M.append((lg[:,1]-lg[:,0]).cpu())
    return torch.cat(M).numpy().astype(np.float64),torch.cat(H).numpy()
@torch.no_grad()
def predict_hard(model,texts):
    model.eval(); out=[]; texts=list(texts)
    for i in range(0,len(texts),128):
        b=enc(texts[i:i+128]); b={k:v.to(dev) for k,v in b.items()}
        with torch.autocast(dev,enabled=a.fp16 and dev=='cuda'): out.append(model(**b).logits.argmax(-1).cpu())
    return torch.cat(out).numpy()
tag=a.model.replace('/','_').replace('\\','_').strip('_') if os.path.isabs(a.model) else a.model.replace('/','_')
for f in a.folds:
    P={p:part(f,p) for p in ['train','validation','in_source_reference','test_unseen_source','extra_test_Alhuri']}
    for seed in a.seeds:
        fn=f'{a.out}/{tag}__'+('labelB' if a.label=='label_B' else 'probs')+f'__{f}__seed{seed}.json'
        if os.path.exists(fn):
            old=json.load(open(fn)); need=(4+(len(a.rand_conds)*a.rand_draws if a.rand_dir else 0)) if (a.mask_eval and cues is not None) else 0
            if need and ('masked_unseen' not in old or len(old['masked_unseen'])!=need): raise SystemExit('STALE '+fn+' lacks masked sets; move it aside and rerun')
            if old.get('hparams',{}).get('lr')!=a.lr or old.get('smoke',False)!=a.smoke: raise SystemExit('STALE '+fn+' was made with other settings or as a smoke run; move it aside')
            print('skip',fn); continue
        torch.manual_seed(seed); np.random.seed(seed); t0=time.time()
        model=AutoModelForSequenceClassification.from_pretrained(a.model,num_labels=2).to(dev)
        opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=0.01); tr=P['train'].reset_index(drop=True); n=len(tr); steps=a.epochs*((n+a.bs-1)//a.bs)
        sch=get_linear_schedule_with_warmup(opt,int(0.1*steps),steps); y=torch.tensor(tr.label_A.values)
        cw=torch.tensor(len(tr)/(2*np.bincount(tr.label_A.values)),dtype=torch.float).to(dev); lossf=torch.nn.CrossEntropyLoss(weight=cw)
        trs=tr.sample(min(len(tr),2000),random_state=12345)   # fixed sample of training texts for the per-epoch training score (own generator, does not touch the training RNG)
        scaler=torch.cuda.amp.GradScaler(enabled=a.fp16 and dev=='cuda'); best=(-1,None,None); log=[]
        for ep in range(a.epochs):
            model.train(); perm=np.random.permutation(n); tl=0.0
            for i in range(0,n,a.bs):
                j=perm[i:i+a.bs]; b=enc(tr.text.iloc[j]); b={k:v.to(dev) for k,v in b.items()}
                with torch.autocast(dev,enabled=a.fp16 and dev=='cuda'): loss=lossf(model(**b).logits.float(),y[j].to(dev))
                opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); scaler.step(opt); scaler.update(); sch.step(); tl+=float(loss.detach())*len(j)
            vm_,vh_=predict(model,P['validation'].text); vf=f1_score(P['validation'].label_A,vh_,average='macro'); th_=predict_hard(model,trs.text)
            log.append({'epoch':ep+1,'train_loss':round(tl/n,5),'train_sample_macro_f1':round(float(f1_score(trs.label_A,th_,average='macro')),4),'validation_macro_f1':round(float(vf),4),'validation_auroc':round(float(roc_auc_score(P['validation'].label_A,vm_)),4)})
            if vf>best[0]: best=(vf,ep+1,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
        model.load_state_dict(best[2])
        if a.save_dir and not a.smoke and seed==a.save_seed:   # keep the best-epoch weights of one seed per (model, fold) so that later scoring (an extra test file, another word list) needs no retraining
            os.makedirs(a.save_dir,exist_ok=True); pf=f'{a.save_dir}/{tag}__{f}__seed{seed}.pt'; torch.save({k:v.detach().cpu() for k,v in best[2].items()},pf+'.tmp'); os.replace(pf+'.tmp',pf)
        rec={'model':a.model,'fold':f,'seed':seed,'label_set':a.label,'n_parts':{k:len(v) for k,v in P.items()},'best_epoch':best[1],'validation_macro_f1':round(float(best[0]),4),'epoch_log':log,
            'env':{'torch':torch.__version__,'device':(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'),'transformers':__import__('transformers').__version__},'hparams':{'lr':a.lr,'bs':a.bs,'max_len':a.max_len,'epochs':a.epochs,'fp16':a.fp16},'row_fields':['source','row_id','position','label','pred','margin']}
        vmg,vhd=predict(model,P['validation'].text); rec['validation']={'label':[int(x) for x in P['validation'].label_A.values],'margin':[float(np.float32(x)) for x in vmg]}; rec['train_positive_share']=round(float(np.mean(tr.label_A.values)),5); rec['smoke']=bool(a.smoke)
        for k in ['in_source_reference','test_unseen_source','extra_test_Alhuri']:
            d=P[k]; mg,hd=predict(model,d.text); yy=d.label_A.values
            rec[k]={'macro_f1':round(float(f1_score(yy,hd,average='macro')),4),'auroc':round(float(roc_auc_score(yy,mg)),4),
                    'rows':[[s,r,i,int(l),int(q),float(np.float32(p))] for i,(s,r,l,q,p) in enumerate(zip(d.source,d.row_id,yy,hd,mg))]}
        if a.check_dir:   # agreement with the stored hard predictions of the same run, matched on (source,row_id)
            cf=f'{a.check_dir}/{tag}__original__{f}__seed{seed}.json'; rec['check']={}
            if not os.path.exists(cf): print('WARNING: stored file not found, no check for',cf,flush=True); rec['check_missing']=cf
            else:
                old=json.load(open(cf))
                for k in ['in_source_reference','test_unseen_source','extra_test_Alhuri']:
                    om={(r[0],str(r[1])):(int(r[-2]),int(r[-1])) for r in old[k]['rows']}   # (label,pred); works for the stored 4-field and the raw 5-field format
                    nr=[r for r in rec[k]['rows'] if (r[0],str(r[1])) in om]
                    rec['check'][k]={'rows_matched':len(nr),'rows_new':len(rec[k]['rows']),'rows_old':len(om),'labels_identical':bool(all(om[(r[0],str(r[1]))][0]==r[3] for r in nr)),
                                     'agreement':round(float(np.mean([om[(r[0],str(r[1]))][1]==r[4] for r in nr])),4),'old_macro_f1':old[k]['macro_f1'],'new_macro_f1':rec[k]['macro_f1']}
        if a.mask_eval and cues is not None:
            S=cues[f]; sets={'clinical':set(S['clinical']),'feeling_symptom':set(S['feeling_symptom']),'dialect_function':set(S['dialect_function'])}
            sets['all_listed']=set().union(*sets.values()); assert sets['all_listed']==set(S['all_listed']),'cue classes do not add up to the 50-word list'
            d=P['test_unseen_source']; yy=d.label_A.values; rec['masked_unseen']={}
            if a.rand_dir:   # random-word control at test time: the paper's own random lists (all draws), same size and document frequency as the listed words, deleted from the unseen source only
                for cond in a.rand_conds:
                    for dr in range(1,a.rand_draws+1):
                        fp=f'{a.rand_dir}/random_{cond}_draw{dr}.json'
                        if os.path.exists(fp): sets[f'random_{cond}_draw{dr}']=set(json.load(open(fp))[f])
                        else: raise FileNotFoundError(fp)
            for name,W in sets.items():
                mg,hd=predict(model,mask_text(d,W))
                rec['masked_unseen'][name]={**mask_stats(d,W),'n_words':len(W),'macro_f1':round(float(f1_score(yy,hd,average='macro')),4),'auroc':round(float(roc_auc_score(yy,mg)),4),'pred':[int(x) for x in hd],'margin':[float(np.float32(x)) for x in mg]}
        rec['seconds']=round(time.time()-t0); json.dump(rec,open(fn+'.tmp','w')); os.replace(fn+'.tmp',fn)
        print(f,seed,'epoch',rec['best_epoch'],{k:(rec[k]['macro_f1'],rec[k]['auroc']) for k in ['in_source_reference','test_unseen_source','extra_test_Alhuri']},rec.get('check',{}).get('test_unseen_source',{}).get('agreement',''),rec['seconds'],'s',flush=True)
        del model,opt,sch,scaler,best; import gc; gc.collect(); torch.cuda.empty_cache()
