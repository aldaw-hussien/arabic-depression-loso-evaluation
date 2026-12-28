# Purpose : MARBERT retrained without the clinical terms or the 50 listed words, storing scores.
# Inputs  : --clean, --splits, --cues, --out, --model.
# Produces: results/stored_scores/removal_retrained_MARBERT/*. Table S34, Figure S7.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Removal with retraining, storing scores, for Paper Two: the fold-specific word list (clinical terms, or the full 50-word first list) is deleted from EVERY part (train, validation, in-source reference, unseen source) before the encoder is trained and scored.
Same protocol as the registered runs (hyper-parameters, class-weighted loss, 3 epochs, best epoch chosen on the VALIDATION part only, fp16 autocast) and the same word definition and deletion as the registered cue-removal runs (the paper's word regular expression; every token equal to a listed word is deleted).
Stored per (model, fold, word set, seed): macro-F1 and AUROC on the in-source reference part and the unseen source, hard predictions and logit margins as numbers only (no text is written).
Resumable: one JSON per (model, fold, word set, seed); existing files are skipped.
Usage: python3 finetune_removal_retrained.py --clean clean_sources_INTERNAL_not_for_release.csv --splits split_lists.csv --out <dir> --model UBC-NLP/MARBERT --cues cue_lists_per_fold.json --folds AraDepSu DCAT10 AMG --sets clinical all_listed --seeds 1 --fp16 [--smoke]"""
import argparse,json,os,re,time,numpy as np,pandas as pd,torch
from sklearn.metrics import f1_score,roc_auc_score
from transformers import AutoTokenizer,AutoModelForSequenceClassification,get_linear_schedule_with_warmup
ap=argparse.ArgumentParser(); ap.add_argument('--clean');ap.add_argument('--splits');ap.add_argument('--out');ap.add_argument('--model')
ap.add_argument('--cues');ap.add_argument('--folds',nargs='+',default=['AraDepSu','DCAT10','AMG']);ap.add_argument('--sets',nargs='+',default=['clinical','all_listed']);ap.add_argument('--seeds',nargs='+',type=int,default=[1])
ap.add_argument('--epochs',type=int,default=3);ap.add_argument('--lr',type=float,default=2e-5);ap.add_argument('--bs',type=int,default=32);ap.add_argument('--max_len',type=int,default=128)
ap.add_argument('--smoke',action='store_true');ap.add_argument('--fp16',action='store_true')
a=ap.parse_args(); os.makedirs(a.out,exist_ok=True); dev='cuda' if torch.cuda.is_available() else 'cpu'
cues=json.load(open(a.cues)); TOK=re.compile(r'[\u0621-\u064A]{2,}')   # the paper's word definition
df=pd.read_csv(a.clean,encoding='utf-8-sig'); df['text']=df.text.astype(str); sp=pd.read_csv(a.splits)
df['k']=list(zip(df.source,df.row_id.astype(str))); idx={k:i for i,k in enumerate(df.k)}
def part(f,p,W):
    s=sp[(sp.fold_test_source==f)&(sp.part==p)]; d=df.iloc[[idx[(x,str(y))] for x,y in zip(s.source,s.row_id)]].copy()
    if a.smoke: d=d.sample(min(len(d),96),random_state=0)
    d['text']=d.text.map(lambda t:TOK.sub(lambda m:'' if m.group(0) in W else m.group(0),t)); return d
tk=AutoTokenizer.from_pretrained(a.model)
def enc(texts): return tk(list(texts),truncation=True,max_length=a.max_len,padding=True,return_tensors='pt')
@torch.no_grad()
def predict(model,texts):
    model.eval(); H=[]; M=[]; texts=list(texts)
    for i in range(0,len(texts),128):
        b=enc(texts[i:i+128]); b={k:v.to(dev) for k,v in b.items()}
        with torch.autocast(dev,enabled=a.fp16 and dev=='cuda'): lg=model(**b).logits
        lg=torch.nan_to_num(lg.float(),nan=0.0,posinf=30.0,neginf=-30.0); H.append(lg.argmax(-1).cpu()); M.append((lg[:,1]-lg[:,0]).cpu())
    return torch.cat(M).numpy().astype(np.float64),torch.cat(H).numpy()
tag=a.model.replace('/','_')
for f,setname in [(f,w) for f in a.folds for w in a.sets]:
    W=set(cues[f][setname]); assert len(W)>0
    P={p:part(f,p,W) for p in ['train','validation','in_source_reference','test_unseen_source']}
    for seed in a.seeds:
        fn=f'{a.out}/{tag}__removal_retrained__{setname}__{f}__seed{seed}.json'
        if os.path.exists(fn):
            old=json.load(open(fn))
            if old.get('hparams',{}).get('lr')!=a.lr or old.get('smoke',False)!=a.smoke: raise SystemExit('STALE '+fn+' was made with other settings or as a smoke run; move it aside')
            print('skip',fn); continue
        torch.manual_seed(seed); np.random.seed(seed); t0=time.time()
        model=AutoModelForSequenceClassification.from_pretrained(a.model,num_labels=2).to(dev)
        opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=0.01); tr=P['train'].reset_index(drop=True); n=len(tr); steps=a.epochs*((n+a.bs-1)//a.bs)
        sch=get_linear_schedule_with_warmup(opt,int(0.1*steps),steps); y=torch.tensor(tr.label_A.values)
        cw=torch.tensor(len(tr)/(2*np.bincount(tr.label_A.values)),dtype=torch.float).to(dev); lossf=torch.nn.CrossEntropyLoss(weight=cw)
        scaler=torch.cuda.amp.GradScaler(enabled=a.fp16 and dev=='cuda'); best=(-1,None,None); log=[]
        for ep in range(a.epochs):
            model.train(); perm=np.random.permutation(n); tl=0.0
            for i in range(0,n,a.bs):
                j=perm[i:i+a.bs]; b=enc(tr.text.iloc[j]); b={k:v.to(dev) for k,v in b.items()}
                with torch.autocast(dev,enabled=a.fp16 and dev=='cuda'): loss=lossf(model(**b).logits.float(),y[j].to(dev))
                opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); scaler.step(opt); scaler.update(); sch.step(); tl+=float(loss.detach())*len(j)
            vm_,vh_=predict(model,P['validation'].text); vf=f1_score(P['validation'].label_A,vh_,average='macro')
            log.append({'epoch':ep+1,'train_loss':round(tl/n,5),'validation_macro_f1':round(float(vf),4),'validation_auroc':round(float(roc_auc_score(P['validation'].label_A,vm_)),4)})
            if vf>best[0]: best=(vf,ep+1,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
        model.load_state_dict(best[2])
        rec={'model':a.model,'fold':f,'word_set':setname,'n_words':len(W),'seed':seed,'best_epoch':best[1],'validation_macro_f1':round(float(best[0]),4),'epoch_log':log,
            'sizes':{p:int(len(P[p])) for p in P},'train_positive_share':round(float(np.mean(tr.label_A.values)),5),'smoke':bool(a.smoke),
            'env':{'torch':torch.__version__,'device':(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'),'transformers':__import__('transformers').__version__},
            'hparams':{'lr':a.lr,'bs':a.bs,'max_len':a.max_len,'epochs':a.epochs,'fp16':a.fp16},'row_fields':['source','row_id','position','label','pred','margin']}
        for k in ['in_source_reference','test_unseen_source']:
            d=P[k]; mg,hd=predict(model,d.text); yy=d.label_A.values
            rec[k]={'macro_f1':round(float(f1_score(yy,hd,average='macro')),4),'auroc':round(float(roc_auc_score(yy,mg)),4),
                'rows':[[s_,r,i,int(l),int(q),float(np.float32(p))] for i,(s_,r,l,q,p) in enumerate(zip(d.source,d.row_id,yy,hd,mg))]}
        rec['seconds']=round(time.time()-t0); json.dump(rec,open(fn+'.tmp','w')); os.replace(fn+'.tmp',fn)
        print(f,setname,seed,'epoch',rec['best_epoch'],{k:(rec[k]['macro_f1'],rec[k]['auroc']) for k in ['in_source_reference','test_unseen_source']},rec['seconds'],'s',flush=True)
        del model,opt,sch,scaler,best; import gc; gc.collect(); torch.cuda.empty_cache()
