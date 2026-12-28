# Purpose : MARBERT trained and tested within one source (ceiling), storing scores.
# Inputs  : --clean, --splits, --out, --model, --source, --seeds.
# Produces: results/stored_scores/in_source_ceiling_MARBERT/*. Table S33.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""In-source ceiling for Paper Two: an encoder trained AND tested within one source (no source is held out).
Same protocol as the registered runs (hyper-parameters, class-weighted loss, 3 epochs, best epoch chosen on the VALIDATION part only, fp16 autocast, same seeds convention).
Data: for source S the rows of S in the train / validation / in_source_reference parts of the split lists, taken from ONE fold that contains S
(AraDepSu from the DCAT10 fold, DCAT10 from the AMG fold, AMG from the AraDepSu fold), so the three parts are disjoint by the split design. No row of another source is used.
Stored per (model, source, seed): macro-F1 and AUROC on the in-source reference part, hard predictions and logit margins as numbers only (no text is written).
Resumable: one JSON per (model, source, seed); existing files are skipped.
Usage: python3 finetune_in_source_ceiling.py --clean clean_sources_INTERNAL_not_for_release.csv --splits split_lists.csv --out <dir> --model UBC-NLP/MARBERT --sources AraDepSu DCAT10 AMG --seeds 1 --fp16 [--smoke]"""
import argparse,json,os,time,numpy as np,pandas as pd,torch
from sklearn.metrics import f1_score,roc_auc_score
from transformers import AutoTokenizer,AutoModelForSequenceClassification,get_linear_schedule_with_warmup
ap=argparse.ArgumentParser(); ap.add_argument('--clean');ap.add_argument('--splits');ap.add_argument('--out');ap.add_argument('--model')
ap.add_argument('--sources',nargs='+',default=['AraDepSu','DCAT10','AMG']);ap.add_argument('--seeds',nargs='+',type=int,default=[1])
ap.add_argument('--epochs',type=int,default=3);ap.add_argument('--lr',type=float,default=2e-5);ap.add_argument('--bs',type=int,default=32);ap.add_argument('--max_len',type=int,default=128)
ap.add_argument('--smoke',action='store_true');ap.add_argument('--fp16',action='store_true')
a=ap.parse_args(); os.makedirs(a.out,exist_ok=True); dev='cuda' if torch.cuda.is_available() else 'cpu'
FOLD_OF={'AraDepSu':'DCAT10','DCAT10':'AMG','AMG':'AraDepSu'}   # the fold that contains the source (never the fold that holds it out)
df=pd.read_csv(a.clean,encoding='utf-8-sig'); df['text']=df.text.astype(str); sp=pd.read_csv(a.splits)
df['k']=list(zip(df.source,df.row_id.astype(str))); idx={k:i for i,k in enumerate(df.k)}
def part(S,p):
    s=sp[(sp.fold_test_source==FOLD_OF[S])&(sp.part==p)&(sp.source==S)]; d=df.iloc[[idx[(x,str(y))] for x,y in zip(s.source,s.row_id)]].copy()
    if a.smoke: d=d.sample(min(len(d),96),random_state=0)
    return d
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
for S in a.sources:
    P={p:part(S,p) for p in ['train','validation','in_source_reference']}
    for seed in a.seeds:
        fn=f'{a.out}/{tag}__in_source_ceiling__{S}__seed{seed}.json'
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
        rec={'model':a.model,'source':S,'fold_used':FOLD_OF[S],'seed':seed,'best_epoch':best[1],'validation_macro_f1':round(float(best[0]),4),'epoch_log':log,
            'sizes':{p:int(len(P[p])) for p in P},'train_positive_share':round(float(np.mean(tr.label_A.values)),5),'smoke':bool(a.smoke),
            'env':{'torch':torch.__version__,'device':(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'),'transformers':__import__('transformers').__version__},
            'hparams':{'lr':a.lr,'bs':a.bs,'max_len':a.max_len,'epochs':a.epochs,'fp16':a.fp16},'row_fields':['source','row_id','position','label','pred','margin']}
        d=P['in_source_reference']; mg,hd=predict(model,d.text); yy=d.label_A.values
        rec['in_source_reference']={'macro_f1':round(float(f1_score(yy,hd,average='macro')),4),'auroc':round(float(roc_auc_score(yy,mg)),4),
            'rows':[[s,r,i,int(l),int(q),float(np.float32(p))] for i,(s,r,l,q,p) in enumerate(zip(d.source,d.row_id,yy,hd,mg))]}
        rec['seconds']=round(time.time()-t0); json.dump(rec,open(fn+'.tmp','w')); os.replace(fn+'.tmp',fn)
        print(S,seed,'epoch',rec['best_epoch'],rec['in_source_reference']['macro_f1'],rec['in_source_reference']['auroc'],rec['seconds'],'s',flush=True)
        del model,opt,sch,scaler,best; import gc; gc.collect(); torch.cuda.empty_cache()
