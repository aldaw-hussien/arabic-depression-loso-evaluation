# Purpose : Fine-tunes one Arabic encoder under the leave-one-source-out protocol (registered runs, original text and word-removal variants).
# Inputs  : --clean, --splits, --cues, --out, --model, --folds, --seeds [--cue_removed].
# Produces: Registered encoder predictions (results/registered_runs/predictions). Main text Tables 3 and 4; Supplement Tables S7 to S11.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Fine-tune an Arabic encoder under the frozen leave-one-source-out protocol. Resumable: one JSON of predictions per (model, fold, seed, variant).
Usage: python3 finetune_loso_encoders.py --clean <clean csv> --splits split_lists.csv --cues cue_lists_per_fold.json --out <dir> --model aubmindlab/bert-base-arabertv02 --folds AraDepSu DCAT10 AMG --seeds 1 2 3 4 5 [--cue_removed] [--smoke]
Selection: epoch with the best macro-F1 on the VALIDATION part only; test/reference/Alhuri are scored only at epochs that improve validation, and the stored predictions are those of the best epoch.
Predictions are stored as (source,row_id,sha256_16,label,pred); no text is written."""
import argparse,json,os,re,time,numpy as np,pandas as pd,torch
from sklearn.metrics import f1_score
from transformers import AutoTokenizer,AutoModelForSequenceClassification,get_linear_schedule_with_warmup
ap=argparse.ArgumentParser(); ap.add_argument('--clean');ap.add_argument('--splits');ap.add_argument('--cues');ap.add_argument('--out');ap.add_argument('--model')
ap.add_argument('--folds',nargs='+',default=['AraDepSu','DCAT10','AMG']);ap.add_argument('--seeds',nargs='+',type=int,default=[1,2,3,4,5])
ap.add_argument('--cue_removed',action='store_true');ap.add_argument('--epochs',type=int,default=3);ap.add_argument('--lr',type=float,default=2e-5)
ap.add_argument('--bs',type=int,default=32);ap.add_argument('--max_len',type=int,default=128);ap.add_argument('--smoke',action='store_true');ap.add_argument('--fp16',action='store_true')
a=ap.parse_args(); os.makedirs(a.out,exist_ok=True); dev='cuda' if torch.cuda.is_available() else 'cpu'
df=pd.read_csv(a.clean,encoding='utf-8-sig'); df['text']=df.text.astype(str); sp=pd.read_csv(a.splits); cues=json.load(open(a.cues))
df['k']=list(zip(df.source,df.row_id.astype(str))); idx={k:i for i,k in enumerate(df.k)}
TOK=re.compile(r'[ء-ي]{2,}')
def part(f,p):
    s=sp[(sp.fold_test_source==f)&(sp.part==p)]; d=df.iloc[[idx[(x,str(y))] for x,y in zip(s.source,s.row_id)]].copy()
    if a.smoke: d=d.sample(min(len(d),96),random_state=0)
    if a.cue_removed: cs=set(cues[f]); d['text']=d.text.map(lambda t:TOK.sub(lambda m:'' if m.group(0).lower() in cs else m.group(0),t))
    return d
tk=AutoTokenizer.from_pretrained(a.model)
def enc(d): return tk(list(d.text),truncation=True,max_length=a.max_len,padding=True,return_tensors='pt')
@torch.no_grad()
def predict(model,d):
    model.eval(); out=[]
    for i in range(0,len(d),128):
        b=enc(d.iloc[i:i+128]); b={k:v.to(dev) for k,v in b.items()}
        with torch.autocast(dev,enabled=a.fp16 and dev=='cuda'): out.append(model(**b).logits.argmax(-1).cpu())
    return torch.cat(out).numpy()
tag=a.model.replace('/','_')+('_cueRemoved' if a.cue_removed else '')
for f in a.folds:
    P={p:part(f,p) for p in ['train','validation','in_source_reference','test_unseen_source','extra_test_Alhuri']}
    for seed in a.seeds:
        fn=f'{a.out}/{tag}__{f}__seed{seed}.json'
        if os.path.exists(fn): print('skip',fn); continue
        torch.manual_seed(seed); np.random.seed(seed); t0=time.time()
        model=AutoModelForSequenceClassification.from_pretrained(a.model,num_labels=2).to(dev)
        opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=0.01); tr=P['train'].reset_index(drop=True); n=len(tr); steps=a.epochs*((n+a.bs-1)//a.bs)
        sch=get_linear_schedule_with_warmup(opt,int(0.1*steps),steps); y=torch.tensor(tr.label_A.values)
        cw=torch.tensor(len(tr)/(2*np.bincount(tr.label_A.values)),dtype=torch.float).to(dev); lossf=torch.nn.CrossEntropyLoss(weight=cw)
        scaler=torch.cuda.amp.GradScaler(enabled=a.fp16 and dev=='cuda'); best=(-1,None,None); log=[]
        for ep in range(a.epochs):
            model.train(); perm=np.random.permutation(n)
            for i in range(0,n,a.bs):
                j=perm[i:i+a.bs]; b=enc(tr.iloc[j]); b={k:v.to(dev) for k,v in b.items()}
                with torch.autocast(dev,enabled=a.fp16 and dev=='cuda'): loss=lossf(model(**b).logits.float(),y[j].to(dev))
                opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); scaler.step(opt); scaler.update(); sch.step()
            vf=f1_score(P['validation'].label_A,predict(model,P['validation']),average='macro'); log.append({'epoch':ep+1,'validation_macro_f1':round(float(vf),4)})
            if vf>best[0]:
                preds={k:predict(model,P[k]) for k in ['in_source_reference','test_unseen_source','extra_test_Alhuri']}; best=(vf,ep+1,preds)
        rec={'model':a.model,'fold':f,'seed':seed,'cue_removed':a.cue_removed,'best_epoch':best[1],'validation_macro_f1':round(float(best[0]),4),'epoch_log':log,'hparams':{'lr':a.lr,'bs':a.bs,'max_len':a.max_len,'epochs':a.epochs,'fp16':a.fp16},'seconds':round(time.time()-t0)}
        for k,p in best[2].items():
            d=P[k]; rec[k]={'macro_f1':round(float(f1_score(d.label_A,p,average='macro')),4),'rows':[[s,r,h,int(l),int(q)] for s,r,h,l,q in zip(d.source,d.row_id,d.sha256_16_of_normalised_text,d.label_A,p)]}
        json.dump(rec,open(fn,'w')); print(f,seed,rec['best_epoch'],{k:rec[k]['macro_f1'] for k in best[2]},rec['seconds'],'s',flush=True)
        del model,opt; torch.cuda.empty_cache()
