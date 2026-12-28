# Purpose : Encoder trained on one source and tested on the other sources and on Alhuri.
# Inputs  : --clean, --splits, --out, --model, --seeds.
# Produces: Per-run files (not released); summarised by analyse_single_source.py. Tables S16 and S17.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Single-source encoder matrix of Paper Two (train on ONE source, test on the other two sources and on Alhuri), same recipe as finetune_loso_stored_scores.py.
Each source S is trained once per seed: training and validation rows are the rows of S in the train and validation parts of the first fold in which S is a training source
(the same rows the TF-IDF single-source matrix uses for the Alhuri pair); tests are every other source in full (its unseen part in its own fold) and Alhuri (that fold's extra test part).
Cross-source duplicates were removed in the cleaning, so no test text is in the training rows. Same hyper-parameters, class-weighted loss, best epoch chosen on the validation part of S only.
Resumable: one JSON per (model, training source, seed). No text is written to any output; rows hold [source,row_id,position,label,pred,margin].
Usage: python3 finetune_single_source.py --clean clean_sources_INTERNAL_not_for_release.csv --splits split_lists.csv --out <dir> --model aubmindlab/bert-base-arabertv02 --train_sources AraDepSu DCAT10 AMG --seeds 1 2 3 --fp16"""
import argparse,json,os,re,time,copy,numpy as np,pandas as pd,torch
from sklearn.metrics import f1_score,roc_auc_score
from transformers import AutoTokenizer,AutoModelForSequenceClassification,get_linear_schedule_with_warmup
ap=argparse.ArgumentParser(); ap.add_argument('--clean');ap.add_argument('--splits');ap.add_argument('--cues',default=None);ap.add_argument('--out');ap.add_argument('--model')
ap.add_argument('--folds',nargs='+',default=['AraDepSu','DCAT10','AMG']);ap.add_argument('--seeds',nargs='+',type=int,default=[1,2,3,4,5])
ap.add_argument('--epochs',type=int,default=3);ap.add_argument('--lr',type=float,default=2e-5);ap.add_argument('--bs',type=int,default=32);ap.add_argument('--max_len',type=int,default=128)
ap.add_argument('--train_sources',nargs='+',default=['AraDepSu','DCAT10','AMG']);ap.add_argument('--smoke',action='store_true');ap.add_argument('--fp16',action='store_true');ap.add_argument('--mask_eval',action='store_true');ap.add_argument('--check_dir',default=None);ap.add_argument('--rand_dir',default=None)
a=ap.parse_args(); os.makedirs(a.out,exist_ok=True); dev='cuda' if torch.cuda.is_available() else 'cpu'
df=pd.read_csv(a.clean,encoding='utf-8-sig'); df['text']=df.text.astype(str); sp=pd.read_csv(a.splits)
df['k']=list(zip(df.source,df.row_id.astype(str))); idx={k:i for i,k in enumerate(df.k)}
cues=json.load(open(a.cues)) if (a.mask_eval and a.cues) else None
TOK=re.compile(r'[\u0621-\u064A]{2,}')   # the paper's word definition (same as finetune_loso_encoders.py and the cue-list builder)
def mask_text(d,S): return d.text.map(lambda t:TOK.sub(lambda m:'' if m.group(0) in S else m.group(0),t))
def part(f,p):
    s=sp[(sp.fold_test_source==f)&(sp.part==p)]; d=df.iloc[[idx[(x,str(y))] for x,y in zip(s.source,s.row_id)]].copy()
    if a.smoke: d=d.sample(min(len(d),96),random_state=0)
    return d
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
LOSO=['AraDepSu','DCAT10','AMG']
EXPECTED_N={'AraDepSu':16075,'DCAT10':7918,'AMG':2454}   # the training sizes of the TF-IDF single-source matrix
def part_src(f,p,src): d=part(f,p); return d[d.source==src]
for S in a.train_sources:
    f1=[x for x in LOSO if x!=S][0]
    tr=part_src(f1,'train',S).reset_index(drop=True); va=part_src(f1,'validation',S)
    if not a.smoke: assert len(tr)==EXPECTED_N[S],(S,len(tr),'training size differs from the TF-IDF single-source matrix')
    tests={T:part(T,'test_unseen_source') for T in LOSO if T!=S}; tests['Alhuri']=part(f1,'extra_test_Alhuri')
    for seed in a.seeds:
        fn=f'{a.out}/{tag}__single__{S}__seed{seed}.json'
        if os.path.exists(fn):
            old=json.load(open(fn))
            if old.get('hparams')!={'lr':a.lr,'bs':a.bs,'max_len':a.max_len,'epochs':a.epochs,'fp16':a.fp16} or old.get('smoke',False)!=a.smoke or (not a.smoke and old.get('n_train')!=EXPECTED_N[S]): raise SystemExit('STALE '+fn+' made with other settings or as a smoke run; move it aside')
            print('skip',fn); continue
        torch.manual_seed(seed); np.random.seed(seed); t0=time.time()
        model=AutoModelForSequenceClassification.from_pretrained(a.model,num_labels=2).to(dev)
        opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=0.01); n=len(tr); steps=a.epochs*((n+a.bs-1)//a.bs)
        sch=get_linear_schedule_with_warmup(opt,int(0.1*steps),steps); y=torch.tensor(tr.label_A.values)
        cw=torch.tensor(len(tr)/(2*np.bincount(tr.label_A.values)),dtype=torch.float).to(dev); lossf=torch.nn.CrossEntropyLoss(weight=cw)
        scaler=torch.cuda.amp.GradScaler(enabled=a.fp16 and dev=='cuda'); best=(-1,None,None); log=[]
        for ep in range(a.epochs):
            model.train(); perm=np.random.permutation(n); tl=0.0
            for i in range(0,n,a.bs):
                j=perm[i:i+a.bs]; b=enc(tr.text.iloc[j]); b={k:v.to(dev) for k,v in b.items()}
                with torch.autocast(dev,enabled=a.fp16 and dev=='cuda'): loss=lossf(model(**b).logits.float(),y[j].to(dev))
                opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); scaler.step(opt); scaler.update(); sch.step(); tl+=float(loss.detach())*len(j)
            vm_,vh_=predict(model,va.text); vf=f1_score(va.label_A,vh_,average='macro')
            log.append({'epoch':ep+1,'train_loss':round(tl/n,5),'validation_macro_f1':round(float(vf),4),'validation_auroc':round(float(roc_auc_score(va.label_A,vm_)),4) if len(set(va.label_A))>1 else None})
            if vf>best[0]: best=(vf,ep+1,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
        model.load_state_dict(best[2]); rec={'model':a.model,'train_source':S,'train_rows_from_fold':f1,'n_train':int(n),'seed':seed,'best_epoch':best[1],'validation_macro_f1':round(float(best[0]),4),'epoch_log':log,'smoke':bool(a.smoke),
            'hparams':{'lr':a.lr,'bs':a.bs,'max_len':a.max_len,'epochs':a.epochs,'fp16':a.fp16},'row_fields':['source','row_id','position','label','pred','margin']}
        for T,d in tests.items():
            mg,hd=predict(model,d.text); yy=d.label_A.values
            rec[T]={'macro_f1':round(float(f1_score(yy,hd,average='macro')),4),'auroc':round(float(roc_auc_score(yy,mg)),4),
                    'rows':[[s,r,i,int(l),int(q),float(np.float32(p))] for i,(s,r,l,q,p) in enumerate(zip(d.source,d.row_id,yy,hd,mg))]}
        rec['seconds']=round(time.time()-t0); json.dump(rec,open(fn+'.tmp','w')); os.replace(fn+'.tmp',fn)
        print(S,seed,'n_train',n,'epoch',rec['best_epoch'],{T:(rec[T]['macro_f1'],rec[T]['auroc']) for T in tests},rec['seconds'],'s',flush=True)
        del model,opt,sch,scaler,best; import gc; gc.collect(); torch.cuda.empty_cache()
