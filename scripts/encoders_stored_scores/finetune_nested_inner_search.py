# Purpose : Inner loop of the nested search over training settings (leave-one-training-source-out).
# Inputs  : --clean, --splits, --out, --model.
# Produces: Per-run files (not released). Table S28 and Figure S5.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""NESTED HYPER-PARAMETER CHECK, INNER LOOP (extra experiment).
Question answered (reviewer question): would a selection among settings made with the TRAINING SOURCES ONLY, by leave-one-training-source-out, have chosen something other than the default?
For every outer fold f (held-out source) the training part has two sources. Inner fold h: train on the other training source only (its rows of the 'train' part, epoch chosen on its rows of the 'validation' part, exactly as in the main protocol),
score on the rows of source h that sit in the outer 'train' part. The outer validation/reference/test/Alhuri parts and the held-out source are NEVER read as data for these runs (only the split list is read).
Settings (same six settings as the exploratory setting comparison): default (lr 2e-5, 3 epochs, len 128), lr1e5, lr3e5, lr5e5, ep5, len256. One seed (default 1) per cell: 3 outer x 2 inner x 6 settings = 36 runs per encoder.
Resumable: one JSON per (model, fold, inner source, setting, seed); existing files are skipped. No text is written. Class-weighted loss, AdamW wd 0.01, warm-up 10%, batch 32, fp16, as in finetune_loso_stored_scores.py.
Usage: python3 finetune_nested_inner_search.py --clean <clean csv> --splits split_lists.csv --out <dir> --model <hf id> [--folds AraDepSu DCAT10 AMG] [--settings default lr1e5 ...] [--seeds 1] [--smoke]"""
import argparse,json,os,time,numpy as np,pandas as pd,torch
from sklearn.metrics import f1_score,roc_auc_score
from transformers import AutoTokenizer,AutoModelForSequenceClassification,get_linear_schedule_with_warmup
SET={'default':dict(lr=2e-5,epochs=3,max_len=128),'lr1e5':dict(lr=1e-5,epochs=3,max_len=128),'lr3e5':dict(lr=3e-5,epochs=3,max_len=128),'lr5e5':dict(lr=5e-5,epochs=3,max_len=128),'ep5':dict(lr=2e-5,epochs=5,max_len=128),'len256':dict(lr=2e-5,epochs=3,max_len=256)}
ap=argparse.ArgumentParser();ap.add_argument('--clean');ap.add_argument('--splits');ap.add_argument('--out');ap.add_argument('--model')
ap.add_argument('--folds',nargs='+',default=['AraDepSu','DCAT10','AMG']);ap.add_argument('--settings',nargs='+',default=list(SET));ap.add_argument('--seeds',nargs='+',type=int,default=[1]);ap.add_argument('--bs',type=int,default=32);ap.add_argument('--smoke',action='store_true');ap.add_argument('--fp16',action='store_true')
a=ap.parse_args();os.makedirs(a.out,exist_ok=True);dev='cuda' if torch.cuda.is_available() else 'cpu'
for s_ in a.settings: assert s_ in SET,s_
df=pd.read_csv(a.clean,encoding='utf-8-sig');df['text']=df.text.astype(str);sp=pd.read_csv(a.splits);df['k']=list(zip(df.source,df.row_id.astype(str)));idx={k:i for i,k in enumerate(df.k)}
def rows(f,p,src=None,keep=True):
    s=sp[(sp.fold_test_source==f)&(sp.part==p)]
    if src is not None: s=s[(s.source==src) if keep else (s.source!=src)]
    d=df.iloc[[idx[(x,str(y))] for x,y in zip(s.source,s.row_id)]].copy()
    return d.sample(min(len(d),96),random_state=0) if a.smoke else d
tag=a.model.replace('/','_')+('__SMOKE' if a.smoke else ''); tk=AutoTokenizer.from_pretrained(a.model)
@torch.no_grad()
def predict(model,texts,ml):
    model.eval();H=[];M=[];texts=list(texts)
    for i in range(0,len(texts),128):
        b=tk(texts[i:i+128],truncation=True,max_length=ml,padding=True,return_tensors='pt');b={k:v.to(dev) for k,v in b.items()}
        with torch.autocast(dev,enabled=a.fp16 and dev=='cuda'): lg=model(**b).logits
        lg=torch.nan_to_num(lg.float(),nan=0.0,posinf=30.0,neginf=-30.0);H.append(lg.argmax(-1).cpu());M.append((lg[:,1]-lg[:,0]).cpu())
    return torch.cat(M).numpy().astype(np.float64),torch.cat(H).numpy()
for f in a.folds:
    srcs=sorted(sp[(sp.fold_test_source==f)&(sp.part=='train')].source.unique()); assert len(srcs)==2,(f,srcs)
    for h in srcs:   # h = the training source held out in this inner fold
        tr=rows(f,'train',h,keep=False).reset_index(drop=True); va=rows(f,'validation',h,keep=False); te=rows(f,'train',h,keep=True)
        assert set(tr.source)!={h} and h not in set(tr.source) and h not in set(va.source)
        for name in a.settings:
            hp=SET[name]
            for seed in a.seeds:
                fn=f'{a.out}/{tag}__nested__{f}__inner-{h}__{name}__seed{seed}.json'
                if os.path.exists(fn):
                    old=json.load(open(fn))
                    if old.get('smoke',False)!=a.smoke or old.get('hparams',{}).get('lr')!=hp['lr'] or old.get('hparams',{}).get('epochs')!=hp['epochs'] or old.get('hparams',{}).get('max_len')!=hp['max_len']: raise SystemExit('STALE '+fn+' was made with other settings or as a smoke run; move it aside')
                    print('skip',fn);continue
                torch.manual_seed(seed);np.random.seed(seed);t0=time.time();n=len(tr);steps=hp['epochs']*((n+a.bs-1)//a.bs)
                model=AutoModelForSequenceClassification.from_pretrained(a.model,num_labels=2).to(dev);opt=torch.optim.AdamW(model.parameters(),lr=hp['lr'],weight_decay=0.01);sch=get_linear_schedule_with_warmup(opt,int(0.1*steps),steps)
                y=torch.tensor(tr.label_A.values);cw=torch.tensor(n/(2*np.bincount(tr.label_A.values)),dtype=torch.float).to(dev);lossf=torch.nn.CrossEntropyLoss(weight=cw)
                scaler=torch.cuda.amp.GradScaler(enabled=a.fp16 and dev=='cuda');best=(-1,None,None)
                for ep in range(hp['epochs']):
                    model.train();perm=np.random.permutation(n)
                    for i in range(0,n,a.bs):
                        j=perm[i:i+a.bs];b=tk(list(tr.text.iloc[j]),truncation=True,max_length=hp['max_len'],padding=True,return_tensors='pt');b={k:v.to(dev) for k,v in b.items()}
                        with torch.autocast(dev,enabled=a.fp16 and dev=='cuda'): loss=lossf(model(**b).logits.float(),y[j].to(dev))
                        opt.zero_grad();scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);scaler.step(opt);scaler.update();sch.step()
                    _,vh=predict(model,va.text,hp['max_len']);vf=f1_score(va.label_A,vh,average='macro')
                    if vf>best[0]: best=(vf,ep+1,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
                model.load_state_dict(best[2]);mg,hd=predict(model,te.text,hp['max_len']);yy=te.label_A.values
                rec={'model':a.model,'outer_fold':f,'inner_heldout_source':h,'inner_train_source':[s for s in srcs if s!=h][0],'setting':name,'seed':seed,'hparams':{**hp,'bs':a.bs,'fp16':a.fp16},'best_epoch':best[1],'inner_validation_macro_f1':round(float(best[0]),4),
                     'n_train':int(n),'n_inner_test':int(len(te)),'inner_test_positive_share':round(float(yy.mean()),4),'inner_test_macro_f1':round(float(f1_score(yy,hd,average='macro')),4),'inner_test_auroc':round(float(roc_auc_score(yy,mg)),4),'smoke':bool(a.smoke),
                     'env':{'torch':torch.__version__,'device':(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'),'transformers':__import__('transformers').__version__},'seconds':round(time.time()-t0)}
                json.dump(rec,open(fn+'.tmp','w'));os.replace(fn+'.tmp',fn);print(f,h,name,seed,rec['inner_test_macro_f1'],rec['inner_test_auroc'],rec['seconds'],'s',flush=True)
                del model,opt,sch,scaler,best;import gc;gc.collect();torch.cuda.empty_cache()
