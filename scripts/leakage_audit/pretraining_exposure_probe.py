# Purpose : Indirect probe of pretraining exposure (masked-token loss in original versus word-shuffled order).
# Inputs  : --clean, --out.
# Produces: results/pretraining_exposure_probe/*.csv. Figure S3.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Pretraining-exposure probe for the three encoders (screening, not proof). CPU is enough (GPU optional).
Idea: a text the encoder saw during pretraining tends to be predicted better by its masked-language-model head in its
original word order than in a word-shuffled copy, more than for text it never saw. For each model and each source we
compute the masked-token loss (15% of tokens masked, K passes, fixed seed) on a fixed random sample of texts, once in
original order and once word-shuffled, and report the mean advantage = loss(shuffled) - loss(original), with a bootstrap
interval. A source whose advantage stands out from the others (and from Alhuri) would be a flag; similar values mean no
evidence of unusual exposure. Never prints or saves text; per-text losses (PRIVATE) hold only numbers.
Usage: python pretraining_exposure_probe.py --clean <clean csv> --out <dir> [--n 800] [--k 3] [--smoke] [--backend test]
Needs: pip install transformers torch   (models are public; no data leaves the machine)
"""
import argparse,json,os,re,unicodedata as U
import numpy as np,pandas as pd
ap=argparse.ArgumentParser()
ap.add_argument('--clean',required=True);ap.add_argument('--out',required=True)
ap.add_argument('--n',type=int,default=800);ap.add_argument('--k',type=int,default=3);ap.add_argument('--smoke',action='store_true')
ap.add_argument('--backend',default='hf',choices=['hf','test']);ap.add_argument('--batch',type=int,default=32)
a=ap.parse_args(); os.makedirs(a.out,exist_ok=True)
if a.smoke: a.n=60;a.k=1
MODELS=['aubmindlab/bert-base-arabertv02','UBC-NLP/MARBERT','CAMeL-Lab/bert-base-arabic-camelbert-mix']
SOURCES=['AraDepSu','DCAT10','AMG','Alhuri']
TASH=re.compile('[\u064B-\u0670\u06D6-\u06ED\u0640]')
def norm(s):
    s=U.normalize('NFKC',str(s).replace('_x000D_','\r').replace('\\n','\n')); s=TASH.sub('',s); s=re.sub(r'https?://\S+|@\w+|#',' ',s); return re.sub(r'\s+',' ',s).strip()
df=pd.read_csv(a.clean,encoding='utf-8-sig'); df['row_id']=df.row_id.astype(str); df['t']=df.text.astype(str).map(norm)
df=df[df.t.str.split().str.len()>=4]   # at least four words so that shuffling means something
rng=np.random.RandomState(20260101); samp={}
for s in SOURCES:
    d=df[df.source==s]; samp[s]=d.sample(min(a.n,len(d)),random_state=7).reset_index(drop=True)
def shuffled(t,i):
    w=t.split(); np.random.RandomState(1000+i).shuffle(w); return ' '.join(w)
def make_scorer(name):
    if a.backend=='test':  # offline stand-in for plumbing tests only
        def f(texts,seed): r=np.random.RandomState(seed); return np.array([3+r.rand()+0.0005*len(t) for t in texts])
        return f
    import torch; from transformers import AutoTokenizer,AutoModelForMaskedLM
    tok=AutoTokenizer.from_pretrained(name); m=AutoModelForMaskedLM.from_pretrained(name).eval(); dev='cuda' if torch.cuda.is_available() else 'cpu'; m.to(dev)
    def f(texts,seed):
        g=torch.Generator().manual_seed(seed); out=[]
        for i in range(0,len(texts),a.batch):
            enc=tok(texts[i:i+a.batch],return_tensors='pt',padding=True,truncation=True,max_length=96)
            ids=enc['input_ids']; att=enc['attention_mask']; special=torch.zeros_like(ids,dtype=torch.bool)
            for sid in tok.all_special_ids: special|=(ids==sid)
            cand=(att.bool())&(~special); pr=torch.rand(ids.shape,generator=g); mask=cand&(pr<0.15)
            none=mask.sum(1)==0   # make sure every text has at least one masked token
            for r in torch.where(none)[0].tolist():
                c=torch.where(cand[r])[0]
                if len(c): mask[r,c[torch.randint(len(c),(1,),generator=g)]]=True
            lab=ids.clone(); lab[~mask]=-100; inp=ids.clone(); inp[mask]=tok.mask_token_id
            with torch.no_grad(): lg=m(input_ids=inp.to(dev),attention_mask=att.to(dev)).logits.float().cpu()
            ls=torch.nn.functional.cross_entropy(lg.transpose(1,2),lab,ignore_index=-100,reduction='none')
            out+= (ls.sum(1)/mask.sum(1).clamp(min=1)).tolist()
        return np.array(out)
    return f
def boot(x,B=1000):
    r=np.random.RandomState(20260101); m=[x[r.randint(len(x),size=len(x))].mean() for _ in range(B)]; return np.percentile(m,[2.5,97.5])
rows=[]
for name in MODELS:
    short=name.split("/")[-1]
    for s in SOURCES:   # reuse an earlier finished per-text file (same sample, same seeds): add lengths, rebuild its summary row
        rf=f'{a.out}/row_{short}_{s}.json'; pf=f'{a.out}/probe_{short}_{s}_PRIVATE.csv'
        if os.path.exists(pf) and not os.path.exists(rf):
            old=pd.read_csv(pf,dtype={'row_id':str})
            if len(old)==len(samp[s]) and (old.row_id.values==samp[s].row_id.values).all():
                t=samp[s].t.tolist(); lo=old.loss_original.values; ls=old.loss_shuffled.values; adv=ls-lo; ci=boot(adv)
                r={'model':name,'source':s,'n':len(t),'loss_original':round(float(lo.mean()),4),'loss_shuffled':round(float(ls.mean()),4),'advantage':round(float(adv.mean()),4),'ci_low':round(float(ci[0]),4),'ci_high':round(float(ci[1]),4),'share_texts_advantage_gt0':round(float((adv>0).mean()),3)}
                old['n_words']=[len(x.split()) for x in t]; old['n_chars']=[len(x) for x in t]; old=old[['source','row_id','n_words','n_chars','loss_original','loss_shuffled']]
                old.to_csv(pf,index=False); json.dump(r,open(rf,'w')); print('reused',short,s,flush=True)
    todo=[s for s in SOURCES if not os.path.exists(f'{a.out}/row_{short}_{s}.json')]
    if todo: sc=make_scorer(name)
    print('model',name,'todo',todo,flush=True)
    for s in SOURCES:
        rf=f'{a.out}/row_{name.split("/")[-1]}_{s}.json'
        if s not in todo:
            rows.append(json.load(open(rf))); continue
        t=samp[s].t.tolist(); sh=[shuffled(x,i) for i,x in enumerate(t)]
        lo=np.mean([sc(t,100+k) for k in range(a.k)],axis=0); ls=np.mean([sc(sh,100+k) for k in range(a.k)],axis=0)
        adv=ls-lo; ci=boot(adv)
        rows.append({'model':name,'source':s,'n':len(t),'loss_original':round(lo.mean(),4),'loss_shuffled':round(ls.mean(),4),'advantage':round(adv.mean(),4),'ci_low':round(ci[0],4),'ci_high':round(ci[1],4),'share_texts_advantage_gt0':round(float((adv>0).mean()),3)})
        json.dump({k:(float(v) if hasattr(v,'item') else v) for k,v in rows[-1].items()},open(rf,'w'))
        pd.DataFrame({'source':s,'row_id':samp[s].row_id,'n_words':[len(x.split()) for x in t],'n_chars':[len(x) for x in t],'loss_original':lo.round(4),'loss_shuffled':ls.round(4)}).to_csv(f'{a.out}/probe_{name.split("/")[-1]}_{s}_PRIVATE.csv',index=False)
        print(rows[-1],flush=True)
pd.DataFrame(rows).to_csv(f'{a.out}/pretrain_probe.csv',index=False); print('done')
