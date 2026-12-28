# Purpose : Zero-shot classification of every text with Qwen3-8B (fixed prompt, greedy decoding).
# Inputs  : --mode dev|test, cleaned file, split list, prompt (results/zero_shot_llm/prompt.txt).
# Produces: results/zero_shot_llm/llm_predictions_*.jsonl. Table 3 (language-model rows), Table S2.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Zero-shot LLM baseline for the leave-one-source-out study. No fine-tuning, no training data.
Modes:
  --mode dev : prompt development on a small sample drawn ONLY from the validation parts of split_lists.csv (seed 20260101; 33 texts per source x label).
  --mode test: every text of the four sources (AraDepSu, DCAT10, AMG, Alhuri), scored once; dev-sample texts are flagged 'dev' so they can be excluded.
Decoding: greedy (do_sample=False, i.e. temperature 0), max_new_tokens=3, thinking disabled. Answer rule: first character '1' -> 1, '0' -> 0; anything else is UNPARSEABLE and is scored as 0 and counted.
Output: JSON lines (source,row_id,label_A,pred,parseable,dev). No text and no text hash is written.
Usage: python3 llm_zero_shot.py --clean <clean csv> --splits split_lists.csv --prompt prompt_v1.txt --model Qwen/Qwen3-8B --mode dev|test --out <file.jsonl> [--bs 16] [--dry]"""
import argparse,json,os,time,numpy as np,pandas as pd
from sklearn.metrics import f1_score
ap=argparse.ArgumentParser()
for k in ('clean','splits','prompt','model','mode','out'): ap.add_argument('--'+k,required=True)
ap.add_argument('--bs',type=int,default=32); ap.add_argument('--dry',action='store_true'); ap.add_argument('--max_tokens',type=int,default=256)
a=ap.parse_args()
df=pd.read_csv(a.clean,encoding='utf-8-sig'); df['text']=df.text.astype(str); sp=pd.read_csv(a.splits,dtype={'row_id':str}); df['row_id']=df.row_id.astype(str)
va=sp[sp.part=='validation'].drop_duplicates(['source','row_id'])
dev=pd.concat([g.sample(min(len(g),33),random_state=20260101) for _,g in df.merge(va[['source','row_id']],on=['source','row_id']).groupby(['source','label_A'])])
devkeys=set(zip(dev.source,dev.row_id))
d=dev if a.mode=='dev' else df
d=d.reset_index(drop=True); d['dev']=[(s,r) in devkeys for s,r in zip(d.source,d.row_id)]
T=open(a.prompt,encoding='utf-8').read()
def parse(s):
    s=s.strip(); return (int(s[0]),True) if s[:1] in '01' else (0,False)
done=set()
if os.path.exists(a.out):
    for l in open(a.out): r=json.loads(l); done.add((r['source'],r['row_id']))
todo=d[[ (s,r) not in done for s,r in zip(d.source,d.row_id)]]
todo=todo.assign(_n=todo.text.str.len()).sort_values('_n',kind='stable').drop(columns='_n')  # shorter texts first: less padding, faster; order has no effect on the answers
print('mode',a.mode,'total',len(d),'todo',len(todo),'dev texts',int(d.dev.sum()),flush=True)
if a.dry: print(parse('1'),parse(' 0.'),parse('maybe')); raise SystemExit
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
tk=AutoTokenizer.from_pretrained(a.model); tk.padding_side='left'
m=AutoModelForCausalLM.from_pretrained(a.model,quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16),device_map='auto'); m.eval()
def chat(t):
    ids=tk(t,truncation=True,max_length=a.max_tokens,add_special_tokens=False)['input_ids']; t=tk.decode(ids)
    return tk.apply_chat_template([{'role':'user','content':T.replace('{text}',t)}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
t0=time.time()
with open(a.out,'a') as f:
    for i in range(0,len(todo),a.bs):
        b=todo.iloc[i:i+a.bs]; enc=tk([chat(t) for t in b.text],return_tensors='pt',padding=True).to(m.device)
        with torch.no_grad(): o=m.generate(**enc,max_new_tokens=3,do_sample=False,pad_token_id=tk.pad_token_id)
        outs=tk.batch_decode(o[:,enc['input_ids'].shape[1]:],skip_special_tokens=True)
        for (_,r),s in zip(b.iterrows(),outs):
            p,ok=parse(s); f.write(json.dumps({'source':r.source,'row_id':r.row_id,'label_A':int(r.label_A),'pred':p,'parseable':ok,'dev':bool(r.dev)})+'\n')
        f.flush()
        if (i//a.bs)%20==0: print(i+len(b),'/',len(todo),round(time.time()-t0),'s',round((i+len(b))/max(time.time()-t0,1),2),'texts/s',flush=True)
R=pd.read_json(a.out,lines=True)
print('rows',len(R),'unparseable',int((~R.parseable).sum()),'macro-F1 (all rows in file)',round(f1_score(R.label_A,R.pred,average='macro'),4))
for s,g in R.groupby('source'): print(s,len(g),round(f1_score(g.label_A,g.pred,average='macro'),4))
