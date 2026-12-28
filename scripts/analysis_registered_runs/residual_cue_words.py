# Purpose : Counts occurrences of listed words that survive exact-token removal as spelling or clitic variants.
# Inputs  : --clean, --lists (cue_lists_per_fold.json), --out.
# Produces: results/registered_run_analyses/residual_cue_words.json (counts and shares only). Limitations section.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Residual cue words after exact-token removal (limitation measure of the paper).

Usage: python3 residual_cue_words.py --clean <clean csv> --lists cue_lists_v2_per_fold_APPROVED.json --out residual_cue_words.json

Definition. Removal deletes every token (Arabic letters, length >= 2, as in finetune_loso_encoders.py) that is exactly on the fold's list. A token that is a
spelling or clitic variant of a listed word is NOT deleted. For each fold (the held-out source is the evaluated text) and each word class we count
  matched   = occurrences of any token whose canonical form equals the canonical form of a listed word of that class,
  removed   = matched occurrences whose token is exactly on the list,
  residual  = matched - removed, reported as a share of matched occurrences.
Canonical form: drop a leading definite article (ال) when at least four letters remain, and collapse runs of three or more identical letters to one
(so a listed word with the definite article, or with repeated letters, counts as a variant of that word; no other clitics are stripped). A text-level share (texts with at least one residual occurrence among texts with at least one match) is also given.
No text is written to the output; only counts and shares."""
import re,json,argparse,collections as C
import pandas as pd
TOK=re.compile(r'[ء-ي]{2,}')
def canon(t):
    if t.startswith('ال') and len(t)>=6: t=t[2:]
    return re.sub(r'(.)\1{2,}',r'\1',t)
def forms(t): return {canon(t)}
ap=argparse.ArgumentParser(); ap.add_argument('--clean'); ap.add_argument('--lists'); ap.add_argument('--out'); a=ap.parse_args()
df=pd.read_csv(a.clean,encoding='utf-8-sig'); df['text']=df.text.astype(str); L=json.load(open(a.lists)); res={}
for fold,classes in L.items():
    texts=df[df.source==fold].text.tolist(); res[fold]={'n_texts':len(texts)}
    for cls,words in classes.items():
        ws=set(words); cs={canon(w) for w in words}; matched=removed=0; tx_m=tx_r=0
        for t in texts:
            m=r=0
            for tok in TOK.findall(t):
                if forms(tok)&cs:
                    m+=1
                    if tok in ws: r+=1
            matched+=m; removed+=r; tx_m+=(m>0); tx_r+=(m-r>0)
        res[fold][cls]={'listed_words':len(words),'matched_occurrences':matched,'removed_occurrences':removed,'residual_occurrences':matched-removed,
          'residual_share':round((matched-removed)/matched,4) if matched else None,'texts_with_match':tx_m,'texts_with_residual':tx_r,
          'text_level_residual_share':round(tx_r/tx_m,4) if tx_m else None}
json.dump(res,open(a.out,'w'),ensure_ascii=False,indent=1)
for f,v in res.items():
    print(f,{k:(x['residual_share'],x['matched_occurrences']) for k,x in v.items() if isinstance(x,dict)})
