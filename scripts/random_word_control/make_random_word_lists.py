# Purpose : Draws the random control word lists (same number and document frequency as the listed words, weakly label-associated).
# Inputs  : --clean, --splits, --cues, --out.
# Produces: Random word lists used by the random-word control (not text data; word lists only).
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Random-word control for cue-word removal (post-registration, exploratory). CPU, seconds. Prints no text beyond word lists.

DESIGN (fixed before any run; nothing here is changed after results are seen)
Question: is the drop in unseen-source macro-F1 after removing the listed cue words specific to those words, or does
removing any words of similar number and frequency do the same?
Control lists: for every fold, every condition and every draw d = 1..D, each listed word is replaced by one random word
that (a) occurs in the TRAIN part of that fold in a similar number of texts (document frequency within +-25% of the
listed word's; if none is left, the nearest remaining by log document frequency), (b) is not on any cue list, and
(c) is only weakly label-associated: its absolute logistic-regression weight (same model as the cue lists) lies below the
median over the vocabulary. Words are drawn without replacement, and a list is redrawn (deterministically, up to 500 attempts) until its total document frequency is within 5% of the listed words' total, so that about as many tokens are removed. Same tokenisation as the cue lists (Arabic letter runs of
length >= 2, document frequency >= 20 in the train part).
Conditions: all50 (size and frequency of the first list, 50 words per fold); clinical (size and frequency of the clinical
terms of the reviewed list); dialect (size and frequency of the dialect/function words of the reviewed list).
Draw seeds: 20260101 + 1000*d + 10*fold_index + condition_index. D = 5. Each control list is used to retrain each
encoder once, with fine-tuning seed d, and compared with the unmodified run of the same model, fold and seed.
Decision rule: for a model and fold, the cue-word removal is called specific if its drop is larger than the drop after
every one of the D random lists. Under exchangeability this has probability 1/(D+1) per cell; the number of cells (of 9
per condition) that meet the rule is reported with all drops, whatever the outcome. Reported as a post-registration
analysis in the deviation log.
Usage: python3 make_random_word_lists.py --clean <clean csv> --splits split_lists.csv --cues cue_lists_per_fold.json --clinical cue_lists_v2_clinical.json --dialect cue_lists_v2_dialect_function.json --all_listed cue_lists_v2_all_listed.json --out <dir> [--draws 5]   (or --v2 <single json>)
"""
import argparse,json,os,re,numpy as np,pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
ap=argparse.ArgumentParser()
for k in ['clean','splits','cues','out']: ap.add_argument('--'+k,required=True)
ap.add_argument('--v2',default=None,help='single JSON with clinical/dialect_function/all_listed per fold')
ap.add_argument('--clinical',default=None);ap.add_argument('--dialect',default=None);ap.add_argument('--all_listed',default=None)
ap.add_argument('--draws',type=int,default=5); a=ap.parse_args(); os.makedirs(a.out,exist_ok=True)
FOLDS=['AraDepSu','DCAT10','AMG']; CONDS=['all50','clinical','dialect']
df=pd.read_csv(a.clean,encoding='utf-8-sig'); df['text']=df.text.astype(str); df['row_id']=df.row_id.astype(str)
sp=pd.read_csv(a.splits,dtype={'row_id':str}); first=json.load(open(a.cues))
if a.v2: v2=json.load(open(a.v2))
else:
    C,D,L=[json.load(open(x)) for x in (a.clinical,a.dialect,a.all_listed)]; v2={f:{'clinical':C[f],'dialect_function':D[f],'all_listed':L[f]} for f in C}
key={(s,r):i for i,(s,r) in enumerate(zip(df.source,df.row_id))}
rows=[];summ=[]
state={}
for fi,f in enumerate(FOLDS):
    s=sp[(sp.fold_test_source==f)&(sp.part=='train')]; tr=df.iloc[[key[(x,str(y))] for x,y in zip(s.source,s.row_id)]]
    vec=TfidfVectorizer(min_df=20,token_pattern=r'[\u0621-\u064a]{2,}',sublinear_tf=True,use_idf=True); X=vec.fit_transform(tr.text)
    vocab=vec.get_feature_names_out(); dfreq=np.asarray((X>0).sum(0)).ravel()
    w=LogisticRegression(C=1,class_weight='balanced',max_iter=2000).fit(X,tr.label_A).coef_[0]
    pos={t:i for i,t in enumerate(vocab)}; listed=set(first[f])|set(v2[f]['all_listed'])
    for t in listed: assert t in pos,'listed word missing from train vocabulary'
    weak=np.abs(w)<np.median(np.abs(w)); ok=np.array([weak[i] and (t not in listed) for i,t in enumerate(vocab)])
    state[f]=(vocab,dfreq,pos,ok)
    print(f,'vocab',len(vocab),'candidates',int(ok.sum()),flush=True)
for ci,cond in enumerate(CONDS):
    for d in range(1,a.draws+1):
        out={}
        for fi,f in enumerate(FOLDS):
            vocab,dfreq,pos,ok=state[f]; tgt=first[f] if cond=='all50' else v2[f]['clinical' if cond=='clinical' else 'dialect_function']
            target=sum(int(dfreq[pos[t]]) for t in tgt); best=None
            for attempt in range(500):   # redraw (deterministically) until the total document frequency is within 5% of the list's
                rng=np.random.RandomState(20260101+1000*d+10*fi+ci+1000000*attempt); avail=ok.copy(); pick=[]; per=[]
                for t in rng.permutation(tgt):
                    tdf=dfreq[pos[t]]; c=np.where(avail&(dfreq>=0.75*tdf)&(dfreq<=1.25*tdf))[0]
                    if len(c)==0:
                        c=np.where(avail)[0]; c=c[np.argsort(np.abs(np.log(dfreq[c])-np.log(tdf)))[:1]]
                    j=int(rng.choice(c)); avail[j]=False; pick.append(vocab[j]); per.append((int(tdf),int(dfreq[j])))
                ratio=sum(p[1] for p in per)/target; dev=abs(ratio-1)
                if best is None or dev<best[0]: best=(dev,pick,per,ratio,attempt+1)
                if dev<=0.05: break
            _,pick,per,ratio,att=best
            for tdf_,rdf_ in per: summ.append((cond,d,f,tdf_,rdf_,round(ratio,3),att))
            assert len(set(pick))==len(tgt); out[f]=pick
        json.dump(out,open(f'{a.out}/random_{cond}_draw{d}.json','w'),ensure_ascii=False,indent=1)
S=pd.DataFrame(summ,columns=['condition','draw','fold','df_listed_word','df_random_word','ratio','attempts'])
G=S.groupby(['condition','draw','fold']).agg(n=('df_listed_word','size'),sum_df_listed=('df_listed_word','sum'),sum_df_random=('df_random_word','sum'),ratio=('ratio','first'),attempts=('attempts','first')).reset_index(); G.to_csv(f'{a.out}/random_lists_summary.csv',index=False)
print(G.to_string(index=False)); print('done')
