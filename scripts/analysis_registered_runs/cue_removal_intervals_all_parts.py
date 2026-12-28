# Purpose : The 108 cue-removal intervals with 1,000 resamples from the released predictions.
# Inputs  : <predictions dir> <out csv>.
# Produces: results/registered_run_analyses/cue_removal_intervals_all_parts_1000_resamples.csv. Figure 6 and the comparison of the first run with its repeat.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Recomputes the 108 cue-removal intervals (4 conditions x 3 encoders x 3 folds x 3 test parts) from the released prediction files.
Usage: python3 cue_removal_intervals_all_parts.py <predictions dir> <out.csv>
Majority vote of 5 seeds; macro-F1 difference (removal minus original); two-sided 95% percentile bootstrap, 1,000 resamples, RandomState(20260101)
restarted for each comparison. Row layout of the released files: [source, own_row_id, label, prediction]."""
import sys,json,glob,csv,numpy as np
P=sys.argv[1].rstrip('/')+'/'
MS={'AraBERT':'aubmindlab_bert-base-arabertv02','MARBERT':'UBC-NLP_MARBERT','CAMeLBERT':'CAMeL-Lab_bert-base-arabic-camelbert-mix'}
PARTS={'unseen':'test_unseen_source','alhuri':'extra_test_Alhuri','reference':'in_source_reference'}
def mf1(y,p):
    t=0
    for c in (0,1):
        tp=np.sum((y==c)&(p==c));fp=np.sum((y!=c)&(p==c));fn=np.sum((y==c)&(p!=c)); t+=0 if tp==0 else 2*tp/(2*tp+fp+fn)
    return t/2
def load(m,tag,fold):
    rs=[json.load(open(f)) for f in sorted(glob.glob(P+f'{MS[m]}__{tag}__{fold}__seed*.json'))]; assert len(rs)==5; return rs
def vote(rs,part): return (np.array([[x[3] for x in r[part]['rows']] for r in rs]).mean(0)>=0.5).astype(int)
rows=[]
for m in MS:
  for fold in ['AraDepSu','DCAT10','AMG']:
    a=load(m,'original',fold)
    for cond in ['clinical','dialect_function','first_list','all_listed']:
      b=load(m,cond,fold)
      for pk,part in PARTS.items():
        assert [tuple(x[:2]) for x in a[0][part]['rows']]==[tuple(x[:2]) for x in b[0][part]['rows']]
        y=np.array([x[2] for x in a[0][part]['rows']]); pa=vote(a,part); pb=vote(b,part)
        rng=np.random.RandomState(20260101); d=[]
        for _ in range(1000):
            i=rng.randint(0,len(y),len(y)); d.append(mf1(y[i],pb[i])-mf1(y[i],pa[i]))
        lo,hi=np.percentile(d,[2.5,97.5])
        rows.append(dict(model=m,fold=fold,condition=cond,part=pk,n=len(y),vote_diff=round(mf1(y,pb)-mf1(y,pa),4),seedmean_diff=round(np.mean([r[part]['macro_f1'] for r in b])-np.mean([r[part]['macro_f1'] for r in a]),4),ci_lo=round(lo,4),ci_hi=round(hi,4),excludes_zero=bool(lo>0 or hi<0)))
w=csv.DictWriter(open(sys.argv[2],'w',newline=''),fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows); print(len(rows),'intervals')
