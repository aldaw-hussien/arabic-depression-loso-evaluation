# Purpose : Summary of the single-source encoder runs (macro-F1 of the vote, AUROC of the mean score, intervals).
# Inputs  : <dir with single-source run files> <out dir>.
# Produces: results/encoders_exploratory/single_source_encoders_3_seeds.csv. Tables S16 and S17, Figure S4.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Summary of the single-source encoder matrix. Usage: python3 analyse_single_source.py <dir with *__single__* json> <out dir>
Per (encoder, training source, test source): macro-F1 of the majority vote of the seeds and AUROC of the mean sigmoid(margin), each with a 95% percentile bootstrap interval
(1,000 resamples of the test texts, generator seeded 20260101 afresh per cell), plus the mean and sd over seeds. No text is read or written."""
import sys,glob,json,os,numpy as np,pandas as pd,collections as C
from sklearn.metrics import f1_score,roc_auc_score
D,O=sys.argv[1],sys.argv[2]; os.makedirs(O,exist_ok=True); B=1000; SEED=20260101; R=C.defaultdict(list)
for f in sorted(glob.glob(D+'/*__single__*__seed*.json')): r=json.load(open(f)); R[(r['model'],r['train_source'])].append(r)
SIG={}
for (m,S),rs in R.items():
    for r in rs:
        assert (not r.get('smoke',False)) or os.environ.get('ALLOW_SMOKE')=='1',f'smoke-run file in the results directory ({m} {S})'
        sg=str(sorted(r['hparams'].items())); SIG.setdefault(m,sg); assert SIG[m]==sg,f'{m}: files with different hyper-parameters in one directory; analyse one recipe per directory'
out=[]
for (m,S),rs in sorted(R.items()):
    for T in [k for k in ('AraDepSu','DCAT10','AMG','Alhuri') if k!=S and k in rs[0]]:
        y=np.array([x[3] for x in rs[0][T]['rows']]); H=np.array([[x[4] for x in r[T]['rows']] for r in rs]); M=np.array([[x[5] for x in r[T]['rows']] for r in rs])
        assert len(rs)%2==1,f'{m} {S}: use an odd number of seeds so the vote has no ties'
        v=(H.mean(0)>0.5).astype(int); p=(1/(1+np.exp(-M))).mean(0); rng=np.random.default_rng(SEED); n=len(y); bf=[];ba=[]
        for _ in range(B):
            i=rng.integers(0,n,n); bf.append(f1_score(y[i],v[i],average='macro')); ba.append(roc_auc_score(y[i],p[i]) if len(np.unique(y[i]))==2 else np.nan)
        sf=[r[T]['macro_f1'] for r in rs]; sa=[r[T]['auroc'] for r in rs]
        out.append({'model':m,'train_source':S,'test_source':T,'n_train':rs[0]['n_train'],'n_test':n,'n_seeds':len(rs),'f1_vote':round(f1_score(y,v,average='macro'),4),'f1_lo':round(np.percentile(bf,2.5),4),'f1_hi':round(np.percentile(bf,97.5),4),
                    'f1_seed_mean':round(float(np.mean(sf)),4),'f1_seed_sd':round(float(np.std(sf,ddof=1)) if len(sf)>1 else 0.0,4),'auroc_mean_prob':round(roc_auc_score(y,p),4),'auc_lo':round(np.nanpercentile(ba,2.5),4),'auc_hi':round(np.nanpercentile(ba,97.5),4),
                    'auroc_seed_mean':round(float(np.mean(sa)),4)})
T=pd.DataFrame(out); T.to_csv(O+'/single_source_encoders.csv',index=False); print(T.to_string())
