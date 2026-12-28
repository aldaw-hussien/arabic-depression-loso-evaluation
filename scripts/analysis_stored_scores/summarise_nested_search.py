# Purpose : Applies the declared selection rule to the inner-loop results of the nested search and reads the outer score of the chosen setting.
# Inputs  : <model tag> <inner-run dir> <outer-run dir mapping> [out json].
# Produces: Printed choice per outer fold. Table S28, Figure S5.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Summary of the nested inner search (CPU only, no text). Usage: python3 summarise_nested_search.py <model tag> <dir with *__nested__*.json> <outer-run dir map: default=<dir>::1 lr1e5=<dir> ...> [out.json]
Declared rule (fixed before any run, same spirit as summarise_tuning.py): within an outer fold, a setting replaces the default only if its mean inner-test macro-F1 over the two inner folds exceeds the default's by at least 0.01 AND it is better in BOTH inner folds; among those that qualify, the largest mean inner gain wins; otherwise the default stays.
The outer unseen-source score of the chosen setting is then READ from the existing outer runs (seed 1) - no retraining. Reported: choice per outer fold, its outer macro-F1 and the default's, and whether the choice ever differs from the default."""
import sys,glob,json,collections as C,numpy as np
tag,d_in=sys.argv[1],sys.argv[2]; maps=dict(x.split('=',1) for x in sys.argv[3:] if '=' in x); outp=[x for x in sys.argv[3:] if '=' not in x]
R=C.defaultdict(lambda:C.defaultdict(list))
for f in glob.glob(d_in+'/'+tag+'__nested__*.json'):
    r=json.load(open(f)); assert not r.get('smoke'),f; R[(r['outer_fold'],r['setting'])][r['inner_heldout_source']].append(r['inner_test_macro_f1'])
folds=sorted({k[0] for k in R}); sets=sorted({k[1] for k in R}); out={}
for k in R:
    for h in R[k]: R[k][h]=float(np.mean(R[k][h]))   # several seeds in one cell are AVERAGED (never overwritten)
SEEDS={len(v) for k in R for v in [R[k]]}

def outer(lab,fold):
    d,_,sd=maps[lab].partition('::'); v=[json.load(open(f)) for f in glob.glob(d+'/'+tag+'__probs__'+fold+'__seed*.json')]; v=[r for r in v if (not sd or r['seed']==int(sd))]
    return float(np.mean([r['test_unseen_source']['macro_f1'] for r in v])) if v else None
for fo in folds:
    base=R[(fo,'default')]; assert len(base)==2,(fo,base); cand={}
    print('outer fold',fo,'| default inner scores',{k:round(v,4) for k,v in base.items()})
    for s in sets:
        if s=='default': continue
        v=R[(fo,s)]
        if len(v)!=2: print('  incomplete',s,v); continue
        g=float(np.mean([v[k]-base[k] for k in base])); w=sum(v[k]>base[k] for k in base); ok=(g>=0.01 and w==2); print(f'  {s}: mean inner gain {g:+.4f}, better in {w}/2 ->','qualifies' if ok else 'no'); 
        if ok: cand[s]=g
    ch=max(cand,key=cand.get) if cand else 'default'; o_ch=outer(ch,fo) if ch in maps else 'NOT MAPPED: give '+ch+'=<outer-run folder> on the command line'; o_d=outer('default',fo) if 'default' in maps else None
    out[fo]={'chosen':ch,'outer_macro_f1_chosen':o_ch,'outer_macro_f1_default':o_d}; print('  CHOSEN',ch,'| outer unseen macro-F1 chosen',o_ch,'default',o_d)
print('\nchoice differs from the default in',sum(v['chosen']!='default' for v in out.values()),'of',len(out),'outer folds')
if outp: json.dump(out,open(outp[0],'w'),indent=1)
