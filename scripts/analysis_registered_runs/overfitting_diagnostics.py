# Purpose : Overfitting diagnostics of the 45 encoder runs: validation, in-source reference and unseen macro-F1, best epoch, epoch curves.
# Inputs  : Registered predictions (path set at the top).
# Produces: Printed output (saved as results/registered_run_analyses/overfitting_diagnostics.txt). Table S11.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

import json,glob,collections,statistics as st
import os as _os; ROOT = _os.environ.get('LOSO_RELEASE_ROOT', _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))  # package root
rows=[]
for f in sorted(glob.glob(_os.path.join(ROOT,'results','registered_runs','predictions','*__original__*__seed*.json'))):
    if 'TFIDF' in f: continue
    j=json.load(open(f))
    ep=[e['validation_macro_f1'] for e in j['epoch_log']]
    rows.append(dict(model=j['model'].split('/')[-1],fold=j['fold'],seed=j['seed'],best=j['best_epoch'],val=j['validation_macro_f1'],ref=j['in_source_reference']['macro_f1'],unseen=j['test_unseen_source']['macro_f1'],ep=ep,hp=j['hparams']))
print('runs',len(rows)); print('hparams',rows[0]['hp'])
print('best epoch counts',collections.Counter(r['best'] for r in rows))
print('epoch logs length',collections.Counter(len(r['ep']) for r in rows))
d=[r['val']-r['ref'] for r in rows]; print('val - ref: mean %.4f  min %.4f max %.4f  abs-mean %.4f'%(st.mean(d),min(d),max(d),st.mean(abs(x) for x in d)))
d2=[r['ref']-r['unseen'] for r in rows]; print('ref - unseen: mean %.4f min %.4f max %.4f'%(st.mean(d2),min(d2),max(d2)))
# validation change from epoch 2 to 3
inc=[r['ep'][2]-r['ep'][1] for r in rows if len(r['ep'])==3]; print('val ep3-ep2 mean %.4f min %.4f max %.4f ; ep3 lower than ep2 in %d runs'%(st.mean(inc),min(inc),max(inc),sum(x<0 for x in inc)))
inc1=[r['ep'][1]-r['ep'][0] for r in rows if len(r['ep'])==3]; print('val ep2-ep1 mean %.4f'%st.mean(inc1))
by=collections.defaultdict(list)
for r in rows: by[(r['model'],r['fold'])].append((r['val'],r['ref'],r['unseen'],r['best']))
for k in sorted(by):
    v=by[k]; print(k,'val %.3f ref %.3f unseen %.3f best epochs %s'%(st.mean(x[0] for x in v),st.mean(x[1] for x in v),st.mean(x[2] for x in v),sorted(x[3] for x in v)))
