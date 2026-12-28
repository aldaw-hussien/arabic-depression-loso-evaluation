# Purpose : Applies the decision rule to the random control of the clinical terms.
# Inputs  : Registered predictions and the per-run files of the control (paths at the top).
# Produces: results/random_word_control/encoders_clinical_terms_result.txt. Table S8.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

import json,glob,collections,statistics as st,sys
import os as _os; ROOT = _os.environ.get('LOSO_RELEASE_ROOT', _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))  # package root
P=_os.path.join(ROOT,'results','registered_runs','predictions'); R=sys.argv[1]+'/clinical_draw%d'  # argument 1: folder holding the clinical_draw1..5 run folders of the random control (not released)
M={'aubmindlab_bert-base-arabertv02':'AraBERT','UBC-NLP_MARBERT':'MARBERT','CAMeL-Lab_bert-base-arabic-camelbert-mix':'CAMeLBERT'}
def f(model,cond,fold,s): return json.load(open(f'{P}/{model}__{cond}__{fold}__seed{s}.json'))['test_unseen_source']['macro_f1']
spec=0;n=0;out=[]
for m,name in M.items():
    for fold in ['AraDepSu','DCAT10','AMG']:
        orig={s:f(m,'original',fold,s) for s in range(1,6)}
        lst={s:f(m,'clinical',fold,s) for s in range(1,6)}
        cue=sum(orig[s]-lst[s] for s in orig)/5
        rd={}
        for d in range(1,6):
            j=json.load(open(f'{R%d}/{m}_cueRemoved__{fold}__seed{d}.json'))
            assert j['seed']==d and j['cue_removed'] and j['fold']==fold
            rd[d]=orig[d]-j['test_unseen_source']['macro_f1']
        mx=max(rd.values()); v=cue>mx; n+=1; spec+=v
        out.append((name,fold,cue,mx,v,rd))
        print(f'{name:10s} {fold:8s} cue {cue:+.4f} | random '+' '.join(f'{rd[d]:+.4f}' for d in rd)+f' | max {mx:+.4f} | {"specific" if v else "NOT specific"}')
print(n,spec)
json.dump([(a,b,c,d,bool(e),f) for a,b,c,d,e,f in out],open(sys.argv[2] if len(sys.argv)>2 else 'clinical_result.json','w'),indent=1)
