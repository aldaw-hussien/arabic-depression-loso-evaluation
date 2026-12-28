# Purpose : Applies the fixed decision rule to the random control of the 50 first-list words.
# Inputs  : --log, --pred, --cond.
# Produces: results/random_word_control/encoders_first_list_result.txt. Table S7, Figure 7.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Applies the pre-fixed decision rule to the random-word control.
Usage: python analyse_random_control_first_list.py --log colab_log.txt --cond all50 --pred RELEASE/predictions
Cue drop = mean over seeds 1-5 of (original - listed-removal) on the unseen source; random drop of list d =
original(seed d) - random-list run (seed d). Specific if cue drop exceeds the drop of every random list."""
import re,json,glob,argparse,collections
ap=argparse.ArgumentParser();ap.add_argument('--log');ap.add_argument('--pred');ap.add_argument('--cond',default='all50');a=ap.parse_args()
M={'aubmindlab/bert-base-arabertv02':'aubmindlab_bert-base-arabertv02','UBC-NLP/MARBERT':'UBC-NLP_MARBERT','CAMeL-Lab/bert-base-arabic-camelbert-mix':'CAMeL-Lab_bert-base-arabic-camelbert-mix'}
rand=collections.defaultdict(dict);model=None;draw=None
for ln in open(a.log,errors='ignore'):
    m=re.match(r'\[\d+ min\] (\w+) draw (\d) (\S+)',ln)
    if m: model=M[m.group(3)];draw=int(m.group(2));continue
    m=re.match(r"(AraDepSu|DCAT10|AMG) (\d) \d \{.*'test_unseen_source': ([\d.]+)",ln)
    if m: rand[(model,m.group(1))][int(m.group(2))]=float(m.group(3))
# draw 1 of AraBERT/DCAT10 was the timing run (skipped in the log); its value is read from the saved file when present
import os
for p in glob.glob(a.log.rsplit('/',1)[0]+'/extra_*.json') if '/' in a.log else []:
    d=json.load(open(p));rand[(M[d['model']],d['fold'])][d['seed']]=d['test_unseen_source']['macro_f1']
def f1(model,cond,fold,s):
    return json.load(open(f'{a.pred}/{model}__{cond}__{fold}__seed{s}.json'))['test_unseen_source']['macro_f1']
rows=[];spec=0;n=0
for (model,fold),r in sorted(rand.items()):
    orig={s:f1(model,'original',fold,s) for s in range(1,6)}
    lst={s:f1(model,'all_listed',fold,s) for s in range(1,6)}
    cue=sum(orig[s]-lst[s] for s in orig)/5
    rd={d:orig[d]-v for d,v in r.items()}
    done=len(rd);mx=max(rd.values())
    status='complete' if done==5 else f'partial {done}/5'
    verdict=('specific' if cue>mx else 'not specific') if done==5 else ('exceeds all so far' if cue>mx else 'NOT exceeding')
    if done==5: n+=1;spec+=cue>mx
    print(f'{model[:12]:12s} {fold:8s} cue_drop {cue:.4f} | random drops '+' '.join(f'{rd[d]:+.4f}' for d in sorted(rd))+f' | max {mx:+.4f} | {status}: {verdict}')
print(f'complete cells: {n}; specific in {spec}')
