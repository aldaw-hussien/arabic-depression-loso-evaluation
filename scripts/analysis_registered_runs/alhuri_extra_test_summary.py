# Purpose : Macro-F1 on the extra test source Alhuri with 95% bootstrap intervals, by model and fold; release-time extraction script.
# Inputs  : <results dir> = the package's results folder (registered_runs/predictions and zero_shot_llm/llm_analysis.json); <out csv>.
# Produces: results/registered_run_analyses/alhuri_extra_test_macro_f1.csv. Table S2.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.
"""Encoders: majority vote of the five seeds (mean prediction > 0.5); baseline: its single prediction. Interval: 95% percentile bootstrap of the test texts,
1,000 resamples, np.random.RandomState(20260101) restarted for every cell, indices rng.randint(0, n, n). The zero-shot language-model value is read from llm_analysis.json.
Majority-class value: macro-F1 of predicting the more frequent class for every text.
Usage: python3 -I alhuri_extra_test_summary.py <results dir> <out csv>"""
import sys, glob, json, numpy as np, pandas as pd
res, out = sys.argv[1].rstrip('/'), sys.argv[2]
def f1m(y, p):
    s = 0.0
    for c in (0, 1):
        tp = np.sum((y == c) & (p == c)); fp = np.sum((y != c) & (p == c)); fn = np.sum((y == c) & (p != c)); s += 0.0 if (2 * tp + fp + fn) == 0 else 2 * tp / (2 * tp + fp + fn)
    return s / 2
def boot(y, p):
    rng = np.random.RandomState(20260101); n = len(y); v = [f1m(y[i], p[i]) for i in (rng.randint(0, n, n) for _ in range(1000))]
    lo, hi = np.percentile(v, [2.5, 97.5]); return f1m(y, p), lo, hi
MODELS = [('TF-IDF LR', 'TFIDF_LR'), ('AraBERT', 'aubmindlab_bert-base-arabertv02'), ('MARBERT', 'UBC-NLP_MARBERT'), ('CAMeLBERT', 'CAMeL-Lab_bert-base-arabic-camelbert-mix')]
rows = []
for name, tag in MODELS:
    for fold in ['AraDepSu', 'DCAT10', 'AMG']:
        files = sorted(glob.glob(f'{res}/registered_runs/predictions/{tag}__original__{fold}' + ('.json' if tag == 'TFIDF_LR' else '__seed*.json')))
        assert len(files) == (1 if tag == 'TFIDF_LR' else 5), (tag, fold, len(files))
        runs = [json.load(open(f))['extra_test_Alhuri']['rows'] for f in files]
        ids = [(x[0], x[1]) for x in runs[0]]; assert all([(x[0], x[1]) for x in r] == ids for r in runs)
        y = np.array([x[2] for x in runs[0]]); P = np.array([[x[3] for x in r] for r in runs]); p = P[0] if len(runs) == 1 else (P.mean(0) > 0.5).astype(int)
        f, lo, hi = boot(y, p); rows.append(dict(model=name, held_out_source=fold, texts=len(y), macro_f1=round(f, 3), lo=round(lo, 3), hi=round(hi, 3)))
llm = json.load(open(f'{res}/zero_shot_llm/llm_analysis.json'))['per_source']
a = [r for r in llm if 'Alhuri' in str(r.get('source', r))]
if a: rows.append(dict(model='Zero-shot LLM', held_out_source='all', texts=len(y), macro_f1=round(a[0]['point'], 3), lo=round(a[0]['ci95'][0], 3) if 'ci95' in a[0] else None, hi=round(a[0]['ci95'][1], 3) if 'ci95' in a[0] else None))
pos = y.mean(); rows.append(dict(model='Majority class', held_out_source='all', texts=len(y), macro_f1=round(f1m(y, np.full(len(y), int(pos >= 0.5))), 3), lo=None, hi=None))
d = pd.DataFrame(rows); d.to_csv(out, index=False); print(d.to_string())
