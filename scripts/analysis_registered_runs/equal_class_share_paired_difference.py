# Purpose : Paired difference of the loss at the source's own class share against equal class share, registered runs, 10,000 resamples.
# Inputs  : <predictions dir> (path set at the top).
# Produces: results/registered_run_analyses/prevalence_paired_difference_original_runs.csv. Table S19 caption.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""PAIRED difference (own-share loss minus equal-share loss) on the same resamples. Prevalence-standardised seen-versus-unseen loss computed on the ORIGINAL registered runs (hard predictions of the released files, majority vote of seeds 1-5).
Same functions, conventions and bootstrap as analyse_prevalence_standardised.py (imported unchanged). CPU only; reads no text (ids and labels only)."""
import glob, json, sys, os
import numpy as np, pandas as pd
import os as _os; ROOT = _os.environ.get('LOSO_RELEASE_ROOT', _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))  # package root
import sys as _s; _s.path.insert(0, _os.path.join(ROOT, 'scripts', 'analysis_stored_scores')); _s.path.insert(0, _os.path.join(ROOT, 'scripts', 'analysis_registered_runs'))
from analyse_prevalence_standardised import standardised_f1, macro_f1, evaluate, FOLDS, SEED
P = _os.path.join(ROOT, 'results', 'registered_runs', 'predictions') + _os.sep
TAGS = {'AraBERT': 'aubmindlab_bert-base-arabertv02', 'MARBERT': 'UBC-NLP_MARBERT', 'CAMeLBERT': 'CAMeL-Lab_bert-base-arabic-camelbert-mix'}
def load(tag, fold):
    runs = [json.load(open(f)) for f in sorted(glob.glob(f'{P}{tag}__original__{fold}__seed*.json'))]
    assert len(runs) == 5, (tag, fold, len(runs))
    return runs
def part(runs, name):
    ids = [(r[0], str(r[1])) for r in runs[0][name]['rows']]
    for run in runs[1:]:
        assert [(r[0], str(r[1])) for r in run[name]['rows']] == ids
    labels = np.array([r[2] for r in runs[0][name]['rows']]); src = np.array([r[0] for r in runs[0][name]['rows']])
    pred = np.array([[r[3] for r in run[name]['rows']] for run in runs])
    return labels, src, (pred.mean(0) > 0.5).astype(int)
rows = []
for model, tag in TAGS.items():
    R = {f: load(tag, f) for f in FOLDS}
    for source in FOLDS:
        lu, _, pu = part(R[source], 'test_unseen_source')
        seen = []
        for fold in FOLDS:
            if fold == source: continue
            l, s, p = part(R[fold], 'in_source_reference'); k = s == source
            seen.append((l[k], p[k], None))
        unseen = (lu, pu, None)
        pt = evaluate(unseen, seen, 'own')[0] - evaluate(unseen, seen, 0.5)[0]
        g = np.random.default_rng(SEED); d = []
        for _ in range(10000):
            ui = g.integers(0, len(lu), len(lu)); si = [g.integers(0, len(p[0]), len(p[0])) for p in seen]
            d.append(evaluate(unseen, seen, 'own', ui, si)[0] - evaluate(unseen, seen, 0.5, ui, si)[0])
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        rows.append(dict(model=model, source=source, own_minus_equal=round(pt, 4), lo=round(lo, 4), hi=round(hi, 4), clear=bool(lo > 0 or hi < 0)))
t = pd.DataFrame(rows); t.to_csv('prevalence_paired_difference_original_runs.csv', index=False); print(t.to_string())
