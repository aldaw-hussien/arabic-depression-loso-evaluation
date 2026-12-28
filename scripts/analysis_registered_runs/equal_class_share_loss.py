# Purpose : Same-source loss recomputed at equal class share (and at the source's own share), registered runs, 10,000 resamples.
# Inputs  : <predictions dir> (path set at the top: results/registered_runs/predictions).
# Produces: results/registered_run_analyses/equal_class_share_loss.csv. Table S19.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Prevalence-standardised seen-versus-unseen loss computed on the ORIGINAL registered runs (hard predictions of the released files, majority vote of seeds 1-5).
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
        for share in [0.5, 'own']:
            point, sv, uv = evaluate(unseen, seen, share)
            g = np.random.default_rng(SEED); d = []
            for _ in range(10000):
                ui = g.integers(0, len(lu), len(lu)); si = [g.integers(0, len(p[0]), len(p[0])) for p in seen]
                d.append(evaluate(unseen, seen, share, ui, si)[0])
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            rows.append(dict(model=model, source=source, share=share, seen_f1=round(sv, 4), unseen_f1=round(uv, 4), loss=round(point, 4), lo=round(lo, 4), hi=round(hi, 4), clear=bool(lo > 0 or hi < 0), n_seen=[len(p[0]) for p in seen], n_unseen=len(lu)))
t = pd.DataFrame(rows); t.to_csv('equal_class_share_loss.csv', index=False); print(t.to_string())
