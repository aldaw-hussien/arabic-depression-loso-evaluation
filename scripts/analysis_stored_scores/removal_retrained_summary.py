# Purpose : MARBERT retrained without the clinical terms or without the 50 listed words (stored scores, seed 1) against the registered runs of the same fold, word set and seed; release-time extraction script.
# Inputs  : <results dir> = the package's results folder (stored_scores/removal_retrained_MARBERT and registered_runs/predictions); <out csv>.
# Produces: results/stored_score_analyses/removal_retrained_summary_marbert.csv. Table S34, Figure S7.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.
"""Seen = in-source reference part of the fold (the two training sources); unseen = held-out source. Re-run macro-F1 and AUROC are computed from the stored rows
[source, row_id, position, label, prediction, margin]; registered macro-F1 is read from the registered run of the same fold, word set and seed 1.
The original-text run of the same platform (stored scores, results/stored_scores/main_folds/MARBERT) is added for Figure S7.
Usage: python3 -I removal_retrained_summary.py <results dir> <out csv>"""
import sys, json, numpy as np, pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
res, out = sys.argv[1].rstrip('/'), sys.argv[2]
TAG = 'UBC-NLP_MARBERT'; COND = [('clinical', 'Clinical terms'), ('all_listed', 'All 50 listed words')]
def sc(r):
    y = np.array([x[3] for x in r]); p = np.array([x[4] for x in r]); m = np.array([x[5] for x in r]); return f1_score(y, p, average='macro'), roc_auc_score(y, m)
rows = []
for c, lab in COND:
    for fold in ['AraDepSu', 'DCAT10', 'AMG']:
        j = json.load(open(f'{res}/stored_scores/removal_retrained_MARBERT/{TAG}__removal_retrained__{c}__{fold}__seed1.json')); assert not j['smoke']
        reg = json.load(open(f'{res}/registered_runs/predictions/{TAG}__{c}__{fold}__seed1.json'))
        o = json.load(open(f'{res}/stored_scores/main_folds/MARBERT/{TAG}__probs__{fold}__seed1.json'))
        fs, _ = sc(j['in_source_reference']['rows']); fu, au = sc(j['test_unseen_source']['rows']); ou, oa = sc(o['test_unseen_source']['rows'])
        rows.append(dict(removed_words=lab, unseen_source=fold, seen_rerun_f1=round(fs, 3), seen_registered_f1=round(reg['in_source_reference']['macro_f1'], 3), unseen_rerun_f1=round(fu, 3), unseen_registered_f1=round(reg['test_unseen_source']['macro_f1'], 3), unseen_rerun_auroc=round(au, 3), unseen_original_text_same_platform_f1=round(ou, 3), unseen_original_text_same_platform_auroc=round(oa, 3)))
d = pd.DataFrame(rows); d.to_csv(out, index=False); print(d.to_string())
