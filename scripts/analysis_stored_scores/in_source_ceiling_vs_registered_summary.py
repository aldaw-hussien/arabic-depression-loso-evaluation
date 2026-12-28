# Purpose : MARBERT trained on one source alone (ceiling) against the registered two-source model on the same rows (seen) and with the source held out (unseen); release-time extraction script.
# Inputs  : <results dir> = the package's results folder (stored_scores/in_source_ceiling_MARBERT and registered_runs/predictions); <out csv>.
# Produces: results/stored_score_analyses/in_source_ceiling_summary_marbert.csv. Table S33.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.
"""Ceiling: macro-F1 and AUROC from the stored rows of the in-source reference part (seed 1; mean, sample SD, minimum and maximum of the macro-F1 over seeds 1-5; AUROC of seed 1 and mean AUROC).
Seen: the registered MARBERT run of seed 1 of the fold that trains on the source (AraDepSu: DCAT10 fold; DCAT10: AMG fold; AMG: AraDepSu fold), scored on the source's rows of its in-source reference part.
Unseen: the registered run of seed 1 of the fold that holds the source out (macro-F1 of its unseen-source part).
Usage: python3 -I in_source_ceiling_vs_registered_summary.py <results dir> <out csv>"""
import sys, glob, json, numpy as np, pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
res, out = sys.argv[1].rstrip('/'), sys.argv[2]
TAG = 'UBC-NLP_MARBERT'; TRAINFOLD = {'AraDepSu': 'DCAT10', 'DCAT10': 'AMG', 'AMG': 'AraDepSu'}
rows = []
for src in ['AraDepSu', 'DCAT10', 'AMG']:
    F, A, n = [], [], None
    for seed in range(1, 6):
        j = json.load(open(f'{res}/stored_scores/in_source_ceiling_MARBERT/{TAG}__in_source_ceiling__{src}__seed{seed}.json')); r = j['in_source_reference']['rows']
        y = np.array([x[3] for x in r]); p = np.array([x[4] for x in r]); m = np.array([x[5] for x in r]); assert not j['smoke']
        f = f1_score(y, p, average='macro'); a = roc_auc_score(y, m); assert round(f, 4) == j['in_source_reference']['macro_f1'] and round(a, 4) == j['in_source_reference']['auroc']
        F.append(f); A.append(a); n = len(r)
    F = np.array(F); A = np.array(A)
    rs = json.load(open(f'{res}/registered_runs/predictions/{TAG}__original__{TRAINFOLD[src]}__seed1.json'))['in_source_reference']['rows']
    k = [x for x in rs if x[0] == src]; seen = f1_score([x[2] for x in k], [x[3] for x in k], average='macro'); assert len(k) == n
    unseen = json.load(open(f'{res}/registered_runs/predictions/{TAG}__original__{src}__seed1.json'))['test_unseen_source']['macro_f1']
    rows.append(dict(source=src, fold_training=TRAINFOLD[src], texts=n, ceiling_seed1_f1=round(F[0], 3), ceiling_seed1_auroc=round(A[0], 3), ceiling_mean_f1=round(F.mean(), 3), ceiling_sd_f1=round(F.std(ddof=1), 3), ceiling_min_f1=round(F.min(), 3), ceiling_max_f1=round(F.max(), 3), ceiling_mean_auroc=round(A.mean(), 3), seen_registered_seed1_f1=round(seen, 3), unseen_registered_seed1_f1=round(unseen, 3)))
d = pd.DataFrame(rows); d.to_csv(out, index=False); print(d.to_string())
