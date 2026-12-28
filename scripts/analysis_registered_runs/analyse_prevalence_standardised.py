# Purpose : Functions for the macro-F1 that the same predictions give at a chosen class share (used by the two equal-class-share scripts).
# Inputs  : Imported by equal_class_share_loss.py and equal_class_share_paired_difference.py.
# Produces: No stand-alone output used in the paper.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Prevalence-standardised seen-versus-unseen comparison (CPU only, reads no text, writes no text).

Question answered: how much of the loss on an unseen source is only a difference in the share of depressed texts?
Macro-F1 depends on class share; sensitivity (TPR) and specificity (TNR) do not. For a chosen depressed share pi, the macro-F1 that the SAME
predictions give on a test set with share pi and the same TPR and TNR is
    F1_dep = 2*pi*TPR / (pi*(1+TPR) + (1-pi)*FPR),   F1_non = 2*(1-pi)*TNR / ((1-pi)*(1+TNR) + pi*FNR),   macro = mean of the two.
At the set's own share this equals the ordinary macro-F1 (asserted for every unseen set). AUROC does not depend on class share and is reported beside it.

Conventions of analyse_probs.py: prediction = majority vote over the stored seeds, seen = reference rows of that source in the two folds that train on it,
unseen = test part of the fold that holds it out, loss = mean(seen) - unseen, 95% percentile bootstrap (generator 20260101; seen and unseen resampled independently).
Shares reported: 0.5 and each set's own share (fixed before any result was seen).

Usage: python3 analyse_prevalence_standardised.py <results folder[,second folder]> <output folder> [bootstrap resamples, default 1000]
A second folder is only for a model whose runs sit on two platforms; the folders are read, never merged."""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import sys as _s, os as _o; _s.path.insert(0, _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), '..', 'analysis_stored_scores'))
from loso_probs_reader import load_runs, part_arrays

FOLDS = ['AraDepSu', 'DCAT10', 'AMG']
SHARES = [0.5, 'own']
SEED = 20260101


def standardised_f1(labels, predictions, share):
    positives, negatives = (labels == 1).sum(), (labels == 0).sum()
    if positives == 0 or negatives == 0:
        return np.nan
    tpr = ((predictions == 1) & (labels == 1)).sum() / positives
    tnr = ((predictions == 0) & (labels == 0)).sum() / negatives
    f1_dep = 2 * share * tpr / (share * (1 + tpr) + (1 - share) * (1 - tnr))
    f1_non = 2 * (1 - share) * tnr / ((1 - share) * (1 + tnr) + share * (1 - tpr))
    return (f1_dep + f1_non) / 2


def macro_f1(labels, predictions):
    return standardised_f1(labels, predictions, float(np.mean(labels)))


def auroc(labels, scores):
    ranks = rankdata(scores)
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    return (ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def sigmoid(margin):
    return 1 / (1 + np.exp(-np.clip(margin, -700, 700)))


def evaluate(unseen, seen_parts, share, unseen_idx=None, seen_idx=None):
    """returns (loss, mean seen value, unseen value) for the given share ('own' = each set's own share)."""
    labels_u, pred_u, _ = unseen
    if unseen_idx is not None:
        labels_u, pred_u = labels_u[unseen_idx], pred_u[unseen_idx]
    unseen_value = standardised_f1(labels_u, pred_u, np.mean(labels_u) if share == 'own' else share)
    seen_values = []
    for number, (labels_s, pred_s, _) in enumerate(seen_parts):
        if seen_idx is not None:
            labels_s, pred_s = labels_s[seen_idx[number]], pred_s[seen_idx[number]]
        seen_values.append(standardised_f1(labels_s, pred_s, np.mean(labels_s) if share == 'own' else share))
    return np.mean(seen_values) - unseen_value, np.mean(seen_values), unseen_value


def main():
    folders, out_dir = sys.argv[1], sys.argv[2]
    resamples = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    os.makedirs(out_dir, exist_ok=True)
    runs, origin = load_runs(folders)
    rows = []
    for model in sorted({m for m, _ in runs}):
        if not all((model, fold) in runs for fold in FOLDS):
            print('skip', model, ': a fold is missing')
            continue
        seeds = [r['seed'] for r in runs[(model, FOLDS[0])]]
        platforms = sorted({origin[(model, fold, s)] for fold in FOLDS for s in seeds})
        for source in FOLDS:
            labels_u, _, hard_u, margin_u = part_arrays(runs[(model, source)], 'test_unseen_source')
            unseen = (labels_u, (hard_u.mean(0) > 0.5).astype(int), sigmoid(margin_u).mean(0))
            seen_parts = []
            for fold in FOLDS:
                if fold == source:
                    continue
                labels, sources, hard, margin = part_arrays(runs[(model, fold)], 'in_source_reference')
                keep = sources == source
                seen_parts.append((labels[keep], (hard.mean(0) > 0.5).astype(int)[keep], sigmoid(margin).mean(0)[keep]))
            assert abs(standardised_f1(unseen[0], unseen[1], unseen[0].mean()) - macro_f1(unseen[0], unseen[1])) < 1e-12
            auc_loss = np.mean([auroc(l, s) for l, _, s in seen_parts]) - auroc(unseen[0], unseen[2])
            for share in SHARES:
                point, seen_value, unseen_value = evaluate(unseen, seen_parts, share)
                generator = np.random.default_rng(SEED)
                draws = []
                for _ in range(resamples):
                    unseen_idx = generator.integers(0, len(unseen[0]), len(unseen[0]))
                    seen_idx = [generator.integers(0, len(p[0]), len(p[0])) for p in seen_parts]
                    draws.append(evaluate(unseen, seen_parts, share, unseen_idx, seen_idx)[0])
                low, high = np.nanpercentile(draws, [2.5, 97.5])
                rows.append({'model': model, 'source': source, 'share': share, 'n_seeds': len(seeds), 'platform_folders': ' | '.join(platforms),
                             'seen_f1': round(seen_value, 4), 'unseen_f1': round(unseen_value, 4), 'loss': round(point, 4), 'lo': round(low, 4), 'hi': round(high, 4),
                             'clear': bool(low > 0 or high < 0), 'auroc_loss_point': round(auc_loss, 4),
                             'own_share_seen': round(float(np.mean(np.concatenate([p[0] for p in seen_parts]))), 4), 'own_share_unseen': round(float(unseen[0].mean()), 4),
                             'n_unseen': int(len(unseen[0]))})
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out_dir, 'prevalence_standardised_loss.csv'), index=False)
    print(table.to_string())


if __name__ == '__main__':
    main()
