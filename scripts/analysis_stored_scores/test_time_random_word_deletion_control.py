# Purpose : Test-time deletion of the listed words against five random lists, from stored scores.
# Inputs  : <stored-score dir> <out csv>.
# Produces: results/stored_score_analyses/test_time_random_deletion_control.csv. Table S24.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Additional, NOT registered. Random-word control for the TEST-TIME deletion of listed words (Supplement Table S23 has none).

The stored second-platform probability files (results/stored_scores/main_folds: MARBERT and CAMeLBERT on Kaggle, AraBERT on Colab; kept apart,
never pooled) contain, for the unseen source, the predictions after deleting (without retraining) the clinical terms, the dialect and
function words, all listed words, and five random lists of the same size and frequency for each. This script reads them (ids, labels,
predictions and margins only; no text) and reports, per encoder and held-out source, the change of the five-seed-vote macro-F1 and of
the AUROC of the mean margin for the listed set against the five random lists, with the smallest possible one-sided permutation p (1/6).
Usage: python3 -I test_time_random_word_deletion_control.py PROBS_DIR OUT_CSV"""
import json, sys, csv, numpy as np
P, OUT = sys.argv[1], sys.argv[2]
ENC = {'AraBERT (Colab)': ('AraBERT_Colab', 'aubmindlab_bert-base-arabertv02'), 'MARBERT (Kaggle)': ('MARBERT', 'UBC-NLP_MARBERT'), 'CAMeLBERT (Kaggle)': ('CAMeLBERT', 'CAMeL-Lab_bert-base-arabic-camelbert-mix')}
SRC = ['AraDepSu', 'DCAT10', 'AMG']
SETS = [('clinical', 'clinical', 'random_clinical_draw'), ('dialect_function', 'dialect', 'random_dialect_draw'), ('all_listed', 'all50', 'random_all50_draw')]
def f1m(lab, pr):
    tp = ((lab == 1) & (pr == 1)).sum(); fn = ((lab == 1) & (pr == 0)).sum(); fp = ((lab == 0) & (pr == 1)).sum(); tn = ((lab == 0) & (pr == 0)).sum()
    return (2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fn + fp)) / 2
def auc(lab, s):
    from scipy.stats import rankdata
    r = rankdata(s); n1 = (lab == 1).sum(); n0 = (lab == 0).sum()
    return (r[lab == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
rows = []
for name, (d, pre) in ENC.items():
    for U in SRC:
        runs = [json.load(open(f'{P}/{d}/{pre}__probs__{U}__seed{s}.json')) for s in range(1, 6)]
        lab = np.array([r[3] for r in runs[0]['test_unseen_source']['rows']])
        def vote_f1_auc(getpred, getmarg):
            pr = np.array([getpred(r) for r in runs]); mg = np.array([getmarg(r) for r in runs])
            return f1m(lab, (pr.sum(0) >= 3).astype(int)), auc(lab, mg.mean(0))
        f0, a0 = vote_f1_auc(lambda r: [x[4] for x in r['test_unseen_source']['rows']], lambda r: [x[5] for x in r['test_unseen_source']['rows']])
        for key, short, rnd in SETS:
            fl, al = vote_f1_auc(lambda r: r['masked_unseen'][key]['pred'], lambda r: r['masked_unseen'][key]['margin'])
            rf, ra = [], []
            for k in range(1, 6):
                f_, a_ = vote_f1_auc(lambda r: r['masked_unseen'][rnd + str(k)]['pred'], lambda r: r['masked_unseen'][rnd + str(k)]['margin']); rf.append(f_ - f0); ra.append(a_ - a0)
            dl = fl - f0
            rows.append(dict(encoder=name, unseen=U, word_set=key, original_f1=round(float(f0), 4), listed_delta_f1=round(float(dl), 4), random_delta_f1_min=round(min(rf), 4),
                             random_delta_f1_max=round(max(rf), 4), listed_delta_auroc=round(float(al - a0), 4), random_delta_auroc_min=round(min(ra), 4), random_delta_auroc_max=round(max(ra), 4),
                             listed_f1_drop_exceeds_all_random=bool(dl < min(rf)), share_texts_changed=round(float(runs[0]['masked_unseen'][key]['share_texts_changed']), 4)))
            print(rows[-1], flush=True)
with open(OUT, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
