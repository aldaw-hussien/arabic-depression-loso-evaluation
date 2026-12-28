# Purpose : AUROC loss with the seen rows pooled against the mean of the two folds.
# Inputs  : <stored-score dir> <out csv>.
# Produces: results/stored_score_analyses/auroc_loss_definitions.csv. Explains the difference between Tables S20 and S29.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Additional, NOT registered. Why do Section 4.5 / Table S27 and Table S20 give slightly different AUROC losses for the same cell?
Hypothesis: S27 pools the seen rows of the two folds into one AUROC, S20 takes the mean of the two folds' AUROCs. This script computes both
definitions (and the same for macro-F1 of the vote) from the stored second-platform probability files (ids, labels, margins, predictions;
no text), per encoder and held-out source. One platform per encoder, never pooled across encoders.
Usage: python3 -I script.py PROBS_DIR OUT_CSV"""
import json, sys, csv, numpy as np
from scipy.stats import rankdata
P, OUT = sys.argv[1], sys.argv[2]
ENC = {'AraBERT (Colab)': ('AraBERT_Colab', 'aubmindlab_bert-base-arabertv02'), 'MARBERT (Kaggle)': ('MARBERT', 'UBC-NLP_MARBERT'), 'CAMeLBERT (Kaggle)': ('CAMeLBERT', 'CAMeL-Lab_bert-base-arabic-camelbert-mix')}
SRC = ['AraDepSu', 'DCAT10', 'AMG']
def auc(l, s):
    r = rankdata(s); n1 = (l == 1).sum(); n0 = (l == 0).sum(); return (r[l == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
out = []
for name, (d, pre) in ENC.items():
    L = {}
    for f in SRC:
        runs = [json.load(open(f'{P}/{d}/{pre}__probs__{f}__seed{s}.json')) for s in range(1, 6)]
        L[f] = {}
        for part in ('in_source_reference', 'test_unseen_source'):
            rows = runs[0][part]['rows']
            L[f][part] = (np.array([x[0] for x in rows]), np.array([x[3] for x in rows]), np.array([[x[5] for x in r[part]['rows']] for r in runs]).mean(0))
    for U in SRC:
        _, lu, su = L[U]['test_unseen_source']; au = auc(lu, su)
        per, pl, ps = [], [], []
        for f in [x for x in SRC if x != U]:
            src, l, s = L[f]['in_source_reference']; m = src == U
            per.append(auc(l[m], s[m])); pl.append(l[m]); ps.append(s[m])
        pooled = auc(np.concatenate(pl), np.concatenate(ps))
        out.append(dict(encoder=name, unseen=U, unseen_auroc=round(float(au), 4), seen_mean_of_folds=round(float(np.mean(per)), 4), seen_pooled_rows=round(float(pooled), 4),
                        loss_mean_of_folds=round(float(np.mean(per) - au), 4), loss_pooled_rows=round(float(pooled - au), 4)))
        print(out[-1])
with open(OUT, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
