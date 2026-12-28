# Purpose : Share of texts on which all five seeds unanimously vote against the label, seen and unseen.
# Inputs  : <stored-score dir> <out csv>.
# Produces: results/stored_score_analyses/unanimous_disagreement_proxy.csv. Table S27.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Additional, NOT registered. A counts-only proxy for the question "is the loss on an unseen source explained by label noise?".

For each encoder (one platform each, never pooled) and held-out source U, the share of texts on which ALL FIVE seeds predict the same
class and that class contradicts the source's own label ("unanimous disagreement"), on (a) the unseen source and (b) the same source
seen (reference rows of the two folds that train on it, distinct texts). If label noise were the main reason for the loss, this share
would be about equal in the seen and the unseen role; a clearly higher unseen share means the models disagree with the labels more
when the source is new than when it is known. It cannot separate label noise from model error, so it is a likelihood, not proof.
Reads ids, labels, predictions only (no text). Usage: python3 -I script.py PROBS_DIR OUT_CSV"""
import json, sys, csv, numpy as np
P, OUT = sys.argv[1], sys.argv[2]
ENC = {'AraBERT (Colab)': ('AraBERT_Colab', 'aubmindlab_bert-base-arabertv02'), 'MARBERT (Kaggle)': ('MARBERT', 'UBC-NLP_MARBERT'), 'CAMeLBERT (Kaggle)': ('CAMeLBERT', 'CAMeL-Lab_bert-base-arabic-camelbert-mix')}
SRC = ['AraDepSu', 'DCAT10', 'AMG']
rows = []
for name, (d, pre) in ENC.items():
    L = {}
    for f in SRC:
        runs = [json.load(open(f'{P}/{d}/{pre}__probs__{f}__seed{s}.json')) for s in range(1, 6)]
        L[f] = {}
        for part in ('in_source_reference', 'test_unseen_source'):
            r0 = runs[0][part]['rows']
            keys = [(x[0], str(x[1])) for x in r0]; lab = np.array([x[3] for x in r0])
            pr = np.array([[x[4] for x in r['rows']] if False else [x[4] for x in r[part]['rows']] for r in runs])
            L[f][part] = (keys, lab, pr)
    for U in SRC:
        keys, lab, pr = L[U]['test_unseen_source']
        un_wrong = ((pr == 1 - lab).all(0))
        seen = {}
        for f in [x for x in SRC if x != U]:
            k, l, p = L[f]['in_source_reference']
            for i, kk in enumerate(k):
                if kk[0] == U: seen[kk] = (l[i], (p[:, i] == 1 - l[i]).all())
        sl = np.array([v[0] for v in seen.values()]); sw = np.array([v[1] for v in seen.values()])
        r = dict(encoder=name, unseen=U, n_unseen=len(lab), unseen_unanimous_disagree=round(float(un_wrong.mean()), 4),
                 unseen_on_positives=round(float(un_wrong[lab == 1].mean()), 4), unseen_on_negatives=round(float(un_wrong[lab == 0].mean()), 4),
                 n_seen_distinct=len(seen), seen_unanimous_disagree=round(float(sw.mean()), 4),
                 seen_on_positives=round(float(sw[sl == 1].mean()), 4), seen_on_negatives=round(float(sw[sl == 0].mean()), 4))
        rows.append(r); print(r, flush=True)
with open(OUT, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
