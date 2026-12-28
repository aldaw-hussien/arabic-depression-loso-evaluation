# Purpose : Same-source loss of each of the five seeds (minimum, mean, maximum).
# Inputs  : <predictions dir> <out csv>.
# Produces: results/registered_run_analyses/per_seed_loss_registered.csv. Section 4.1 (text).
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Additional, NOT registered. Seed-to-seed spread of the same-source loss (seen minus unseen macro-F1) of the REGISTERED encoder runs.

Table 4 gives the loss of the five-seed vote with a bootstrap interval over TEXTS only; the seed-to-seed spread is not propagated into any interval.
This script computes the loss separately for each of the five seeds (seen = mean of the two folds' macro-F1 on the source's rows of the reference
part; unseen = macro-F1 on the unseen source), and reports the minimum, mean and maximum over seeds and how many seeds give a positive loss.
Registered prediction files only (ids, labels, predictions); no text, no platform mixing.
Usage: python3 -I per_seed_same_source_loss.py PREDICTIONS_DIR OUT_CSV"""
import json, sys, csv, numpy as np
P, OUT = sys.argv[1], sys.argv[2]
SRC = ['AraDepSu', 'DCAT10', 'AMG']
ENC = {'AraBERT': 'aubmindlab_bert-base-arabertv02', 'MARBERT': 'UBC-NLP_MARBERT', 'CAMeLBERT': 'CAMeL-Lab_bert-base-arabic-camelbert-mix'}
def f1m(l, p):
    tp = ((l == 1) & (p == 1)).sum(); fn = ((l == 1) & (p == 0)).sum(); fp = ((l == 0) & (p == 1)).sum(); tn = ((l == 0) & (p == 0)).sum()
    return (2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fn + fp)) / 2
out = []
for e, pre in ENC.items():
    for U in SRC:
        losses = []
        for s in range(1, 6):
            un = json.load(open(f'{P}/{pre}__original__{U}__seed{s}.json'))['test_unseen_source']['rows']
            fu = f1m(np.array([r[2] for r in un]), np.array([r[3] for r in un]))
            fs = []
            for f in [x for x in SRC if x != U]:
                rr = [r for r in json.load(open(f'{P}/{pre}__original__{f}__seed{s}.json'))['in_source_reference']['rows'] if r[0] == U]
                fs.append(f1m(np.array([r[2] for r in rr]), np.array([r[3] for r in rr])))
            losses.append(float(np.mean(fs) - fu))
        out.append(dict(encoder=e, unseen=U, loss_min=round(min(losses), 4), loss_mean=round(float(np.mean(losses)), 4), loss_max=round(max(losses), 4),
                        seeds_with_positive_loss=sum(x > 0 for x in losses), per_seed=' '.join(f'{x:.3f}' for x in losses)))
        print(out[-1])
with open(OUT, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
