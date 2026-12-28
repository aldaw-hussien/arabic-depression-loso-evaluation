# Purpose : Same-source loss for each of the two folds that train on a source (different training partner).
# Inputs  : <predictions dir> <out csv>.
# Produces: results/registered_run_analyses/seen_part_by_fold_registered.csv. Section 4.1 (text).
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Additional, NOT registered. Is the same-source loss the same for both partner folds? For each model and source U, the macro-F1 on U's rows of
the in-source reference part of EACH of the two folds that train on U (the other training source, the "partner", differs), against the unseen score.
Registered prediction files only (ids, labels, predictions; no text). Encoders: five-seed majority vote; baseline: its single prediction.
Usage: python3 -I seen_part_by_fold_and_partner.py PREDICTIONS_DIR OUT_CSV"""
import json, sys, csv, numpy as np
P, OUT = sys.argv[1], sys.argv[2]
SRC = ['AraDepSu', 'DCAT10', 'AMG']
ENC = {'TF-IDF LR': None, 'AraBERT': 'aubmindlab_bert-base-arabertv02', 'MARBERT': 'UBC-NLP_MARBERT', 'CAMeLBERT': 'CAMeL-Lab_bert-base-arabic-camelbert-mix'}
def f1m(l, p):
    tp = ((l == 1) & (p == 1)).sum(); fn = ((l == 1) & (p == 0)).sum(); fp = ((l == 0) & (p == 1)).sum(); tn = ((l == 0) & (p == 0)).sum()
    return (2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fn + fp)) / 2
def get(pre, fold, part):
    if pre is None:
        r = json.load(open(f'{P}/TFIDF_LR__original__{fold}.json'))[part]['rows']
        return [(x[0], x[2], x[3]) for x in r]
    runs = [json.load(open(f'{P}/{pre}__original__{fold}__seed{s}.json'))[part]['rows'] for s in range(1, 6)]
    vote = (np.array([[x[3] for x in r] for r in runs]).sum(0) >= 3).astype(int)
    return [(x[0], x[2], int(v)) for x, v in zip(runs[0], vote)]
out = []
for m, pre in ENC.items():
    for U in SRC:
        u = get(pre, U, 'test_unseen_source'); fu = f1m(np.array([x[1] for x in u]), np.array([x[2] for x in u]))
        for f in [x for x in SRC if x != U]:
            s = [x for x in get(pre, f, 'in_source_reference') if x[0] == U]
            fs = f1m(np.array([x[1] for x in s]), np.array([x[2] for x in s]))
            out.append(dict(model=m, source=U, seen_in_fold_held_out=f, partner=f, n_seen_rows=len(s), seen_f1=round(float(fs), 4), unseen_f1=round(float(fu), 4), loss=round(float(fs - fu), 4)))
            print(out[-1])
with open(OUT, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
