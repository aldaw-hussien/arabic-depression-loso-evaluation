# Purpose : Seed means and SDs of unseen-source macro-F1 and AUROC of the encoders trained on the main labels and on label B (suicidal-ideation texts set aside); release-time extraction script.
# Inputs  : <stored-scores dir> = results/stored_scores (folders main_folds/ and label_B/); <out csv>.
# Produces: results/stored_score_analyses/ideation_excluded_vs_main_encoder_seed_means.csv. Table S21.
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.
"""Macro-F1 and AUROC are recomputed from the stored rows [source, row_id, position, label, prediction, margin] of the unseen-source part
(the values stored in each file are checked against the recomputation). SD is the sample SD over the five seeds (ddof=1).
Usage: python3 -I ideation_excluded_vs_main_summary.py <stored-scores dir> <out csv>"""
import sys, glob, json, numpy as np, pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
root, out = sys.argv[1].rstrip('/'), sys.argv[2]
ENC = [('AraBERT', 'aubmindlab_bert-base-arabertv02', 'AraBERT_Colab', 'AraBERT'), ('MARBERT', 'UBC-NLP_MARBERT', 'MARBERT', 'MARBERT'), ('CAMeLBERT', 'CAMeL-Lab_bert-base-arabic-camelbert-mix', 'CAMeLBERT', 'CAMeLBERT')]
def scores(folder, tag, kind, src):
    F, A, n = [], [], None
    files = sorted(glob.glob(f'{root}/{folder}/{tag}__{kind}__{src}__seed*.json')); assert len(files) == 5, (folder, src, len(files))
    for fn in files:
        j = json.load(open(fn)); r = j['test_unseen_source']['rows']; y = np.array([x[3] for x in r]); p = np.array([x[4] for x in r]); m = np.array([x[5] for x in r])
        f = f1_score(y, p, average='macro'); a = roc_auc_score(y, m)
        assert abs(f - j['test_unseen_source']['macro_f1']) < 6e-5 and abs(a - j['test_unseen_source']['auroc']) < 6e-5
        F.append(f); A.append(a); n = len(r)
    return n, np.array(F), np.array(A)
rows = []
for enc, tag, mdir, bdir in ENC:
    for src in ['AraDepSu', 'DCAT10', 'AMG']:
        nm, Fm, Am = scores('main_folds/' + mdir, tag, 'probs', src); nb, Fb, Ab = scores('label_B/' + bdir, tag, 'labelB', src)
        rows.append(dict(encoder=enc, unseen=src, n_labelB=nb, n_main=nm, main_f1_mean=round(Fm.mean(), 4), main_f1_sd=round(Fm.std(ddof=1), 4), labelB_f1_mean=round(Fb.mean(), 4), labelB_f1_sd=round(Fb.std(ddof=1), 4), main_auroc_mean=round(Am.mean(), 4), labelB_auroc_mean=round(Ab.mean(), 4)))
pd.DataFrame(rows).to_csv(out, index=False); print(pd.DataFrame(rows).to_string())
