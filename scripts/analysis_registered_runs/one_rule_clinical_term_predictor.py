# Purpose : Arithmetic on published counts: what a rule "depressed iff the text contains a clinical term" would score.
# Inputs  : None (counts typed in the script from Table 1 and Tables S14 and S22).
# Produces: results/registered_run_analyses/one_rule_clinical_term_predictor.txt (printed output). Section 4.6 (text).
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Additional, NOT registered. How far does a trivial rule "depressed iff the text contains a clinical term" get on each unseen source?

Inputs are PUBLISHED COUNTS only (Table 1 and Supplement Tables S14/S22 of the paper): number of texts, number of positives, number of texts that
contain a clinical term and the (rounded) positive share among them. No file and no text is read. Because the positive share is rounded to whole
percent (73, 100, 29), the result is approximate (about +/-0.01); the exact figure needs the stored word-presence flags (cuepresence folders), which
hold counts but not row ids, or a CPU pass over the private text (not done).
Usage: python3 -I one_rule_clinical_term_predictor.py"""
rows = {'AraDepSu': dict(n=20095, pos=7563, with_term=537, pos_share=0.73),
        'DCAT10': dict(n=9898, pos=4951, with_term=1627, pos_share=1.00),
        'AMG': dict(n=3067, pos=651, with_term=178, pos_share=0.29)}
for k, r in rows.items():
    tp = round(r['with_term'] * r['pos_share']); fp = r['with_term'] - tp; fn = r['pos'] - tp; tn = (r['n'] - r['pos']) - fp
    f1p = 2 * tp / (2 * tp + fp + fn); f1n = 2 * tn / (2 * tn + fn + fp)
    print(f"{k}: TP={tp} FP={fp} FN={fn} TN={tn}  recall(pos)={tp/(tp+fn):.3f} precision={tp/(tp+fp):.3f}  macro-F1={(f1p+f1n)/2:.3f}")
