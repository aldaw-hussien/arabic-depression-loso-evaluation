# Purpose : Label purity of every listed word in each source (counts and shares).
# Inputs  : <build dir> <cue lists> <out csv>; needs the private cleaned file.
# Produces: results/registered_run_analyses/cue_word_label_purity_counts_by_source.csv. Section 4.6 (text).
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Additional analysis (not registered): label purity of every word of the approved per-fold cue lists, per source.
For each fold's listed words (clinical, feeling/symptom, dialect/function; the lists are the published approved lists) and for each of the three sources: the number of texts of the source that contain the word (the paper's word expression, exact token match), and the share of those texts labelled depressed (label A).
Words are from the published list; only counts and shares are written, no text. Usage: python3 -I cue_word_label_purity_counts.py <dir with clean csv> <approved cue lists json> <out csv>"""
import sys,json,re,csv,pandas as pd
B,CUE,OUT=sys.argv[1:4]; TOK=re.compile(r'[\u0621-\u064A]{2,}')
df=pd.read_csv(f'{B}/clean_sources_INTERNAL_not_for_release.csv',encoding='utf-8-sig'); df['text']=df.text.astype(str); cues=json.load(open(CUE))
toks=df.text.map(lambda t:set(TOK.findall(t))); rows=[['list_of_fold','word_class','word','source','n_texts_with_word','share_labelled_depressed']]
for f,d in cues.items():
    for cls in ['clinical','feeling_symptom','dialect_function']:
        for w in d[cls]:
            has=toks.map(lambda s:w in s)
            for S in ['AraDepSu','DCAT10','AMG']:
                k=has&(df.source==S); n=int(k.sum()); rows.append([f,cls,w,S,n,round(float(df.label_A[k].mean()),4) if n else ''])
csv.writer(open(OUT,'w',newline='',encoding='utf-8-sig')).writerows(rows); print(len(rows)-1,'rows')
