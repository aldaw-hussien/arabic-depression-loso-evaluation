# Purpose : Cleans the four public sources (normalisation, removal of repeated texts, conflicting labels and cross-source shared texts, label alignment).
# Inputs  : <data dir> with the four source files, <out dir>. Needs the original source texts (AraDepSu texts from its authors).
# Produces: removal_log.csv, clean_summary.json (released) and the private cleaned file (not released). Table 1; Supplement Table S1 (cleaning rows).
# Part of the code-and-results release of the leave-one-source-out study of Arabic depression text classifiers.
# Text data of the sources are not released; see README.txt.

"""Step 1-5 of the pipeline: normalise, remove repeats, resolve conflicts, remove cross-source shared texts, align labels.
Usage: python3 -I build_clean_sources.py <data dir> <out dir>
Rules (same normalisation as the literature review's check_datasets.py):
 R1 repeated text inside one file: keep the first row, log the others.
 R2 a text whose copies in one file carry different labels: remove every copy.
 R3 a text present in more than one source: remove it from every source (no text can sit in training and test).
 Labels: 1 = depressed. AraDepSu: option A = both depression classes positive; option B = suicidal-ideation class set aside."""
import sys,re,unicodedata as U,hashlib,csv,json,collections as C,openpyxl,pandas as pd
D,O=sys.argv[1],sys.argv[2]
dec=lambda s:str(s).replace('_x000D_','\r').replace('\\n','\n')
TASH=re.compile('[\u064B-\u0670\u06D6-\u06ED\u0640]')
def n(s):
    s=U.normalize('NFKC',dec(s)); s=TASH.sub('',s); s=re.sub('[أإآٱ]','ا',s).replace('ى','ي'); return re.sub(r'\s+',' ',s).strip()
def loose(s):  # sensitivity rule for near-duplicates (report only)
    s=re.sub(r'https?://\S+|@\w+|#','',n(s)); s=re.sub(r'[^\u0621-\u064A ]','',s); s=re.sub(r'(.)\1+',r'\1',s); return re.sub(r'\s+','',s)
H=lambda s:hashlib.sha256(s.encode('utf-8')).hexdigest()[:16]
def rx(f):
    ws=openpyxl.load_workbook(f,read_only=True).active
    return [(i+2,r[0].data_type,r[0].value,r[1].value) for i,r in enumerate(ws.iter_rows(min_row=2))]
rows=[]  # source,row_id,text,raw_label
for part in ['train','test']:
    for i,t,x,l in rx(f'{D}/AraDepSu_{part}.xlsx'):
        if t!='e': rows.append(('AraDepSu',f'{part}:{i}',x,l))
d=pd.read_excel(f'{D}/DCAT10_Arabic_Depression_10.000_Tweets.xlsx',keep_default_na=False)
rows+=[('DCAT10',str(i+2),t,str(l)) for i,(t,l) in enumerate(zip(d.tweet,d.label))]
d=pd.read_csv(f'{D}/ArabMindGuard(AMG).csv'); rows+=[('AMG',str(i+2),t,str(l)) for i,(t,l) in enumerate(zip(d.Tweets,d.Label))]
d=pd.read_csv(f'{D}/Alhuri_newVersion-2Cleaned.csv'); rows+=[('Alhuri',str(i+2),t,str(l)) for i,(t,l) in enumerate(zip(d.Tweets,d.Label))]
df=pd.DataFrame(rows,columns=['source','row_id','text','raw']); df['key']=df.text.map(n); df['h']=df.key.map(H)
log=[]; stats={'rows_in':df.source.value_counts().to_dict()}
empty=df.key==''
for _,r in df[empty].iterrows(): log.append((r.source,r.row_id,r.h,'empty after normalisation'))
df=df[~empty]
# R2 conflicts within file
g=df.groupby(['source','key']).raw.nunique(); conf=set(g[g>1].index)
m=df.set_index(['source','key']).index.isin(conf)
for _,r in df[m].iterrows(): log.append((r.source,r.row_id,r.h,'R2 same text, different labels in one file'))
df=df[~m]
# R1 repeats
dup=df.duplicated(['source','key'],keep='first')
for _,r in df[dup].iterrows(): log.append((r.source,r.row_id,r.h,'R1 repeated text in one file'))
df=df[~dup]
# R3 shared across sources
nsrc=df.groupby('key').source.nunique(); shared=set(nsrc[nsrc>1].index)
m=df.key.isin(shared)
for _,r in df[m].iterrows(): log.append((r.source,r.row_id,r.h,'R3 text present in more than one source'))
df=df[~m]
def lab(r):
    s=r.source
    if s=='AraDepSu': return {'Non-depression':0,'Depression Mood':1,'Depression With Suicidal Ideation':1}[r.raw]
    if s=='DCAT10': return {'1':1,'0':0}[r.raw]
    return {'1':1,'2':0}[r.raw]
df['label_A']=df.apply(lab,axis=1)
df['label_B']=df.apply(lambda r: None if r.raw=='Depression With Suicidal Ideation' else r.label_A,axis=1)
df['label_3class']=df.apply(lambda r: r.raw if r.source=='AraDepSu' else '',axis=1)
# near-duplicate sensitivity (report only)
df['lk']=df.text.map(loose); ns=df.groupby('lk').source.nunique(); stats['near_dup_cross_source_texts_loose_rule']=int((ns>1).sum())
stats['near_dup_within_source_loose_rule']={s:int(len(g)-g.lk.nunique()) for s,g in df.groupby('source')}
import os; os.makedirs(O,exist_ok=True)
pd.DataFrame(log,columns=['source','row_id','sha256_16_of_normalised_text','reason']).drop(columns='sha256_16_of_normalised_text').to_csv(f'{O}/removal_log.csv',index=False)  # released log: source, row index and reason only (no text-derived value)
df[['source','row_id','text','raw','label_A','label_B','label_3class','h']].rename(columns={'h':'sha256_16_of_normalised_text','raw':'raw_label'}).to_csv(f'{O}/clean_sources_INTERNAL_not_for_release.csv',index=False,encoding='utf-8-sig')
lg=pd.DataFrame(log,columns=['source','row','h','reason']); stats['removed_by_reason']=lg.groupby(['source','reason']).size().unstack(fill_value=0).to_dict('index')
stats['kept']=df.source.value_counts().to_dict(); stats['kept_label_A']={s:{str(k):int(v) for k,v in g.label_A.value_counts().items()} for s,g in df.groupby('source')}
stats['kept_label_B']={s:{str(k):int(v) for k,v in g.label_B.value_counts().items()} for s,g in df.groupby('source')}
stats['reconciliation']={s:{'in':int(stats['rows_in'][s]),'kept':int(stats['kept'][s]),'removed':int((lg.source==s).sum())} for s in stats['kept']}
stats['texts_total_kept']=int(len(df))
json.dump(stats,open(f'{O}/clean_summary.json','w'),indent=1,ensure_ascii=False); print(json.dumps(stats,indent=1,ensure_ascii=False))
