"""Read-only, bounded-memory corpus audit. All outputs live beside this script."""
import argparse,collections,ctypes,hashlib,json,os,pathlib,re,resource,sqlite3,time,unicodedata
import numpy as np
import pyarrow.parquet as pq
import xxhash

ROOT=pathlib.Path(__file__).resolve().parent.parent
OUT=pathlib.Path(__file__).resolve().parent
SPACE=re.compile(r'\s+'); WORD=re.compile(r'\w+'); CONTROL=re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f]')
def norm(t):return SPACE.sub(' ',unicodedata.normalize('NFKC',t).casefold()).strip()
def family(s):return 'stack-edu' if s.startswith('stack-edu/') else s
def rows(split):
 for f in sorted((ROOT/split).glob('*.parquet')):
  for batch in pq.ParquetFile(f).iter_batches(batch_size=128,use_threads=False):
   yield from batch.to_pylist()
def dump(name,obj):
 (OUT/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False))
def identity(s,m):
 if s=='project-gutenberg':return 'book:'+str(m.get('id'))
 if s=='wikipedia-en':return 'wiki:'+str(m.get('id'))
 if s=='wikinews-en':return 'news:'+str(m.get('wiki_page_id'))
 if s=='pes2o-v2':return 'paper:'+str(m.get('id'))
 if s=='stack-edu':return 'blob:'+str(m.get('blob_id'))
 u=m.get('url') or m.get('meta',{}).get('url')
 if u:
  u=re.sub(r'^https?://(?:www\.)?','',u.lower()).split('#')[0].rstrip('/')
  return 'url:'+u
 return None
def shingles(words):return {xxhash.xxh64_intdigest(' '.join(words[i:i+5])) for i in range(max(0,len(words)-4))}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--limit',type=int);a=ap.parse_args();suffix='_pilot' if a.limit else ''
 start=time.time();lib=ctypes.CDLL(str(OUT/'fingerprints.so'))
 lib.add_validation.argtypes=[ctypes.c_char_p,ctypes.c_size_t,ctypes.c_int];lib.add_validation.restype=ctypes.c_int
 lib.query.argtypes=[ctypes.c_char_p,ctypes.c_size_t,ctypes.POINTER(ctypes.c_int),ctypes.POINTER(ctypes.c_int),ctypes.c_int,ctypes.POINTER(ctypes.c_int)]
 lib.index_size.restype=ctypes.c_size_t
 vals=list(rows('validation'));v_ids={r['document_id']:i for i,r in enumerate(vals)};v_raw=collections.defaultdict(list);v_norm=collections.defaultdict(list);v_identity=collections.defaultdict(list)
 vsh=[];vf=[];vn=[]
 for i,r in enumerate(vals):
  t=norm(r['text']);vn.append(t);b=t.encode();vf.append(lib.add_validation(b,len(b),i));vsh.append(shingles(WORD.findall(t)))
  v_raw[hashlib.sha256(r['text'].encode()).digest()].append(i);v_norm[hashlib.sha256(b).digest()].append(i)
  m=json.loads(r['metadata_json']);key=identity(family(r['source_id']),m)
  if key:v_identity[key].append(i)
 print(json.dumps({'phase':'validation_index','docs':len(vals),'fingerprints':lib.index_size(),'rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}),flush=True)
 db=sqlite3.connect(OUT/('records'+suffix+'.sqlite'));db.execute('PRAGMA journal_mode=OFF');db.execute('PRAGMA synchronous=OFF');db.execute('PRAGMA cache_size=-65536')
 db.execute('DROP TABLE IF EXISTS docs');db.execute('CREATE TABLE docs(split TEXT,id TEXT,source TEXT,raw BLOB,norm BLOB,identity TEXT,words INTEGER,bytes INTEGER,chars INTEGER,score REAL,language_score REAL,rank BLOB,meta TEXT)')
 stats={};samples=collections.defaultdict(list);exact=[];ident=[];best={};candidates=0;strong=[];ids=(ctypes.c_int*len(vals))();counts=(ctypes.c_int*len(vals))();total=ctypes.c_int()
 overlapfile=(OUT/('overlaps'+suffix+'.jsonl')).open('w')
 for split in ['validation','train','anneal']:
  n=0;pending=[]
  for r in rows(split):
   s=family(r['source_id']);m=json.loads(r['metadata_json']);text=r['text'];t=norm(text);b=text.encode();nb=t.encode();ws=WORD.findall(t);nw=len(ws);raw=hashlib.sha256(b).digest();nh=hashlib.sha256(nb).digest();key=identity(s,m)
   st=stats.setdefault(split,{}).setdefault(s,collections.Counter());st.update(docs=1,bytes=len(b),chars=len(text),words=nw,whitespace_words=len(text.split()),empty=not text.strip(),replacement_chars=text.count('\ufffd'),control_chars=len(CONTROL.findall(text)),redacted_docs=bool(re.search(r'<(?:EMAIL|PHONE|IP_ADDRESS|SECRET|PRIVATE_KEY)>',text)),redaction_markers=len(re.findall(r'<(?:EMAIL|PHONE|IP_ADDRESS|SECRET|PRIVATE_KEY)>',text)),html_docs=bool(re.search(r'<(?:html|div|script|body)\b',text,re.I)))
   if 'detected_licenses' in m:
    for lic in m['detected_licenses']:st['license:'+lic]+=1
   if 'language' in m:st['language:'+str(m['language'])]+=1
   if 'format' in m:st['format:'+str(m['format'])]+=1
   for mk in m:st['metadata:'+mk]+=1
   # Stable sample = five lowest xxHash64 document IDs per source and split.
   rank=xxhash.xxh64_intdigest(r['document_id']);sk=(split,s)
   sample={'rank':rank,'id':r['document_id'],'source':r['source_id'],'words':nw,'metadata':m,'head':text[:1600],'middle':text[max(0,len(text)//2-400):len(text)//2+400],'tail':text[-700:]}
   if len(samples[sk])<5 or rank<max(z['rank'] for z in samples[sk]):samples[sk].append(sample);samples[sk].sort(key=lambda z:z['rank']);samples[sk]=samples[sk][:5]
   pending.append((split,r['document_id'],s,raw,nh,key,nw,len(b),len(text),m.get('score'),m.get('language_score'),rank.to_bytes(8,'big'),r['metadata_json']))
   if split!='validation':
    for typ,h,index in [('document_id',r['document_id'],v_ids),('raw_text',raw,v_raw),('normalized_text',nh,v_norm)]:
     if h in index:exact.append({'type':typ,'split':split,'training':r['document_id'],'validation':index[h]})
    if key in v_identity:ident.append({'identity':key,'split':split,'training':r['document_id'],'validation':[vals[i]['document_id'] for i in v_identity[key]]})
    k=lib.query(nb,len(nb),ids,counts,len(vals),ctypes.byref(total))
    possible=[(ids[j],counts[j]) for j in range(k)]
    if possible:
     sh=shingles(ws)
     for vi,hits in possible:
      candidates+=1;vs=vsh[vi];intersection=len(sh&vs);union=len(sh)+len(vs)-intersection
      jac=intersection/union if union else 0;vc=intersection/len(vs) if vs else 0;tc=intersection/len(sh) if sh else 0
      o={'validation':vals[vi]['document_id'],'validation_index':vi,'validation_source':family(vals[vi]['source_id']),'training':r['document_id'],'training_source':s,'split':split,'anchor_hits':hits,'jaccard5':jac,'validation_containment5':vc,'training_containment5':tc,'shared_5grams':intersection,'validation_words':len(WORD.findall(vn[vi])),'training_words':nw}
      if vi not in best or jac>best[vi]['jaccard5']:best[vi]=o
      if jac>=.5 or (max(vc,tc)>=.5 and intersection>=50):
       strong.append(o);overlapfile.write(json.dumps(dict(o,training_text=text),ensure_ascii=False)+'\n')
   n+=1
   if len(pending)>=2048:db.executemany('INSERT INTO docs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)',pending);db.commit();pending=[]
   if n%100000==0:print(json.dumps({'split':split,'docs':n,'seconds':round(time.time()-start,1),'rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'candidates':candidates,'strong_pairs':len(strong)}),flush=True)
   if a.limit and split!='validation' and n>=a.limit:break
  if pending:db.executemany('INSERT INTO docs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)',pending);db.commit()
  print(json.dumps({'phase':'split_done','split':split,'docs':n,'seconds':round(time.time()-start,1),'rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}),flush=True)
 overlapfile.close()
 result={'stats':stats,'exact_validation_matches':exact,'identity_validation_matches':ident,'near_candidate_pairs':candidates,'strong_pairs':strong,'best_jaccard_per_validation':list(best.values()),'runtime_seconds':time.time()-start,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'method':{'normalization':'Unicode NFKC + casefold + whitespace collapse','fingerprint':'64-byte shingles, 64-shingle minimum windows, all validation and all train+anneal','candidate':'at least 3 distinct shared fingerprints','verification':'exact sets of normalized Unicode word 5-grams (xxh64 hashes)','strong':'Jaccard >=0.5 OR containment either way >=0.5 and >=50 shared 5-grams','words':'Unicode regex \\w+'}}
 dump('audit'+suffix+'.json',result);dump('samples'+suffix+'.json',{f'{k[0]}/{k[1]}':v for k,v in samples.items()})
 print(json.dumps({'phase':'done','seconds':result['runtime_seconds'],'peak_rss_mib':result['peak_rss_mib'],'strong_pairs':len(strong)}),flush=True)
if __name__=='__main__':main()
