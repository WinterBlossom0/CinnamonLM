"""Summarize completed audit; check rank membership, duplicates, and overlap evidence."""
import collections,ctypes,difflib,hashlib,json,pathlib,re,resource,sqlite3,time
import numpy as np
import pyarrow.parquet as pq
import xxhash
from audit import ROOT,OUT,rows,norm,WORD,shingles,dump,family

def main():
 start=time.time()
 d=json.loads((OUT/'audit.json').read_text());db=sqlite3.connect(OUT/'records.sqlite');db.execute('PRAGMA temp_store=MEMORY');db.execute('PRAGMA cache_size=-65536')
 summary={'groups':[],'duplicates':{},'rank_separation':{}}
 sm=json.loads((ROOT/'manifests/split-manifest.json').read_text());summary['membership_checks']={};summary['metadata_checks']={}
 for sp in ['validation','train','anneal']:
  h=hashlib.sha256();mh=hashlib.sha256()
  for id,meta in db.execute('SELECT id,meta FROM docs WHERE split=?',(sp,)):
   h.update((id+'\n').encode());mh.update((id+'\0'+meta+'\n').encode())
  summary['membership_checks'][sp]=h.hexdigest()==sm[sp]['membership_sha256']
  summary['metadata_checks'][sp]=mh.hexdigest()==sm[sp]['metadata_sha256']
 for split,source,n,w,b in db.execute('SELECT split,source,count(*),sum(words),sum(bytes) FROM docs GROUP BY split,source'):
  lens=np.array([r[0] for r in db.execute('SELECT words FROM docs WHERE split=? AND source=?',(split,source))]);summary['groups'].append({'split':split,'source':source,'docs':n,'words':w,'bytes':b,'word_quantiles':dict(zip(['min','p10','p50','p90','p99','max'],map(float,np.quantile(lens,[0,.1,.5,.9,.99,1]))))})
 for field in ['id','raw','norm']:
  groups=db.execute(f'SELECT {field},count(*),group_concat(DISTINCT split) FROM docs GROUP BY {field} HAVING count(*)>1').fetchall()
  summary['duplicates'][field]={'duplicate_groups':len(groups),'extra_documents':sum(r[1]-1 for r in groups),'cross_split_groups':sum(',' in r[2] for r in groups),'examples':[{'hash':r[0].hex() if isinstance(r[0],bytes) else r[0],'count':r[1],'splits':r[2]} for r in groups[:10]]}
 print('profile_and_exact_done',round(time.time()-start,1),flush=True)
 # Validate the empirically identified published hash ordering over EVERY retained ID.
 sm=json.loads((ROOT/'manifests/split-manifest.json').read_text());seed=sm['validation']['seed'];aseed=sm['anneal']['seed'];rankstats={};arankstats={};bad_eligible=0;canonmeta=0;metadata_invalid=0;code=collections.Counter();repo_val=set();repo_train=set();bookval=set();booktrain=set();remids=set(pq.read_table(ROOT/'manifests/removals.parquet',columns=['document_id'])['document_id'].to_pylist());retained_removed=[]
 for split,id,s,mt in db.execute('SELECT split,id,source,meta FROM docs'):
  if id in remids:retained_removed.append(id)
  try:m=json.loads(mt)
  except Exception:metadata_invalid+=1;continue
  canonmeta+=mt==json.dumps(m,sort_keys=True,separators=(',',':'),ensure_ascii=False)
  rank=xxhash.xxh64_intdigest(seed+'\x00'+id);st=rankstats.setdefault(s,{'validation_max':0,'other_min':2**64,'nval':0})
  if split=='validation':st['validation_max']=max(st['validation_max'],rank);st['nval']+=1
  else:st['other_min']=min(st['other_min'],rank)
  if split=='anneal' and (s not in sm['anneal']['source_target_tokens'] or (s=='fineweb-edu' and m.get('score',-1)<3.25)):bad_eligible+=1
  if split!='validation' and s in sm['anneal']['source_target_tokens'] and (s!='fineweb-edu' or m.get('score',-1)>=3.25):
   rank=xxhash.xxh64_intdigest(aseed+'\x00'+id);st=arankstats.setdefault(s,{'anneal_max':0,'train_min':2**64})
   if split=='anneal':st['anneal_max']=max(st['anneal_max'],rank)
   else:st['train_min']=min(st['train_min'],rank)
  if s=='stack-edu':
   (repo_val if split=='validation' else repo_train).add(m.get('repo_name'))
   ls=m.get('detected_licenses',[]);code['docs']+=1;code['empty_licenses']+=not bool(ls);code['copyleft_docs']+=any(re.search(r'(^|[^A-Z])(?:AGPL|LGPL|GPL)-',lic) for lic in ls);code['unknown_license_docs']+=any('unknown' in lic for lic in ls)
  if s=='project-gutenberg':(bookval if split=='validation' else booktrain).add(str(m.get('id')).split('-')[0])
 for s,st in rankstats.items():st['prefix_membership_verified']=st['validation_max']<st['other_min']
 for s,st in arankstats.items():st['prefix_membership_verified']=st['anneal_max']<st['train_min']
 summary.update(rank_separation=rankstats,anneal_rank_separation=arankstats,anneal_ineligible_documents=bad_eligible,canonical_metadata_docs=canonmeta,invalid_metadata=metadata_invalid,code_license=code,code_repos={'validation':len(repo_val),'training':len(repo_train),'shared':len(repo_val&repo_train)},shared_gutenberg_base_ids=sorted(bookval&booktrain),retained_removed_ids=retained_removed)
 print('rank_and_metadata_done',round(time.time()-start,1),flush=True)
 vals=list(rows('validation'));vlookup={r['document_id']:r for r in vals};near=d['strong_pairs']
 lib=ctypes.CDLL(str(OUT/'fingerprints.so'));lib.add_validation.argtypes=[ctypes.c_char_p,ctypes.c_size_t,ctypes.c_int];lib.query.argtypes=[ctypes.c_char_p,ctypes.c_size_t,ctypes.POINTER(ctypes.c_int),ctypes.POINTER(ctypes.c_int),ctypes.c_int,ctypes.POINTER(ctypes.c_int)]
 norms=[norm(r['text']) for r in vals];vsh=[shingles(WORD.findall(t)) for t in norms]
 for i,t in enumerate(norms):b=t.encode();lib.add_validation(b,len(b),i)
 internal=[];ids=(ctypes.c_int*len(vals))();counts=(ctypes.c_int*len(vals))();total=ctypes.c_int()
 for i,t in enumerate(norms):
  b=t.encode();k=lib.query(b,len(b),ids,counts,len(vals),ctypes.byref(total))
  for j in list(ids[:k]):
   if j<=i:continue
   sh=vsh[i];sj=vsh[j];inter=len(sh&sj);jac=inter/len(sh|sj) if sh or sj else 0;cont=inter/min(len(sh),len(sj)) if sh and sj else 0
   if jac>=.5 or (cont>=.5 and inter>=50):internal.append({'i':i,'j':j,'id_i':vals[i]['document_id'],'id_j':vals[j]['document_id'],'jaccard5':jac,'containment5':cont,'shared_5grams':inter})
 summary['validation_internal_strong_pairs']=internal
 thresholds={}
 for t in [.5,.8,.9]:
  p=[r for r in near if r['jaccard5']>=t];thresholds[str(t)]={'pairs':len(p),'validation_documents':len({r['validation'] for r in p}),'training_documents':len({r['training'] for r in p})}
 summary['near_thresholds']=thresholds;summary['strong_pair_sources']=dict(collections.Counter(r['validation_source']+' <- '+r['training_source'] for r in near));summary['strong_validation_documents']=len({r['validation'] for r in near});summary['strong_training_documents']=len({r['training'] for r in near})
 summary['validation_containment_thresholds']={str(t):{'pairs':len([r for r in near if r['validation_containment5']>=t]),'validation_docs':len({r['validation'] for r in near if r['validation_containment5']>=t})} for t in [.5,.8,.9]}
 # Exact word sequence matching on every strong pair, preserving inspectable excerpts.
 pairdetails=[];covered={};vevidence={};out=(OUT/'overlap_details.jsonl').open('w');wanted={r['training'] for r in near};trainingmeta={id:json.loads(meta) for id,meta in db.execute('SELECT id,meta FROM docs') if id in wanted}
 for line in (OUT/'overlaps.jsonl').open():
  r=json.loads(line);vi=r['validation'];v=vlookup[vi];vw=WORD.findall(norm(v['text']));tw=WORD.findall(norm(r.pop('training_text')));matcher=difflib.SequenceMatcher(None,vw,tw,autojunk=False);blocks=matcher.get_matching_blocks();big=[b for b in blocks if b.size>=30];longest=max(blocks,key=lambda b:b.size)
  covered.setdefault(vi,np.zeros(len(vw),dtype=np.bool_))
  for b in big:covered[vi][b.a:b.a+b.size]=True
  r['longest_verbatim_words']=longest.size;r['shared_passage']=' '.join(vw[longest.a:longest.a+min(60,longest.size)]);r['validation_metadata']=json.loads(v['metadata_json']);r['training_metadata']=trainingmeta[r['training']];r['matched_words_in_blocks_30plus']=sum(b.size for b in big);pairdetails.append(r);out.write(json.dumps(r,ensure_ascii=False)+'\n')
 out.close();summary['near_pair_details']=sorted(pairdetails,key=lambda r:(r['jaccard5'],r['longest_verbatim_words']),reverse=True)
 summary['strong_passage_coverage']={'validation_docs_with_30word_span':sum(bool(a.any()) for a in covered.values()),'words_in_union_of_30plus_word_matching_blocks':sum(int(a.sum()) for a in covered.values()),'docs_with_100word_span':len({r['validation'] for r in pairdetails if r['longest_verbatim_words']>=100}),'maximum_verbatim_span_words':max((r['longest_verbatim_words'] for r in pairdetails),default=0)}
 # Effective number of equally weighted documents for a word-weighted average.
 wl=np.array([r[0] for r in db.execute("SELECT words FROM docs WHERE split='validation'")],dtype=np.float64);summary['validation_word_weight_ess']=float(wl.sum()**2/(wl@wl));summary['largest_validation_word_share']=float(wl.max()/wl.sum());summary['validation_words']=int(wl.sum());summary['memory_peak_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
 dump('review.json',summary);print(json.dumps({k:v for k,v in summary.items() if k not in ['groups','near_pair_details']},indent=2))
if __name__=='__main__':main()
