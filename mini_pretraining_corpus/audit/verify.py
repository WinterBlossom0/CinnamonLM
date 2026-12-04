"""Verify local release integrity, manifest arithmetic, and rank encodings."""
import collections,hashlib,json,pathlib,sqlite3,time
import pyarrow.parquet as pq
import xxhash
P=pathlib.Path(__file__).resolve().parent.parent;O=pathlib.Path(__file__).parent
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(n):return json.loads((P/'manifests'/n).read_text())
def main():
 checks=[];export=read('parquet-export-manifest.json');release=read('release-manifest.json')
 for f in export['files']:
  p=P/f['path'];h=sha(p);checks.append({'path':f['path'],'sha256_ok':h==f['sha256'],'size_ok':p.stat().st_size==f['bytes'],'rows_ok':pq.ParquetFile(p).metadata.num_rows==f['rows'],'sha256':h})
 for f,h in release['source_manifest_sha256s'].items():checks.append({'path':'manifests/'+f,'sha256_ok':sha(P/'manifests'/f)==h})
 for key,f in [('parquet_export_manifest_sha256','parquet-export-manifest.json'),('split_manifest_sha256','split-manifest.json'),('tokenizer_manifest_sha256','tokenizers.json')]:checks.append({'path':'manifests/'+f,'sha256_ok':sha(P/'manifests'/f)==release[key]})
 rem=pq.read_table(P/'manifests/removals.parquet').to_pylist();rr={'rows':len(rem),'distinct_ids':len({r['document_id'] for r in rem}),'propagation':dict(collections.Counter(r['propagation'] for r in rem)),'rules':dict(collections.Counter(r['match_rule'] for r in rem)),'benchmarks':dict(collections.Counter(r['benchmark'] for r in rem)),'tokens_removed':sum(r['removed_tokens'] for r in rem)}
 result={'checks':checks,'removals':rr}
 # Derive whether common seed encodings separate validation from a pilot subset.
 db=sqlite3.connect(O/'records_pilot.sqlite');rs=db.execute("SELECT split,id,source FROM docs WHERE source='fineweb-edu'").fetchall();seed=read('split-manifest.json')['validation']['seed'];sb=seed.encode();H=xxhash.xxh64_intdigest
 funcs={'unseeded':lambda s:H(s),'xxh_seed':lambda s:H(s,seed=H(sb)),'sha_seed_big':lambda s:H(s,seed=int.from_bytes(hashlib.sha256(sb).digest()[:8],'big')),'sha_seed_little':lambda s:H(s,seed=int.from_bytes(hashlib.sha256(sb).digest()[:8],'little'))}
 for sep in ['','\x00',':','/','\n','|','-']:
  funcs['prefix_'+repr(sep)]=lambda s,sep=sep:H(seed+sep+s)
  funcs['suffix_'+repr(sep)]=lambda s,sep=sep:H(s+sep+seed)
 rank=[]
 for name,fn in funcs.items():
  vr=[fn(r[1]) for r in rs if r[0]=='validation'];tr=[fn(r[1]) for r in rs if r[0]!='validation'];rank.append({'encoding':name,'validation_max_fraction':max(vr)/2**64,'training_min_fraction':min(tr)/2**64,'separated':max(vr)<min(tr)})
 result['pilot_rank_encodings']=rank
 (O/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
