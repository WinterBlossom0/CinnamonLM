"""Count text artefacts and retain bounded examples, reading source files only."""
import collections,json,re,resource,time
from audit import OUT,ROOT,rows,family,dump
PLACEHOLDER=re.compile(r'<(?:EMAIL|PHONE|IP_ADDRESS|SECRET|PRIVATE_KEY)>')
MOJI=re.compile(r'(?:Ã[\x80-\xff]|Â[\x80-\xbf]|â[€™œž€ˆ†“”–])')
def main():
 start=time.time();stats={};examples={}
 for split in ['validation','train','anneal']:
  for r in rows(split):
   s=family(r['source_id']);k=split+'/'+s;t=r['text'];c=stats.setdefault(k,collections.Counter());c['docs']+=1
   placeholders=PLACEHOLDER.findall(t)
   for ph in set(placeholders):c['docs:'+ph]+=1
   for ph in placeholders:c['occurrences:'+ph]+=1
   hits=MOJI.findall(t)
   if hits:c['mojibake_pattern_docs']+=1;c['mojibake_pattern_occurrences']+=len(hits)
   for label,pat in [('phone',re.compile('<PHONE>')),('ip_address',re.compile('<IP_ADDRESS>')),('mojibake',MOJI)]:
    key=k+'/'+label
    if len(examples.get(key,[]))<3:
     match=pat.search(t)
     if match:examples.setdefault(key,[]).append({'id':r['document_id'],'metadata':json.loads(r['metadata_json']),'context':t[max(0,match.start()-140):match.end()+140]})
  print(split,'done',round(time.time()-start,1),flush=True)
 dump('quality.json',{'stats':stats,'examples':examples,'runtime_seconds':time.time()-start,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024})
if __name__=='__main__':main()
