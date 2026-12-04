#include <algorithm>
#include <cstdint>
#include <deque>
#include <unordered_map>
#include <unordered_set>
#include <vector>
// Validation-centred winnowing: 64-byte grams, minima in 64-gram windows.
// A common normalized 127-byte span necessarily has a common fingerprint.
static uint64_t mix(uint64_t x){x^=x>>30;x*=0xbf58476d1ce4e5b9ULL;x^=x>>27;x*=0x94d049bb133111ebULL;return x^(x>>31);}
static std::vector<uint64_t> fp(const unsigned char*s,size_t n){
 std::vector<uint64_t> out;if(n<64)return out;
 uint64_t h=0,p=1;for(int i=0;i<64;i++){h=h*257+s[i]+1;if(i<63)p*=257;}
 std::deque<std::pair<uint64_t,size_t>> q;
 for(size_t i=0;i+64<=n;i++){
  if(i)h=(h-(s[i-1]+1)*p)*257+s[i+63]+1;
  uint64_t v=mix(h);while(!q.empty()&&q.back().first>=v)q.pop_back();q.emplace_back(v,i);
  while(q.front().second+64<=i)q.pop_front();
  if(i>=63&&(out.empty()||out.back()!=q.front().first))out.push_back(q.front().first);
 }
 std::sort(out.begin(),out.end());out.erase(std::unique(out.begin(),out.end()),out.end());return out;
}
static std::unordered_map<uint64_t,std::vector<int>> index_;
static std::vector<int> sizes_;
extern "C" {
int add_validation(const unsigned char*s,size_t n,int id){auto v=fp(s,n);if((int)sizes_.size()<=id)sizes_.resize(id+1);sizes_[id]=v.size();for(auto h:v)index_[h].push_back(id);return v.size();}
int query(const unsigned char*s,size_t n,int*ids,int*counts,int cap,int*total){
 auto v=fp(s,n);*total=v.size();std::unordered_map<int,int> hits;
 for(auto h:v){auto it=index_.find(h);if(it==index_.end())continue;for(auto id:it->second)hits[id]++;}
 int k=0;for(auto p:hits)if(p.second>=3&&k<cap){ids[k]=p.first;counts[k]=p.second;k++;}return k;
}
size_t index_size(){return index_.size();}
}
