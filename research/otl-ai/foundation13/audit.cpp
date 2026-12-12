// Exact tuple shingle joins. Hashes accelerate lookup only; equality checks exact words.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>
using U=uint32_t; using H=uint64_t; using W=std::vector<U>;
using S=std::array<U,5>;
constexpr H BASE=0x9e3779b185ebca87ULL;
struct Hash { size_t operator()(const S& s) const { H h=0;for(U x:s)h=h*BASE+x;h^=h>>33;h*=0xff51afd7ed558ccdULL;return h^(h>>33); } };
// A frozen frequency sketch changes ordering only, not exact identity or Jaccard.
// All documents use the same total order; collisions can affect speed, never correctness.
constexpr size_t BINS=1ULL<<23;
std::vector<U> frequency(BINS,0);
U rank(H h){return frequency[h&(BINS-1)];}
struct Order { bool operator()(const S&a,const S&b)const { H x=Hash{}(a),y=Hash{}(b);U ax=rank(x),by=rank(y);if(ax!=by)return ax<by;return x==y?a<b:x<y; }};
void observe(const W&w){for(size_t i=0;i+5<=w.size();++i){S k;std::copy_n(w.begin()+i,5,k.begin());auto &n=frequency[Hash{}(k)&(BINS-1)];if(n!=UINT32_MAX)++n;}}
using SS=std::vector<S>;
SS shingles(const W&w){SS s;for(size_t i=0;i+5<=w.size();++i){S k;std::copy_n(w.begin()+i,5,k.begin());s.push_back(k);}std::sort(s.begin(),s.end(),Order{});s.erase(std::unique(s.begin(),s.end()),s.end());return s;}
size_t prefix(size_t n){return n?n-(4*n+4)/5+1:0;}
bool near(const SS&a,const SS&b){if(a.empty()||b.empty())return false;if(5*std::min(a.size(),b.size())<4*std::max(a.size(),b.size()))return false;size_t i=0,j=0,n=0;Order less;const size_t required=(4*(a.size()+b.size())+8)/9;while(i<a.size()&&j<b.size()){if(n+std::min(a.size()-i,b.size()-j)<required)return false;if(a[i]==b[j]){++i;++j;++n;}else if(less(a[i],b[j]))++i;else ++j;}return n>=required;}
struct Doc{U id;SS s;};
struct Join{
 std::vector<Doc> docs;
 std::unordered_map<S,std::vector<U>,Hash> idx;
 H candidates=0;
 void add(U id,SS s){U p=docs.size();for(size_t j=0;j<prefix(s.size());++j)idx[s[j]].push_back(p);docs.push_back({id,std::move(s)});}
 std::vector<U> query(const SS&s){std::unordered_set<U> hit;for(size_t i=0;i<prefix(s.size());++i){auto it=idx.find(s[i]);if(it!=idx.end())for(U j:it->second)if(5*std::min(s.size(),docs[j].s.size())>=4*std::max(s.size(),docs[j].s.size()))hit.insert(j);}std::vector<U> result;for(U j:hit){++candidates;if(near(s,docs[j].s))result.push_back(docs[j].id);}std::sort(result.begin(),result.end());return result;}
};
struct Ref{U doc,pos;};
struct Passage{
 std::vector<W> docs; std::vector<U> ids;
 std::unordered_multimap<H,Ref> idx;
 H power=1;
 Passage(){for(int i=1;i<32;++i)power*=BASE;}
 template<class F>void windows(const W&w,F f){if(w.size()<32)return;H h=0;for(int i=0;i<32;++i)h=h*BASE+w[i];f(h,0);for(size_t i=32;i<w.size();++i){h=(h-H(w[i-32])*power)*BASE+w[i];f(h,i-31);}}
 void add(U id,W w){U d=docs.size();windows(w,[&](H h,U p){idx.emplace(h,Ref{d,p});});ids.push_back(id);docs.push_back(std::move(w));}
 std::unordered_set<U> query(const W&w){std::unordered_set<U> hits;windows(w,[&](H h,U p){auto [a,b]=idx.equal_range(h);for(;a!=b;++a){auto r=a->second;if(std::equal(w.begin()+p,w.begin()+p+32,docs[r.doc].begin()+r.pos))hits.insert(ids[r.doc]);}});return hits;}
};
bool read(std::ifstream&f,U&id,W&w){U n;if(!f.read(reinterpret_cast<char*>(&id),4)){if(f.eof()&&f.gcount()==0)return false;throw std::runtime_error("truncated id");}if(!f.read(reinterpret_cast<char*>(&n),4)||n==0||n>2000000)throw std::runtime_error("invalid record length");w.resize(n);if(!f.read(reinterpret_cast<char*>(w.data()),4ULL*n))throw std::runtime_error("truncated record");return true;}
void tests(){
 W a(50);for(U i=0;i<a.size();++i)a[i]=i+1;W b=a;b.back()=777;
 Passage p;p.add(1,a);assert(p.query(b).count(1));W c=a;for(U i=0;i<c.size();i+=20)c[i]=900+i;assert(p.query(c).empty());
 Join j;j.add(1,shingles(a));assert(j.query(shingles(b))==std::vector<U>{1});assert(j.query(shingles(W{1,2,3,4,5})).empty());
 H seed=123;auto rnd=[&](){seed=seed*6364136223846793005ULL+1;return seed>>32;};
 for(int trial=0;trial<300;++trial){Join x;std::vector<SS> all;for(U i=0;i<40;++i){SS s;for(U z=0;z<1+rnd()%25;++z)s.push_back(S{U(rnd()%30),2,3,4,5});std::sort(s.begin(),s.end(),Order{});s.erase(std::unique(s.begin(),s.end()),s.end());std::vector<U> expected;for(U q=0;q<all.size();++q){size_t intersection=0;for(const S &a:s)if(std::find(all[q].begin(),all[q].end(),a)!=all[q].end())++intersection;bool brute=!s.empty()&&!all[q].empty()&&5*intersection>=4*(s.size()+all[q].size()-intersection);assert(near(s,all[q])==brute);if(brute)expected.push_back(q);}assert(x.query(s)==expected);all.push_back(s);x.add(i,std::move(s));}}
 std::cout<<"NATIVE_TESTS passed 300 randomized joins and exact passage fixtures\n";
}
int main(int argc,char**argv){
 tests();if(argc==1)return 0;if(argc!=5&&argc!=7)throw std::runtime_error("valid.bin train.bin prefix_last_raw_index rejected.tsv [expected_train valid_rejected.tsv]");
 H expected_train=argc==7?std::stoull(argv[5]):2717493;std::ofstream vrejects;if(argc==7){vrejects.open(argv[6]);if(!vrejects)throw std::runtime_error("validation ledger open failed");}U cutoff=std::stoul(argv[3]);std::ifstream v(argv[1],std::ios::binary),t(argv[2],std::ios::binary);std::ofstream rejects(argv[4]);if(!v||!t||!rejects)throw std::runtime_error("file open failed");
 U id;W w;
 // Prepass only the indexed population, freeze before building either index.
 while(read(v,id,w))observe(w);
 while(read(t,id,w)){if(id>cutoff)break;observe(w);}
 v.clear();v.seekg(0);t.clear();t.seekg(0);
 tests();
 Passage passages;Join heldout,prefix_join;H vn=0,tn=0,vp=0,vj=0,tp=0,tj=0,within=0,pn=0,pr=0,empty=0,train_pass_pairs=0,train_near_pairs=0;
 while(read(v,id,w)){auto a=passages.query(w);auto s=shingles(w);auto b=heldout.query(s);vp+=a.size();vj+=b.size();if(argc==7&&(!a.empty()||!b.empty()||s.empty()))vrejects<<id<<'\n';if(s.empty())++empty;passages.add(id,w);heldout.add(id,std::move(s));++vn;}
 while(read(t,id,w)){if(id==569570)throw std::runtime_error("excluded upstream ID present");auto p=passages.query(w);auto s=shingles(w);auto q=heldout.query(s);bool bad=!p.empty()||!q.empty()||s.empty();tp+=!p.empty();tj+=!q.empty();train_pass_pairs+=p.size();train_near_pairs+=q.size();if(s.empty())++empty;
 if(id<=cutoff){++pn;auto r=prefix_join.query(s);within+=r.size();if(!r.empty())bad=true; // holdout and earlier-prefix precedence
 if(bad)++pr;
 // Index every prefix story, including rejected ones: conservative closure.
 prefix_join.add(id,std::move(s));
 }
 if(bad)rejects<<id<<'\t'<<p.size()<<'\t'<<q.size()<<'\n';
 ++tn;if(tn%100000==0)std::cerr<<"AUDIT_PROGRESS "<<tn<<" heldout_candidates "<<heldout.candidates<<" prefix_candidates "<<prefix_join.candidates<<"\n";}
 if(vn!=27630||tn!=expected_train)throw std::runtime_error("incomplete corpus");
 std::cout<<"AUDIT_RESULT {\"validation_documents\":"<<vn<<",\"training_documents\":"<<tn<<",\"validation_passage_pairs\":"<<vp<<",\"validation_near_pairs\":"<<vj<<",\"training_passage_documents\":"<<tp<<",\"training_passage_pairs\":"<<train_pass_pairs<<",\"training_near_documents\":"<<tj<<",\"training_near_pairs\":"<<train_near_pairs<<",\"prefix_cutoff\":"<<cutoff<<",\"prefix_documents\":"<<pn<<",\"prefix_within_near_pairs\":"<<within<<",\"prefix_rejected\":"<<pr<<",\"empty_shingle_documents\":"<<empty<<",\"heldout_candidates\":"<<heldout.candidates<<",\"prefix_candidates\":"<<prefix_join.candidates<<",\"admitted_training_tokens\":0}\n";
 return 0;
}
