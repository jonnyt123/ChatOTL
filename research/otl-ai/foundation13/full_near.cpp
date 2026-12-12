// External exact 80% Jaccard join over all training documents.
// Sketch ranking affects pruning only; full five-word tuples and exact
// intersection are used for every confirmed match.
#define main prefix_audit_entry
#include "audit.cpp"
#undef main
#include <filesystem>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
namespace fs=std::filesystem;
constexpr size_t PARTS=64;
constexpr H POST_LIMIT=4000000000ULL,PAIR_LIMIT=2400000000ULL;
struct Posting{S key;U doc,n;};
static_assert(sizeof(Posting)==28,"unexpected native record layout");
struct Location{H offset;U raw,n;};
struct Mapping{
 int fd;size_t bytes;const unsigned char* data;
 explicit Mapping(const fs::path&p){fd=open(p.c_str(),O_RDONLY);if(fd<0)throw std::runtime_error("mmap open");struct stat st{};if(fstat(fd,&st)||st.st_size<=0)throw std::runtime_error("mmap size");bytes=st.st_size;void*q=mmap(nullptr,bytes,PROT_READ,MAP_PRIVATE,fd,0);if(q==MAP_FAILED)throw std::runtime_error("mmap failed");data=static_cast<const unsigned char*>(q);}
 ~Mapping(){munmap(const_cast<unsigned char*>(data),bytes);close(fd);}
 Mapping(const Mapping&)=delete;Mapping&operator=(const Mapping&)=delete;
 W words(const Location&r)const{if(r.offset+4ULL*r.n>bytes)throw std::runtime_error("invalid mapped record");W w(r.n);std::memcpy(w.data(),data+r.offset,4ULL*r.n);return w;}
};
template<class T>std::vector<T> read_records(const fs::path&p){
 auto bytes=fs::file_size(p);if(bytes%sizeof(T))throw std::runtime_error("truncated partition");
 std::vector<T> rows(bytes/sizeof(T));std::ifstream f(p,std::ios::binary);if(!f||(!rows.empty()&&!f.read(reinterpret_cast<char*>(rows.data()),bytes)))throw std::runtime_error("partition read");return rows;
}
template<class T>void write_record(std::ofstream&f,const T&r){if(!f.write(reinterpret_cast<const char*>(&r),sizeof(r)))throw std::runtime_error("partition write");}
std::vector<std::ofstream> writers(const fs::path&root,const std::string&prefix){
 std::vector<std::ofstream> f;for(size_t i=0;i<PARTS;++i){f.emplace_back(root/(prefix+std::to_string(i)),std::ios::binary|std::ios::out|std::ios::trunc);if(!f.back())throw std::runtime_error("partition create");}return f;
}
H pair_hash(H x){x^=x>>33;x*=0xff51afd7ed558ccdULL;x^=x>>33;x*=0xc4ceb9fe1a85ec53ULL;return x^(x>>33);}
struct Result{H docs=0,postings=0,raw_pairs=0,unique_pairs=0,matches=0,empty=0;};
Result external_join(const fs::path&input,const fs::path&root,const fs::path&out,H expected,bool corpus){
 if(fs::exists(root))throw std::runtime_error("partition path exists");
 fs::create_directories(root);
 if(corpus&&fs::space(root).available<7000000000ULL)throw std::runtime_error("insufficient disk for bounded exact join");
 std::fill(frequency.begin(),frequency.end(),0);
 std::ifstream f(input,std::ios::binary);if(!f)throw std::runtime_error("input open");std::vector<Location> locations;U id;W w;H last=0;bool first=true;
 while(true){auto p=f.tellg();if(!read(f,id,w))break;if((!first&&id<=last)||(corpus&&id==569570))throw std::runtime_error("source identities");first=false;last=id;locations.push_back({static_cast<H>(p)+8,id,static_cast<U>(w.size())});observe(w);}
 if(locations.size()!=expected||locations.size()>UINT32_MAX)throw std::runtime_error("unexpected input count");
 Result r;r.docs=locations.size();std::cout<<"FULL_ORDER_FROZEN "<<r.docs<<std::endl;
 Mapping map(input);
 {
 auto files=writers(root,"post-");
 for(U i=0;i<locations.size();++i){auto s=shingles(map.words(locations[i]));if(s.empty())++r.empty;
   for(size_t j=0;j<prefix(s.size());++j){Posting p{s[j],i,static_cast<U>(s.size())};if((++r.postings)*sizeof(p)>POST_LIMIT)throw std::runtime_error("posting disk budget");write_record(files[Hash{}(p.key)&(PARTS-1)],p);}
   if((i+1)%500000==0)std::cout<<"FULL_POST_PROGRESS "<<i+1<<" "<<r.postings<<std::endl;
 }
 for(auto&x:files){x.close();if(!x)throw std::runtime_error("posting flush");}
 }
 {
 auto pairs=writers(root,"pair-");
 for(size_t part=0;part<PARTS;++part){
   const auto path=root/("post-"+std::to_string(part));auto rows=read_records<Posting>(path);
   std::sort(rows.begin(),rows.end(),[](const Posting&a,const Posting&b){if(a.key!=b.key)return a.key<b.key;if(a.n!=b.n)return a.n<b.n;return a.doc<b.doc;});
   for(size_t begin=0;begin<rows.size();){
     size_t end=begin+1;while(end<rows.size()&&rows[end].key==rows[begin].key)++end;
     size_t lo=begin;
     for(size_t i=begin;i<end;++i){
       while(lo<i&&5ULL*rows[lo].n<4ULL*rows[i].n)++lo;
       for(size_t j=lo;j<i;++j){U a=rows[j].doc,b=rows[i].doc;if(a==b)throw std::runtime_error("duplicate posting");if(a>b)std::swap(a,b);H pair=(H(a)<<32)|b;if((++r.raw_pairs)*sizeof(pair)>PAIR_LIMIT)throw std::runtime_error("candidate disk budget");write_record(pairs[pair_hash(pair)&(PARTS-1)],pair);}
     }
     begin=end;
   }
   fs::remove(path);
   if((part+1)%8==0)std::cout<<"FULL_PAIR_PROGRESS "<<part+1<<" "<<r.raw_pairs<<std::endl;
 }
 for(auto&x:pairs){x.close();if(!x)throw std::runtime_error("pair flush");}
 }
 std::ofstream matches(out);if(!matches)throw std::runtime_error("match ledger open");
 for(size_t part=0;part<PARTS;++part){
   auto path=root/("pair-"+std::to_string(part));auto rows=read_records<H>(path);std::sort(rows.begin(),rows.end());rows.erase(std::unique(rows.begin(),rows.end()),rows.end());
   r.unique_pairs+=rows.size();U cached=UINT32_MAX;SS left;
   for(H pair:rows){U a=pair>>32,b=pair&0xffffffffULL;if(!(a<b&&b<locations.size()))throw std::runtime_error("invalid pair");
     if(a!=cached){left=shingles(map.words(locations[a]));cached=a;}
     auto right=shingles(map.words(locations[b]));if(near(left,right)){++r.matches;matches<<locations[a].raw<<'\t'<<locations[b].raw<<'\n';}
   }
   fs::remove(path);if((part+1)%8==0)std::cout<<"FULL_VERIFY_PROGRESS "<<part+1<<" "<<r.unique_pairs<<" "<<r.matches<<std::endl;
 }
 matches.close();if(!matches)throw std::runtime_error("match ledger write");fs::remove(root);
 return r;
}
void self_test(const fs::path&base){
 fs::create_directories(base);auto input=base/"fixture.bin",out=base/"matches.tsv";std::vector<W> docs;
 H seed=789;auto next=[&](){seed=seed*6364136223846793005ULL+1;return U(seed>>32);};
 for(U i=0;i<150;++i){W w;for(U j=0;j<40+next()%40;++j)w.push_back(next()%1000+1);docs.push_back(w);if(i%5==0){w.back()=9999;docs.push_back(w);}if(i%11==0)docs.push_back(docs.back());}
 {std::ofstream f(input,std::ios::binary);for(U i=0;i<docs.size();++i){U id=i+10,n=docs[i].size();write_record(f,id);write_record(f,n);for(U x:docs[i])write_record(f,x);}}
 auto result=external_join(input,base/"partitions",out,docs.size(),false);
 std::unordered_set<H> actual;{std::ifstream f(out);U a,b;while(f>>a>>b)actual.insert((H(a)<<32)|b);}
 std::vector<SS> sets;for(auto&w:docs)sets.push_back(shingles(w));H expected=0;
 for(U i=0;i<sets.size();++i)for(U j=i+1;j<sets.size();++j){size_t n=0;for(auto&s:sets[i])if(std::find(sets[j].begin(),sets[j].end(),s)!=sets[j].end())++n;if(n&&5*n>=4*(sets[i].size()+sets[j].size()-n)){++expected;assert(actual.count((H(i+10)<<32)|(j+10)));}}
 assert(result.matches==expected&&actual.size()==expected);std::cout<<"EXTERNAL_FIXTURE_PASSED "<<docs.size()<<" "<<expected<<std::endl;fs::remove(input);fs::remove(out);fs::remove(base);
}
int main(int argc,char**argv){
 if(argc==3&&std::string(argv[1])=="--self-test"){self_test(argv[2]);return 0;}
 if(argc!=4)throw std::runtime_error("train.bin work-directory matches.tsv");
 auto r=external_join(argv[1],argv[2],argv[3],2717493,true);
 std::cout<<"FULL_WITHIN_RESULT {\"documents\":"<<r.docs<<",\"prefix_postings\":"<<r.postings<<",\"raw_candidate_pairs\":"<<r.raw_pairs<<",\"unique_candidate_pairs\":"<<r.unique_pairs<<",\"near_duplicate_pairs\":"<<r.matches<<",\"empty_shingle_documents\":"<<r.empty<<",\"historical_continuation_admitted_tokens\":0}"<<std::endl;
}
