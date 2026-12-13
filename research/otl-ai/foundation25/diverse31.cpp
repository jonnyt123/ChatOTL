// Candidate-side exact passage and 5-shingle Jaccard join against the full official source.
#define main foundation13_original_main
#include "../foundation13/audit.cpp"
#undef main
int main(int argc,char**argv){
 if(argc!=4)throw std::runtime_error("candidate.bin source.bin rejected.tsv");
 tests();
 std::ifstream c(argv[1],std::ios::binary),s(argv[2],std::ios::binary);
 std::ofstream out(argv[3]);if(!c||!s||!out)throw std::runtime_error("open");
 U id;W w;H n=0;std::unordered_set<U> bad;
 while(read(c,id,w))observe(w);
 c.clear();c.seekg(0);Passage p;Join j;
 while(read(c,id,w)){
   auto a=p.query(w);auto sh=shingles(w);auto b=j.query(sh);
   if(!a.empty()||!b.empty()||sh.empty())bad.insert(id);
   p.add(id,w);j.add(id,std::move(sh));
 }
 H cross=0;
 while(read(s,id,w)){
   auto a=p.query(w);auto b=j.query(shingles(w));
   for(U v:a)bad.insert(v);
   for(U v:b)bad.insert(v);
   cross+=!a.empty()||!b.empty();++n;
   if(n%200000==0)std::cerr<<"F31_DIVERSE_SCAN "<<n<<" "<<bad.size()<<"\n";
 }
 if(n!=2745123)throw std::runtime_error("incomplete official source scan");
 std::vector<U> sorted(bad.begin(),bad.end());std::sort(sorted.begin(),sorted.end());
 for(U v:sorted)out<<v<<"\n";
 std::cout<<"F31_DIVERSE_JOIN "<<n<<" "<<cross<<" "<<bad.size()<<"\n";
}
