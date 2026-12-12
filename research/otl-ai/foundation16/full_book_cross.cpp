// Compare actual normalized books and stories with the exact 32-word passage gate.
#define main prefix_audit_entry
#include "../foundation13/audit.cpp"
#undef main
int main(int argc,char**argv){
 if(argc!=5)throw std::runtime_error("books.bin valid.bin train.bin match-ledger.tsv");
 tests();std::ifstream b(argv[1],std::ios::binary),v(argv[2],std::ios::binary),t(argv[3],std::ios::binary);
 std::ofstream out(argv[4]);if(!b||!v||!t||!out)throw std::runtime_error("input/output open");
 Passage books;U id;W w;H bn=0,vn=0,tn=0,bp=0,vp=0,tp=0,vd=0,td=0;
 auto report=[&](const char*kind,U source,const std::unordered_set<U>&hits){std::vector<U>ordered(hits.begin(),hits.end());std::sort(ordered.begin(),ordered.end());for(U other:ordered)out<<kind<<'\t'<<source<<'\t'<<other<<'\n';};
 while(read(b,id,w)){auto hits=books.query(w);bp+=hits.size();report("book_book",id,hits);books.add(id,std::move(w));++bn;}
 while(read(v,id,w)){auto hits=books.query(w);vp+=hits.size();vd+=!hits.empty();report("valid_book",id,hits);++vn;}
 while(read(t,id,w)){if(id==569570)throw std::runtime_error("excluded ID present");auto hits=books.query(w);tp+=hits.size();td+=!hits.empty();report("train_book",id,hits);++tn;}
 if(bn!=44||vn!=27630||tn!=2715514||!out)throw std::runtime_error("incomplete cross-source audit");
 std::cout<<"CROSS_SOURCE_RESULT {\"books\":"<<bn<<",\"validation_documents\":"<<vn<<",\"training_documents\":"<<tn<<",\"book_book_matching_pairs\":"<<bp<<",\"validation_book_matching_pairs\":"<<vp<<",\"training_book_matching_pairs\":"<<tp<<",\"validation_matching_documents\":"<<vd<<",\"training_matching_documents\":"<<td<<",\"historical_corpus_checked\":false,\"admitted_training_tokens\":0}"<<std::endl;
 return 0;
}
