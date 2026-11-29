#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>
#include <cmath>
#include <chrono>
using U=uint64_t;using I=uint32_t;
constexpr U OFFSET=1469598103934665603ULL,PRIME=1099511628211ULL;
constexpr unsigned K=4, MASK=(1<<21)-1;
struct Slot{U h=0;int id=-1;};
struct Stats{U n=0;std::unordered_map<U,I> context;std::unordered_map<int,I> joint;};
int main(int argc,char** argv){
 if(argc!=4)return 1;
 std::ifstream v(argv[1]);std::vector<std::string> words;std::unordered_map<U,int> find;
 for(std::string w;v>>w;){U h=OFFSET;for(auto c:w)h=(h^c)*PRIME;if(find.count(h))return 2;find[h]=words.size();words.push_back(w);}
 if(words.empty())return 2;
 auto ts=std::chrono::steady_clock::now();
 std::vector<Stats> st(words.size());std::array<Slot,K> prior;std::vector<U> global(MASK+1,0);
 U head=0,seen=0;unsigned ready=0;auto work=[&](U h){
   ++seen;++global[(h^(h>>32))&MASK];const auto it=find.find(h);int id=it==find.end()?-1:it->second;
   if(id>=0)++st[id].n;
   for(unsigned q=1;q<=ready;q++){auto s=prior[(head+K-q)%K];
    if(id>=0){++st[id].context[s.h];if(s.id>=0)++st[id].joint[s.id];}
    if(s.id>=0){++st[s.id].context[h];if(id>=0)++st[s.id].joint[id];}
   }
   prior[head]={h,id};head=(head+1)%K;ready=std::min(K,ready+1);
 };
 std::ifstream in(argv[2],std::ios::binary);if(!in)return 3;
 std::vector<char>b(1<<22);U nbytes=0;U h=OFFSET;unsigned len=0;bool newline=false;
 while(in.read(b.data(),b.size())||in.gcount()){
  nbytes+=in.gcount();
  for(int i=0;i<in.gcount();i++){
   unsigned char x=b[i];if(x>='A'&&x<='Z')x+=32;
   if(x>='a'&&x<='z'){h=(h^x)*PRIME;len++;newline=false;}
   else{
    if(len&&len<=64)work(h);h=OFFSET;len=0;
    if(x=='\n'){if(newline)ready=0;newline=true;}else newline=false;
   }
  }
 }
 if(in.bad())return 3;if(len&&len<=64)work(h);
 std::ofstream out(argv[3]);if(!out)return 4;out<<"stream_words "<<seen<<" "<<nbytes<<"\n";
 for(size_t j=0;j<words.size();j++){
  const auto&s=st[j];out<<"W\t"<<words[j]<<"\t"<<s.n<<"\n";
  for(auto[k,v]:s.context)if(v>=2)out<<"C\t"<<k<<"\t"<<v<<"\t"<<global[(k^(k>>32))&MASK]<<"\n";
  for(auto[k,v]:s.joint)out<<"J\t"<<words[k]<<"\t"<<v<<"\n";
 }
 out.close();
 std::cout<<"DONE bytes="<<nbytes<<" words="<<seen<<" targets="<<words.size()<<" seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-ts).count()<<"\n";return out?0:4;
}
