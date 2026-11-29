#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cstdint>
#include <fstream>
#include <vector>
#include <iostream>
#include <chrono>
#include <string>
#ifndef FIT_THREADS
#define FIT_THREADS 64
#endif
using U=uint64_t;
#define CK(x) do{auto e=(x);if(e!=cudaSuccess){std::cerr<<#x<<": "<<cudaGetErrorString(e)<<'\n';std::exit(2);}}while(0)
template<class T> T* alloc(size_t n){T*p;CK(cudaMalloc((void**)&p,n*sizeof(T)));return p;}
__host__ __device__ U mix(U x){x^=x>>30;x*=0xbf58476d1ce4e5b9ULL;x^=x>>27;x*=0x94d049bb133111ebULL;return x^(x>>31);}
__global__ void init(const unsigned char *text,int n,int len,U*keys,unsigned*bucket){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=len-n)return;
 U k=0;for(int j=0;j<n;j++)k=(k<<8)|text[i+j];
 keys[i]=k;bucket[i]=(mix(k)&4095)|(unsigned(text[i+n])<<12);
}
__global__ void ranges(const unsigned*b,int len,int*start,int*end){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=len)return;
 unsigned y=b[i]&2047;
 if(i==0||(b[i-1]&2047)!=y)start[y]=i;
 if(i+1==len||(b[i+1]&2047)!=y)end[y]=i+1;
}
__global__ void unigram(const unsigned char*t,int len,unsigned*c){
 __shared__ unsigned s[256]; const int j=threadIdx.x;s[j]=0;__syncthreads();
 for(int i=blockIdx.x*256+j;i<len;i+=gridDim.x*256)atomicAdd(&s[t[i]],1);
 __syncthreads();atomicAdd(&c[j],s[j]);
}
__global__ void one_hist(const unsigned char*t,int len,unsigned*parts,int*first){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 unsigned*hist=parts+(blockIdx.x&63)*65536;
 __shared__ int first_per_block[256];
 first_per_block[threadIdx.x]=2147483647;__syncthreads();
 for(;i<len-1;i+=gridDim.x*blockDim.x){
  unsigned a=t[i],b=t[i+1];
  atomicAdd(&hist[a*256+b],1);
  atomicMin(first_per_block+a,i);
 }
 __syncthreads();
 int f=first_per_block[threadIdx.x];if(f!=2147483647)atomicMin(first+threadIdx.x,f);
}
__global__ void one_emit(const unsigned*parts,const int*first,
 unsigned char*used,U*keys,unsigned*counts,unsigned*tot){
 const unsigned x=blockIdx.x, y=threadIdx.x;
 if(first[x]==2147483647)return;
 const unsigned set=mix(x)&2047;
 __shared__ unsigned slot;
 __shared__ unsigned n[256];
 if(y==0){
  unsigned rank=0;
  for(unsigned z=0;z<256;z++) if(first[z]<first[x]&&(mix(z)&2047)==set)++rank;
  slot=set*4+rank;
  used[slot]=1;keys[slot]=x;
 }
 unsigned c=0;for(int part=0;part<64;part++)c+=parts[65536*part+x*256+y];
 n[y]=c;__syncthreads();
 counts[slot*256+y]=c;
 for(int m=128;m;m>>=1){if(y<unsigned(m))n[y]+=n[y+m];__syncthreads();}
 if(y==0)tot[slot]=n[0];
}
__global__ void fit(const U*keys,const unsigned*packed,const int*start,const int*end,
 unsigned char*used_out,U*keys_out,unsigned *counts,unsigned *totals){
 int set=blockIdx.x*blockDim.x+threadIdx.x;if(set>=2048)return;
 const int base=set*4;
 if(start[set]<0)return;
 unsigned fa=0,fb=0;unsigned used=0;U k0[4]={0,0,0,0};unsigned totals0[4]={0,0,0,0}; unsigned slot_hi[4]={0,0,0,0};
 for(int j=start[set];j<end[set];j++){
  U key=keys[j]; const unsigned word=packed[j]; unsigned hi=(word>>11)&1;
  unsigned cur=hi?(fb<65535?++fb:fb):(fa<65535?++fa:fa);
  int slot=-1;
  for(int a=0;a<4;a++)if((used&(1u<<a))&&k0[a]==key){slot=a;break;}
  if(slot<0){
   for(int a=0;a<4;a++)if(!(used&(1u<<a))){slot=a;break;}
   if(slot<0){
    auto get=[&](int a){return slot_hi[a]?fb:fa;};
    slot=0;for(int a=1;a<4;a++)if(get(a)<get(slot))slot=a;
    if(cur<=get(slot))continue;
    for(int b=0;b<256;b++)counts[(base+slot)*256+b]=0;
   }
   used|=1u<<slot;k0[slot]=key;totals0[slot]=0;slot_hi[slot]=hi;
  }
  ++counts[(base+slot)*256+(word>>12)];++totals0[slot];
 }
 for(int a=0;a<4;a++){
  used_out[base+a]=(used>>a)&1;keys_out[base+a]=k0[a];totals[base+a]=totals0[a];
 }
}
void wr(std::ofstream&o,U a,int n){for(int i=0;i<n;i++)o.put(uint8_t(a>>(8*i)));}
void row(std::ofstream&o,int d,U key,unsigned total,const unsigned*c){
 int k=0;for(int i=0;i<256;i++)k+=c[i]>0;
 wr(o,d,1);wr(o,key,8);wr(o,total,4);wr(o,k,2);
 for(int i=0;i<256;i++)if(c[i]){wr(o,i,1);wr(o,c[i],4);}
}
#include <sstream>
#ifndef N_STREAMS
#define N_STREAMS 4
#endif
constexpr int ROWS=65537;
__device__ void writeb(unsigned char*&p,U x,int n){for(int j=0;j<n;j++)*p++=uint8_t(x>>(8*j));}
__global__ void sizes(const unsigned char*used,const unsigned*cnt,const unsigned*uni,int*lengths,int*entries){
 const int lane=threadIdx.x&31, rid=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
 if(rid>=ROWS)return;
 const bool u=rid==0||used[rid-1];
 int k=0;
 if(u){const unsigned*v=rid?cnt+(rid-1)*256:uni;
  for(int j=lane;j<256;j+=32)k+=v[j]!=0;
 }
 for(int d=16;d;d>>=1)k+=__shfl_down_sync(0xffffffff,k,d);
 if(lane==0){
  lengths[rid]=u?15+k*5:0;
  if(u)atomicAdd(entries,1);
 }
}
__global__ void escape(const unsigned char*used,const U*keys,const unsigned*cnt,const unsigned*tot,const unsigned*uni,
 const int*lengths,const int*offsets,unsigned char*out,int len){
 const int lane=threadIdx.x&31, rid=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
 if(rid>=ROWS||!lengths[rid])return;
 unsigned char*start=out+offsets[rid]; unsigned char*v=start;
 if(lane==0){writeb(v,rid?1+((rid-1)/8192):0,1); writeb(v,rid?keys[rid-1]:0,8);writeb(v,rid?tot[rid-1]:len,4);writeb(v,(lengths[rid]-15)/5,2);}
 const auto*c=rid?cnt+(rid-1)*256:uni;unsigned previous=0;
 for(unsigned a=0;a<256;a+=32){
  const unsigned y=a+lane,n=c[y],mask=__ballot_sync(0xffffffff,n>0);
  if(n){auto*p=start+15+5*(previous+__popc(mask&((1u<<lane)-1u)));writeb(p,y,1);writeb(p,n,4);}
  previous+=__popc(mask);
 }
}
__global__ void compact_info(const int*l,const int*o,int*info){info[1]=l[ROWS-1]+o[ROWS-1];}
struct Scratch{
 U*keys,*sortedkeys;
 unsigned*buck,*sorted;
 int*s,*e;
 unsigned char*temp;
 size_t needs=0;
 cudaStream_t stream;
 cudaEvent_t done;
 Scratch(int maxlen){
  CK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));CK(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));
  keys=alloc<U>(maxlen);sortedkeys=alloc<U>(maxlen);buck=alloc<unsigned>(maxlen);sorted=alloc<unsigned>(maxlen);
  s=alloc<int>(2048);e=alloc<int>(2048);
  CK(cub::DeviceRadixSort::SortPairs(nullptr,needs,buck,sorted,keys,sortedkeys,maxlen,0,11,stream));
  temp=alloc<unsigned char>(needs);
 }
};
struct Engine{
 int maxlen, maxout;
 unsigned char *t,*used,*out,*hostin,*hostout;
 unsigned *cnt,*tot,*uni,*parts;
 U*outkeys;
 int *first,*lens,*offs,*info,*hostinfo;
 void* scan;size_t scanbytes=0;
 std::vector<Scratch*> work;cudaEvent_t read;
 Engine(int maxl):maxlen(maxl),maxout(ROWS*1295) {
  CK(cudaFree(nullptr));CK(cudaEventCreateWithFlags(&read,cudaEventDisableTiming));
  t=alloc<unsigned char>(maxlen);used=alloc<unsigned char>(65536);out=alloc<unsigned char>(maxout);
  cnt=alloc<unsigned>(65536*256);tot=alloc<unsigned>(65536);uni=alloc<unsigned>(256);parts=alloc<unsigned>(64*65536);
  first=alloc<int>(256);lens=alloc<int>(ROWS);offs=alloc<int>(ROWS);info=alloc<int>(2);outkeys=alloc<U>(65536);
  CK(cudaMallocHost((void**)&hostin,maxlen));CK(cudaMallocHost((void**)&hostout,maxout));CK(cudaMallocHost((void**)&hostinfo,8));
  CK(cub::DeviceScan::ExclusiveSum(nullptr,scanbytes,lens,offs,ROWS));scan=alloc<unsigned char>(scanbytes);
  for(int i=0;i<N_STREAMS;i++)work.push_back(new Scratch(maxlen));
 }
 void run(int len,const char* dst){
  CK(cudaMemsetAsync(cnt,0,65536*256*4));CK(cudaMemsetAsync(used,0,65536));CK(cudaMemsetAsync(uni,0,1024));
  CK(cudaMemsetAsync(parts,0,64*65536*4));CK(cudaMemsetAsync(info,0,8));
  int ini[256];std::fill(ini,ini+256,2147483647);
  CK(cudaMemcpyAsync(first,ini,1024,cudaMemcpyHostToDevice));
  CK(cudaMemcpyAsync(t,hostin,len,cudaMemcpyHostToDevice));CK(cudaEventRecord(read));
  for(auto*k:work)CK(cudaStreamWaitEvent(k->stream,read,0));
  unigram<<<min((len+255)/256,1024),256>>>(t,len,uni);
  one_hist<<<1024,256>>>(t,len,parts,first);one_emit<<<256,256>>>(parts,first,used,outkeys,cnt,tot);
  for(int n=2;n<=8;n++){
   auto& k=*work[(n-2)%work.size()];auto st=k.stream;
   const int l=len-n, off=(n-1)*8192;
   init<<<(l+255)/256,256,0,st>>>(t,n,len,k.keys,k.buck);
   CK(cub::DeviceRadixSort::SortPairs(k.temp,k.needs,k.buck,k.sorted,k.keys,k.sortedkeys,l,0,11,st));
   CK(cudaMemsetAsync(k.s,255,2048*4,st));
   ranges<<<(l+255)/256,256,0,st>>>(k.sorted,l,k.s,k.e);
   fit<<<2048/FIT_THREADS,FIT_THREADS,0,st>>>(k.sortedkeys,k.sorted,k.s,k.e,used+off,outkeys+off,cnt+off*256,tot+off);
  }
  for(auto*k:work){CK(cudaEventRecord(k->done,k->stream));CK(cudaStreamWaitEvent(nullptr,k->done,0));}
  sizes<<<(ROWS+7)/8,256>>>(used,cnt,uni,lens,info);
  CK(cub::DeviceScan::ExclusiveSum(scan,scanbytes,lens,offs,ROWS));
  compact_info<<<1,1>>>(lens,offs,info);
  escape<<<(ROWS+7)/8,256>>>(used,outkeys,cnt,tot,uni,lens,offs,out,len);CK(cudaGetLastError());
  CK(cudaMemcpyAsync(hostinfo,info,8,cudaMemcpyDeviceToHost));CK(cudaStreamSynchronize(nullptr));
  const int bytes=hostinfo[1],cnt=hostinfo[0];if(bytes<0||bytes>maxout||cnt<1)std::exit(3);
  CK(cudaMemcpyAsync(hostout,out,bytes,cudaMemcpyDeviceToHost));CK(cudaStreamSynchronize(nullptr));
  std::ofstream o(dst,std::ios::binary);o.write("CNT1",4);wr(o,cnt,4);o.write((char*)hostout,bytes);o.close();if(!o)std::exit(4);
 }
};
int main(int argc,char**argv){
 if(argc<3||(argc%2)!=1)return 1;
 unsigned bins[2048]={0};for(unsigned x=0;x<256;x++)if(++bins[mix(x)&2047]>4)return 3;
 int largest=0;
 for(int i=1;i<argc;i+=2){std::ifstream f(argv[i],std::ios::binary|std::ios::ate);if(!f||f.tellg()<9||f.tellg()>2147483000)return 1;largest=std::max(largest,int(f.tellg()));}
 Engine E(largest);
 for(int i=1;i<argc;i+=2){
  const auto start=std::chrono::steady_clock::now();
  std::ifstream f(argv[i],std::ios::binary|std::ios::ate);int n=f.tellg();f.seekg(0);f.read((char*)E.hostin,n);if(!f)return 1;
  E.run(n,argv[i+1]);
  std::cout<<"stream_count="<<N_STREAMS<<" run="<<(i+1)/2<<" wall_warm_s="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<'\n';
 }
}
