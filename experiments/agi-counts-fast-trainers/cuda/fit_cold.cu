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
int main(int argc,char**argv){
 if(argc!=3)return 1;
 std::ifstream f(argv[1],std::ios::binary|std::ios::ate);
 if(!f||f.tellg()<9||f.tellg()>2147483000)return 1;
 int len=f.tellg();f.seekg(0);std::vector<unsigned char> h(len);
 f.read((char*)h.data(),len);if(!f)return 1;
 CK(cudaFree(nullptr));
 auto start=std::chrono::steady_clock::now();
 auto t=alloc<unsigned char>(len);CK(cudaMemcpy(t,h.data(),len,cudaMemcpyHostToDevice));
 auto keys=alloc<U>(len),out_keys=alloc<U>(8192*8);
 auto buck=alloc<unsigned>(len),sorted=alloc<unsigned>(len),cnt=alloc<unsigned>(8192*256*8),tot=alloc<unsigned>(8192*8),uni=alloc<unsigned>(256);
 auto sorted_keys=alloc<U>(len);auto s=alloc<int>(2048),e=alloc<int>(2048);
 auto used=alloc<unsigned char>(8192*8);
 size_t need=0;CK(cub::DeviceRadixSort::SortPairs(nullptr,need,buck,sorted,keys,sorted_keys,len,0,11));
 auto tmp=alloc<unsigned char>(need);
 CK(cudaMemset(uni,0,256*sizeof(unsigned)));CK(cudaMemset(cnt,0,8192*256*8*sizeof(unsigned)));CK(cudaMemset(used,0,8192*8));
 unigram<<<min((len+255)/256,1024),256>>>(t,len,uni);CK(cudaGetLastError());
 {
  unsigned bins[2048]={0};for(unsigned x=0;x<256;x++)if(++bins[mix(x)&2047]>4)return 3;
  auto parts=alloc<unsigned>(64*65536);CK(cudaMemset(parts,0,64*65536*sizeof(unsigned)));
  auto first=alloc<int>(256);std::vector<int> initial(256,2147483647);
  CK(cudaMemcpy(first,initial.data(),1024,cudaMemcpyHostToDevice));
  one_hist<<<1024,256>>>(t,len,parts,first);CK(cudaGetLastError());
  one_emit<<<256,256>>>(parts,first,used,out_keys,cnt,tot);CK(cudaGetLastError());
 }
 for(int n=2;n<=8;n++){
  int l=len-n;
  init<<<(l+255)/256,256>>>(t,n,len,keys,buck);CK(cudaGetLastError());
  CK(cub::DeviceRadixSort::SortPairs(tmp,need,buck,sorted,keys,sorted_keys,l,0,11));
  CK(cudaMemset(s,255,2048*sizeof(int)));
  ranges<<<(l+255)/256,256>>>(sorted,l,s,e);CK(cudaGetLastError());
  int off=(n-1)*8192;
  fit<<<2048/FIT_THREADS,FIT_THREADS>>>(sorted_keys,sorted,s,e,used+off,out_keys+off,cnt+off*256,tot+off);CK(cudaGetLastError());
 }
 CK(cudaDeviceSynchronize());
 auto fitend=std::chrono::steady_clock::now();
 std::vector<unsigned> Hcnt(8192*256*8),Htot(8192*8),Huni(256);
 std::vector<unsigned char> Hused(8192*8);
 std::vector<U> Hkeys(8192*8);
 CK(cudaMemcpy(Hcnt.data(),cnt,Hcnt.size()*4,cudaMemcpyDeviceToHost));
 CK(cudaMemcpy(Htot.data(),tot,Htot.size()*4,cudaMemcpyDeviceToHost));
 CK(cudaMemcpy(Huni.data(),uni,1024,cudaMemcpyDeviceToHost));
 CK(cudaMemcpy(Hused.data(),used,Hused.size(),cudaMemcpyDeviceToHost));
 CK(cudaMemcpy(Hkeys.data(),out_keys,Hkeys.size()*8,cudaMemcpyDeviceToHost));
 auto transfer=std::chrono::steady_clock::now();
 std::ofstream o(argv[2],std::ios::binary);o.write("CNT1",4);
 unsigned count=1;for(auto u:Hused)count+=u;wr(o,count,4);
 row(o,0,0,len,Huni.data());
 for(int i=0;i<8192*8;i++)if(Hused[i])row(o,1+i/8192,Hkeys[i],Htot[i],Hcnt.data()+i*256);
 o.close();if(!o)return 2;
 auto all=std::chrono::steady_clock::now();
 auto sec=[](auto a,auto b){return std::chrono::duration<double>(b-a).count();};
 std::cout<<"bytes="<<len<<" contexts="<<count<<" cuda_fit_s="<<sec(start,fitend)<<" gpu_readback_s="<<sec(fitend,transfer)<<" through_checkpoint_s="<<sec(start,all)<<" bytes_s="<<len/sec(start,fitend)<<'\n';
}
