// Experimental variable-window host ABI; not the production Sparsene backend.
#include <cuda_runtime.h>
#include <cuda/barrier>
#include <cmath>
#include <cstdio>
#include <vector>
#include <algorithm>
#define CHECK(x) do { auto e=(x); if(e!=cudaSuccess){std::fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(e)); return 2;} } while(0)
using Barrier=cuda::barrier<cuda::thread_scope_block>;
constexpr int RM=16,RK=8,BN=32;
__global__ void variable_window(const float* a,const int* indices,const int* offsets,
                                const float* b,float* c,int m,int n) {
  __shared__ alignas(16) float tile[RM*RK];
  #pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ Barrier barrier;
  const int tid=threadIdx.x,row=tid/8,first_col=(tid%8)*4;
  const int window=blockIdx.x,col_base=blockIdx.y*BN;
  if(tid==0) init(&barrier,blockDim.x);
  __syncthreads();
  float acc[4]={0,0,0,0};
  for(int tile_id=offsets[window];tile_id<offsets[window+1];++tile_id) {
    // SPARSENE_EXPERIMENTAL_TMA_BEGIN
    if(tid==0) cuda::memcpy_async(tile,a+tile_id*RM*RK,cuda::aligned_size_t<16>(sizeof(tile)),barrier);
    auto token=barrier.arrive();barrier.wait(std::move(token));
    for(int k=0;k<RK;++k) {const int source_col=indices[tile_id*RK+k]; const float av=tile[row*RK+k];
      for(int j=0;j<4;++j) if(col_base+first_col+j<n) acc[j]+=av*b[source_col*n+col_base+first_col+j];}
    __syncthreads();
    // SPARSENE_EXPERIMENTAL_TMA_END
  }
  if(window*RM+row<m) for(int j=0;j<4;++j) if(col_base+first_col+j<n)
    c[(window*RM+row)*n+col_base+first_col+j]=acc[j];
}
int run_case(int m,int kdim,int n,bool empty) {
  const int windows=(m+RM-1)/RM;
  std::vector<int> offsets(windows+1,0);
  for(int w=0;w<windows;++w) offsets[w+1]=offsets[w]+(empty?0:(w%4));
  int tiles=offsets.back();
  std::vector<float> a(std::max(1,tiles*RM*RK),0),b(kdim*n),out(m*n),ref(m*n,0);
  std::vector<int> idx(std::max(1,tiles*RK),0);
  for(int t=0;t<tiles;++t) for(int k=0;k<RK;++k) idx[t*RK+k]=(t*11+k*7)%kdim;
  for(int w=0;w<windows;++w) for(int t=offsets[w];t<offsets[w+1];++t)
    for(int r=0;r<RM;++r) for(int k=0;k<RK;++k) if(w*RM+r<m && (r+k+t)%5==0)
      a[t*RM*RK+r*RK+k]=float(((r+k+t)%7)-3)*0.125f;
  for(size_t i=0;i<b.size();++i) b[i]=float(int(i%13)-6)*0.125f;
  for(int w=0;w<windows;++w) for(int r=0;r<RM&&w*RM+r<m;++r) for(int c=0;c<n;++c)
    for(int t=offsets[w];t<offsets[w+1];++t) for(int k=0;k<RK;++k)
      ref[(w*RM+r)*n+c]+=a[t*RM*RK+r*RK+k]*b[idx[t*RK+k]*n+c];
  float *da,*db,*dc;int *di,*dof;
  CHECK(cudaMalloc(&da,a.size()*sizeof(float)));CHECK(cudaMalloc(&db,b.size()*sizeof(float)));
  CHECK(cudaMalloc(&dc,out.size()*sizeof(float)));CHECK(cudaMalloc(&di,idx.size()*sizeof(int)));
  CHECK(cudaMalloc(&dof,offsets.size()*sizeof(int)));
  CHECK(cudaMemcpy(da,a.data(),a.size()*sizeof(float),cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(db,b.data(),b.size()*sizeof(float),cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(di,idx.data(),idx.size()*sizeof(int),cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dof,offsets.data(),offsets.size()*sizeof(int),cudaMemcpyHostToDevice));
  variable_window<<<dim3(windows,(n+BN-1)/BN),128>>>(da,di,dof,db,dc,m,n);
  CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());
  CHECK(cudaMemcpy(out.data(),dc,out.size()*sizeof(float),cudaMemcpyDeviceToHost));
  int bad=0;float maxerr=0;for(size_t i=0;i<out.size();++i){float e=std::abs(out[i]-ref[i]); if(!std::isfinite(out[i])||e>1e-5f)++bad;maxerr=std::max(maxerr,e);}
  std::printf("M=%d K=%d N=%d tiles=%d empty=%d mismatches=%d max_abs_error=%.9g\n",m,kdim,n,tiles,empty,bad,maxerr);
  CHECK(cudaFree(da));CHECK(cudaFree(db));CHECK(cudaFree(dc));CHECK(cudaFree(di));CHECK(cudaFree(dof));return bad?1:0;
}
int main(){int e=0;e|=run_case(64,64,64,false);e|=run_case(53,67,50,false);e|=run_case(17,3,1,false);e|=run_case(33,17,33,true);return e;}
