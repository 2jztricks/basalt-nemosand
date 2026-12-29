// src/models/mistral5/kernels/streams.cu - the wide residual's step: a sublayer's write into the streams and the next
// reads through their norms, one launch; and the squared ReLU with its q8_1 codes
// (basalt/models/mistral5/kernels.hpp). A cluster of blocks per row, each a slice of it; a thread holds the same values of
// every stream, so the write and the reads need no other thread until the norms' sums, which add in a fixed order (the
// blocks' through each other's shared memory): a row's bits do not depend on the rows beside it.
#include "basalt/models/mistral5/kernels.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/prefill/mxfp8_scale.cuh"
#include "q8_1_put.cuh"

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;
namespace cg = cooperative_groups;

constexpr int kSplit = 8;      // blocks a row: a cluster, their norms' sums through each other's shared memory
constexpr int kThreads = 128;
constexpr int kStepRowsFrom = 256;   // rows from which stream_step runs a block a row
constexpr int kPer = 4;        // values a thread at most: rows of up to kSplit * kThreads * kPer = 4,096

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

struct StepArgs {
    float* streams;
    const float *update, *update2, *write, *retain;
    float max_forget, eps;
    int width, reads;
    StreamRead read[2];
};

// Row blockIdx.y, its slice blockIdx.x of width / kSplit values (thread t its values t + kThreads k).
template <int Width>
__device__ __forceinline__ void step(const StepArgs& a, int r, int slice) {
    // A full slice has the same number of values on every lane. Only a partial slice needs bounds tests.
    constexpr bool full = Width != 0;
    constexpr int per = full ? Width / (kSplit * kThreads) : kPer;
    static_assert(Width % (kSplit * kThreads) == 0);
    __shared__ float2 part[kThreads / 32];
    __shared__ float2 slice_sum[kSplit];
    const int W = full ? Width : a.width, n = W / kSplit, base = slice * n;
    // the sublayers' gates and norms are weights: in registers before the wait, during the previous kernel's tail
    float wr[kStreams], ret[kStreams];
    if (a.write) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            wr[s] = 2.0f * sigmoidf(a.write[s]);
            ret[s] = 1.0f - a.max_forget * sigmoidf(-a.retain[s]);
        }
    }
    float f[2][kStreams], nrm[2][per];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) f[j][s] = j < a.reads ? sigmoidf(a.read[j].logit[s]) : 0.f;
#pragma unroll
        for (int k = 0; k < per; ++k)
            nrm[j][k] = j < a.reads && (full || threadIdx.x + k * kThreads < n) ? a.read[j].norm[base + threadIdx.x + k * kThreads] : 0.f;
    }
    bk::pdl_wait();
    float* x = a.streams + (size_t) r * kStreams * W;
    float v[kStreams][per];
#pragma unroll
    for (int k = 0; k < per; ++k) {
        const int i = base + threadIdx.x + k * kThreads;
        if (!full && threadIdx.x + k * kThreads >= n) break;
        float u = 0.f;
        if (a.write) {
            u = a.update[(size_t) r * W + i];
            if (a.update2) u += a.update2[(size_t) r * W + i];
        }
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            float xs = x[(size_t) s * W + i];
            if (a.write) {
                xs = xs * ret[s] + u * wr[s];
                x[(size_t) s * W + i] = xs;
            }
            v[s][k] = xs;
        }
    }
    bk::pdl_launch_dependents();
    if (a.reads == 0) return;   // every block of the cluster returns here: no cluster barrier below is waited for
    float o[2][per], ss[2] = {0.f, 0.f};
#pragma unroll
    for (int k = 0; k < per; ++k) {
        const bool in = (full || threadIdx.x + k * kThreads < n);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float t = 0.f;
            if (in)
#pragma unroll
                for (int s = 0; s < kStreams; ++s) t += f[j][s] * v[s][k];
            o[j][k] = t;
            ss[j] += t * t;
        }
    }
    // the row's sums: each block's in warp order, then the cluster's in block order
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) {
        ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o2);
        ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o2);
    }
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = make_float2(ss[0], ss[1]);
    cg::cluster_group cl = cg::this_cluster();
    // Every destination must have started before its first remote write. Send this
    // slice to each block once so all its warps can sum the slices locally.
    cl.sync();
    if (threadIdx.x < kSplit) {
        float2 t = make_float2(0.f, 0.f);
        for (int w = 0; w < kThreads / 32; ++w) t.x += part[w].x, t.y += part[w].y;
        *cl.map_shared_rank(slice_sum + slice, threadIdx.x) = t;
    }
    cl.sync();
    float2 tot = make_float2(0.f, 0.f);
    for (int b = 0; b < kSplit; ++b) tot.x += slice_sum[b].x, tot.y += slice_sum[b].y;
    const float inv[2] = {1.0f / sqrtf(tot.x / (float) W + a.eps), 1.0f / sqrtf(tot.y / (float) W + a.eps)};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j >= a.reads) break;
        const StreamRead& rd = a.read[j];
#pragma unroll
        for (int k = 0; k < per; ++k) {
            if (!full && threadIdx.x + k * kThreads >= n) break;
            const int i = base + threadIdx.x + k * kThreads;
            const float y = o[j][k] * inv[j] * nrm[j][k];
            rd.out[(size_t) r * W + i] = y;
            if (rd.out_q) q8_1_put(y, static_cast<Q81*>(rd.out_q) + (size_t) r * (W / 32), i);
        }
    }
}

template <int Width>
__global__ void __cluster_dims__(kSplit, 1, 1) __launch_bounds__(kThreads) step_kernel(const StepArgs a) {
    step<Width>(a, blockIdx.y, blockIdx.x);
}

// step_kernel for many rows: a row a block of kSplit * kThreads threads (no cluster), slice b of it threads b * kThreads ..
// and the sums in the same order (a slice's warps in order, then the slices in order), so the same bits.
template <bool MX>
__global__ void __launch_bounds__(kSplit * kThreads) step_rows_kernel(const StepArgs a) {
    __shared__ float2 part[kSplit][kThreads / 32];
    __shared__ float2 slice_sum[kSplit];
    bk::pdl_wait();
    const int r = blockIdx.x, W = a.width, n = W / kSplit, sl = threadIdx.x / kThreads, tt = threadIdx.x % kThreads;
    const int base = sl * n;
    float* x = a.streams + (size_t) r * kStreams * W;
    float v[kStreams][kPer];
    float wr[kStreams], ret[kStreams];
    if (a.write) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            wr[s] = 2.0f * sigmoidf(a.write[s]);
            ret[s] = 1.0f - a.max_forget * sigmoidf(-a.retain[s]);
        }
    }
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const int i = base + tt + k * kThreads;
        if (tt + k * kThreads >= n) break;
        float u = 0.f;
        if (a.write) {
            u = a.update[(size_t) r * W + i];
            if (a.update2) u += a.update2[(size_t) r * W + i];
        }
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            float xs = x[(size_t) s * W + i];
            if (a.write) {
                xs = xs * ret[s] + u * wr[s];
                x[(size_t) s * W + i] = xs;
            }
            v[s][k] = xs;
        }
    }
    bk::pdl_launch_dependents();
    if (a.reads == 0) return;
    float f[2][kStreams];
#pragma unroll
    for (int j = 0; j < (MX ? 1 : 2); ++j)
#pragma unroll
        for (int s = 0; s < kStreams; ++s) f[j][s] = j < a.reads ? sigmoidf(a.read[j].logit[s]) : 0.f;
    float o[2][kPer], ss[2] = {0.f, 0.f};
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const bool in = tt + k * kThreads < n;
#pragma unroll
        for (int j = 0; j < (MX ? 1 : 2); ++j) {
            float t = 0.f;
            if (in)
#pragma unroll
                for (int s = 0; s < kStreams; ++s) t += f[j][s] * v[s][k];
            o[j][k] = t;
            ss[j] += t * t;
        }
    }
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) {
        ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o2);
        ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o2);
    }
    if ((tt & 31) == 0) part[sl][tt >> 5] = make_float2(ss[0], ss[1]);
    __syncthreads();
    if (tt == 0) {
        float2 t = make_float2(0.f, 0.f);
        for (int w = 0; w < kThreads / 32; ++w) t.x += part[sl][w].x, t.y += part[sl][w].y;
        slice_sum[sl] = t;
    }
    __syncthreads();
    float2 tot = make_float2(0.f, 0.f);
    for (int b = 0; b < kSplit; ++b) tot.x += slice_sum[b].x, tot.y += slice_sum[b].y;
    const float inv[2] = {1.0f / sqrtf(tot.x / (float) W + a.eps), 1.0f / sqrtf(tot.y / (float) W + a.eps)};
#pragma unroll
    for (int j = 0; j < (MX ? 1 : 2); ++j) {
        if (j >= a.reads) break;
        const StreamRead& rd = a.read[j];
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            if (tt + k * kThreads >= n) break;
            const int i = base + tt + k * kThreads;
            const float y = o[j][k] * inv[j] * rd.norm[i];
            const size_t col = (size_t) r * W + i;
            if constexpr (MX) {
                prefill::mxfp8::put_block(y, rd.out_mx, col, gridDim.x, W);
            } else if (rd.out_bf16) {
                // Each projection rounds the normed value directly, before it leaves the register.
                rd.out_bf16[col] = bk::bf16_from_f32(y);
                prefill::mxfp8::put_block(y, rd.out_mx, col, gridDim.x, W);
            } else {
                rd.out[col] = y;
                if (rd.out_q) q8_1_put(y, static_cast<Q81*>(rd.out_q) + (size_t) r * (W / 32), i);
            }
        }
    }
}

// y = relu(cap tanh(x / cap))^2 and its q8_1 codes: a warp a block of 32 values
__global__ void relu2_q8_1_kernel(const float* __restrict__ x, float* __restrict__ y, Q81* __restrict__ yq, int64_t n,
                                  float cap) {
    bk::pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;   // n is a multiple of 32: only whole warps return
    const float xi = x[i];
    float r = 0.0f;
    if (xi > 0.0f) {
        const float v = fmaxf(cap * tanhf(xi / cap), 0.0f);
        r = v * v;
    }
    if (y) y[i] = r;
    q8_1_put(r, yq, i);
}

}  // namespace

void relu2_q8_1(const float* x, float* y, void* yq, int64_t n, float cap, void* stream) {
    if (n <= 0) return;
    if (n % 32 != 0) throw std::runtime_error("mistral5 relu2_q8_1: a multiple of 32 values");
    bk::launch_pdl(relu2_q8_1_kernel, dim3((unsigned) ((n + 255) / 256)), dim3(256), 0, (cudaStream_t) stream, x, y,
                   static_cast<Q81*>(yq), n, cap);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 relu2_q8_1: ") + cudaGetErrorString(e));
}

void stream_step(float* streams, const float* update, const float* update2, const float* write, const float* retain,
                 float max_forget, const StreamRead* reads, int n_reads, float eps, int rows, int width, void* stream) {
    if (rows <= 0) return;
    if (width % (kSplit * 32) != 0 || width > kSplit * kThreads * kPer || n_reads < 0 || n_reads > 2 ||
        (write && !update))
        throw std::runtime_error("mistral5 stream_step: width, reads or update");
    StepArgs a{streams, update, update2, write, retain, max_forget, eps, width, n_reads, {}};
    for (int j = 0; j < n_reads; ++j) a.read[j] = reads[j];
    const bool gdp = n_reads && reads[n_reads - 1].out_bf16;
    if (!gdp && n_reads == 1 && reads[0].out_mx)
        bk::launch_pdl(step_rows_kernel<true>, dim3((unsigned) rows), dim3(kSplit * kThreads), 0, (cudaStream_t) stream, a);
    else if (gdp || rows >= kStepRowsFrom)   // a block a row, the same sums in the same order
        bk::launch_pdl(step_rows_kernel<false>, dim3((unsigned) rows), dim3(kSplit * kThreads), 0, (cudaStream_t) stream, a);
    else {
        auto kernel = width == 3072 ? step_kernel<3072> : step_kernel<0>;
        bk::launch_pdl(kernel, dim3(kSplit, (unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, a);
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 stream_step: ") + cudaGetErrorString(e));
}

}  // namespace basalt::models::mistral5
#ifdef BASALT_NEMOSAND_M4

#include <dlfcn.h>
#include <vector>
#include <fstream>
namespace basalt::models::mistral5 {
namespace nsm4 {
constexpr int N=6144,D=3072,C=256;
template<int B> __global__ void project(const half2* wt,const float2* x,float*y,int rows){
 int lane=threadIdx.x%32,j=(blockIdx.x*blockDim.x+threadIdx.x)/32;
 int start=blockIdx.y*B;
 wt+=j*(N/2); x+=start*(N/2);
 float a[B]={},b[B]={};
 #pragma unroll 4
 for(int k=lane;k<N/2;k+=32){
  float2 w=__half22float2(wt[k]);
  #pragma unroll
  for(int m=0;m<B;m++){
   float2 v=x[k+m*(N/2)];
   a[m]=fmaf(w.x,v.x,a[m]); b[m]=fmaf(w.y,v.y,b[m]);
  }
 }
 #pragma unroll
 for(int m=0;m<B;m++){
  a[m]+=b[m];
  for(int k=16;k;k/=2)a[m]+=__shfl_down_sync(0xffffffff,a[m],k);
  if(!lane&&start+m<rows)y[(start+m)*N+j]=a[m];
 }
}
__global__ void gate(float* s,const float* y,const float* g,float eps,float alpha){
 s+=blockIdx.x*D*3+2*D;y+=blockIdx.x*N;
 int t=threadIdx.x;
 __shared__ float sh[3][256];
 float a=0,b=0,c=0;
 for(int k=t;k<D;k+=256){float u=s[k],v=y[k];a+=u*u;b+=v*v;c+=u*v*g[k];}
 sh[0][t]=a;sh[1][t]=b;sh[2][t]=c;
 for(int k=128;k;k/=2){__syncthreads();if(t<k)for(int z=0;z<3;++z)sh[z][t]+=sh[z][t+k];}
 __syncthreads();
 float d=sh[2][0]*rsqrtf(sh[0][0]/D+eps)*rsqrtf(sh[1][0]/D+eps)*rsqrtf(float(D));
 float l=copysignf(sqrtf(fmaxf(fabsf(d),1e-6f)),d);
 float f=alpha*fmaxf(0.f,1.f/(1.f+expf(-l))-.05f);
 for(int k=t;k<D;k+=256)s[k]+=f*y[D+k];
}
void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(std::string("NS ")+cudaGetErrorString(e));}
using Gather=void(*)(float*,const int32_t*,const int32_t*,int64_t,int,int);
struct Bridge {
 Gather gather;
 float *dev,*res,*g,*host[3];
 half2 *w;
 cudaEvent_t done[3];
 const int32_t*h,*t;
 int off,count,ring=0;
 int64_t p;
 float alpha=.80f;
 Bridge(){
  auto path=[](const char* k){auto v=getenv(k);if(!v)throw std::runtime_error(k);return v;};
  auto lib=dlopen(path("NS_LIB"),RTLD_NOW|RTLD_LOCAL);
  if(!lib)throw std::runtime_error(dlerror());
  gather=(Gather)dlsym(lib,"ns_gather");if(!gather)throw std::runtime_error("ns_gather");
  ck(cudaMalloc(&dev,C*N*4));ck(cudaMemset(dev,0,C*N*4));ck(cudaMalloc(&res,C*N*4));
  for(int k=0;k<3;++k){ck(cudaMallocHost(&host[k],C*N*4));ck(cudaEventCreateWithFlags(&done[k],cudaEventDisableTiming));}
  auto upload=[&](void** dst,const char* file,size_t start,size_t len){
    std::vector<char> buf(len);
    if(!std::ifstream(path(file),std::ios::binary).seekg(start).read(buf.data(),len))throw std::runtime_error(file);
    ck(cudaMalloc(dst,len));ck(cudaMemcpy(*dst,buf.data(),len,cudaMemcpyHostToDevice));
  };
  upload((void**)&w,"NEMOSAND_KV_BIN",N*N*2,N*N*2);
  upload((void**)&g,"NEMOSAND_GATE_BIN",2*D*4,D*4);
  if(getenv("NS_ABLATE"))alpha=0;
  fprintf(stderr,"NS M4 GPU ready alpha=%g\n",alpha);
 }
 void copy(int j,cudaStream_t st){
  int k=ring;ring=(ring+1)%3;int r=std::min(C,count-j);
  ck(cudaEventSynchronize(done[k]));
  gather(host[k],h,t,p,off+j,r);
  ck(cudaMemcpyAsync(dev,host[k],r*N*4,cudaMemcpyHostToDevice,st));
  ck(cudaEventRecord(done[k],st));
 }
};
Bridge* bridge=nullptr;
}
void ns_stage(const std::vector<int32_t>& history,const int32_t*t,int64_t p,int off,int n,cudaStream_t st){
 using namespace nsm4;
 if(!t||p<0||size_t(p)>history.size())throw std::runtime_error("NS invalid text history");
 if(!bridge)bridge=new Bridge;
 auto& a=*bridge;a.h=history.data();a.t=t;a.off=off;a.count=n;a.p=p;a.copy(0,st);
}
void ns_apply(float*s,int n,int width,float eps,cudaStream_t st){
 using namespace nsm4;
 if(!bridge||width!=D||n!=bridge->count)throw std::runtime_error("NS wrong shape");
 auto& a=*bridge;
 for(int j=0;j<n;j+=C){
  if(j)a.copy(j,st);
  int r=std::min(C,n-j);
  if(r==1) project<1><<<N/4,128,0,st>>>(a.w,(float2*)a.dev,a.res,r);
  else if(r<=4) project<4><<<N/4,128,0,st>>>(a.w,(float2*)a.dev,a.res,r);
  else project<8><<<dim3(N/4,(r+7)/8),128,0,st>>>(a.w,(float2*)a.dev,a.res,r);
  gate<<<r,256,0,st>>>(s+j*D*3,a.res,a.g,eps,a.alpha);
  ck(cudaGetLastError());
 }
}
}
#endif  // BASALT_NEMOSAND_M4
