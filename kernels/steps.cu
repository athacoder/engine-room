// Every step of a layer except the matrix products. Set at compile time: HEADS query heads, KV cache heads,
// HD numbers per head, PAGE positions per cache page, SPAN the longest text, QKNORM whether heads are normed.
// WIDE_CACHE keeps keys and values in 32 bits, for checks only.
// Sums run in an order that depends on the token alone, never on its neighbours in the batch.

#define SHARE (HEADS / KV)
#define WARPS 8
#define INFINITY __uint_as_float(0x7f800000u)

__device__ __forceinline__ float half(unsigned short h) { float r; asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h)); return r; }
__device__ __forceinline__ unsigned short to_half(float v) { unsigned short r; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(v)); return r; }
#if WIDE_CACHE
typedef float cell;
#define TO_CELL(v) (v)
__device__ __forceinline__ float4 four(const cell* p) { return *(const float4*)p; }
#else
typedef unsigned short cell;
#define TO_CELL(v) to_half(v)
__device__ __forceinline__ float4 four(const cell* p) {
  ushort4 h = *(const ushort4*)p;
  return make_float4(half(h.x), half(h.y), half(h.z), half(h.w));
}
#endif

// Adds one number per thread. Every thread gets the same total.
__device__ __forceinline__ float together(float v, float* shared) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0) shared[threadIdx.x >> 5] = v;
  __syncthreads();
  v = 0;
  for (int w = 0; w < (blockDim.x >> 5); w++) v += shared[w];
  __syncthreads();
  return v;
}

// x += add (if given), then out = x scaled to unit size, times w. One group per token.
extern "C" __global__ void rms(float* x, const float* add, const float* w, float* out, int dim, float eps) {
  __shared__ float shared[WARPS];
  x += (size_t)blockIdx.x * dim; out += (size_t)blockIdx.x * dim;
  if (add) add += (size_t)blockIdx.x * dim;
  float s = 0;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    float v = x[i];
    if (add) { v += add[i]; x[i] = v; }
    s = fmaf(v, v, s);
  }
  float r = 1.0f / sqrtf(together(s, shared) / dim + eps);
  for (int i = threadIdx.x; i < dim; i += blockDim.x) out[i] = x[i] * r * w[i];
}

// Norms one head and turns it by its position. Queries stay where they are; keys go to the cache.
// One group of HD threads per head.
extern "C" __global__ void turn(float* v, const float* w, const float2* wave, const int* pos, cell* cache, const int* slot, int heads, float eps) {
  __shared__ float shared[HD];
  int row = blockIdx.x / heads, head = blockIdx.x % heads, i = threadIdx.x;
  float* p = v + ((size_t)row * heads + head) * HD;
  float x = p[i];
#if QKNORM
  float r = 1.0f / sqrtf(together(x * x, shared) / HD + eps);
  x = x * r * w[i];
#endif
  shared[i] = x;
  __syncthreads();
  int h = HD / 2, j = i < h ? i : i - h;
  float2 cs = wave[(size_t)pos[row] * h + j];
  float a = shared[j], b = shared[j + h];
  x = i < h ? a * cs.x - b * cs.y : b * cs.x + a * cs.y;
  if (cache) cache[((size_t)slot[row] * KV + head) * HD + i] = TO_CELL(x); else p[i] = x;
}

extern "C" __global__ void keep(const float* v, cell* cache, const int* slot) {
  int i = threadIdx.x;
  cache[(size_t)slot[blockIdx.x] * KV * HD + i] = TO_CELL(v[(size_t)blockIdx.x * KV * HD + i]);
}

// One group per token and cache head. It answers the SHARE query heads that read the same cache head.
// The token's own key and value are read back from the cache too: they were rounded on the way in, and a
// token must look the same whether it was computed just now or earlier.
extern "C" __global__ void attend(const float* q, const cell* K, const cell* V, const int* tables, const int* pos, const int* seq, float* scratch, float* out) {
  __shared__ float Q[SHARE][HD];
  __shared__ float part[WARPS][SHARE][HD];
  __shared__ float shared[WARPS];
  int row = blockIdx.x / KV, head = blockIdx.x % KV, tid = threadIdx.x, n = pos[row] + 1;
#if BUG_NOT_ITSELF
  if (n > 1) n--;
#endif
  int own = -1, other = 0;
  const int* table = tables + (size_t)seq[row] * (SPAN / PAGE);
#if BUG_NEIGHBOUR
  if (seq[row] > 0) { int first = table[-(SPAN / PAGE)]; own = table[0]; other = first; }
  #define SLOT(p) (((size_t)((p) == 0 && own >= 0 ? other : table[(p) / PAGE]) * PAGE + (p) % PAGE) * KV + head) * HD
#else
  #define SLOT(p) (((size_t)table[(p) / PAGE] * PAGE + (p) % PAGE) * KV + head) * HD
#endif
  scratch += (size_t)blockIdx.x * SPAN * SHARE;
  q += ((size_t)row * HEADS + head * SHARE) * HD;
  out += ((size_t)row * HEADS + head * SHARE) * HD;
  for (int i = tid; i < SHARE * HD; i += blockDim.x) Q[i / HD][i % HD] = q[i];
  __syncthreads();

  float best[SHARE];
  for (int r = 0; r < SHARE; r++) best[r] = -INFINITY;
  const float root = 1.0f / sqrtf((float)ROOT);
  for (int p = tid; p < n; p += blockDim.x) {
    const cell* k = K + SLOT(p);
    float s[SHARE] = {};
    for (int i = 0; i < HD; i += 4) {
      float4 a = four(k + i);
      #pragma unroll
      for (int r = 0; r < SHARE; r++) {
        float4 b = *(float4*)&Q[r][i];
        s[r] = fmaf(a.x, b.x, s[r]); s[r] = fmaf(a.y, b.y, s[r]); s[r] = fmaf(a.z, b.z, s[r]); s[r] = fmaf(a.w, b.w, s[r]);
      }
    }
    for (int r = 0; r < SHARE; r++) { float v = s[r] * root; if (p < n - SIGHT) v = -INFINITY; scratch[p * SHARE + r] = v; best[r] = fmaxf(best[r], v); }
  }
  float total[SHARE];
  for (int r = 0; r < SHARE; r++) {
    float b = best[r];
    for (int o = 16; o; o >>= 1) b = fmaxf(b, __shfl_xor_sync(0xffffffffu, b, o));
    if ((tid & 31) == 0) shared[tid >> 5] = b;
    __syncthreads();
    for (int w = 0; w < WARPS; w++) b = fmaxf(b, shared[w]);
    __syncthreads();
    float s = 0;
    for (int p = tid; p < n; p += blockDim.x) { float e = expf(scratch[p * SHARE + r] - b); scratch[p * SHARE + r] = e; s += e; }
    total[r] = together(s, shared);
  }
  int lane = tid & 31, warp = tid >> 5;
  float4 a[SHARE];
  for (int r = 0; r < SHARE; r++) a[r] = make_float4(0, 0, 0, 0);
  for (int p = warp; p < n; p += WARPS) {
    float4 v = four(V + SLOT(p) + lane * 4);
    #pragma unroll
    for (int r = 0; r < SHARE; r++) {
      float e = scratch[p * SHARE + r];
      a[r].x = fmaf(e, v.x, a[r].x); a[r].y = fmaf(e, v.y, a[r].y); a[r].z = fmaf(e, v.z, a[r].z); a[r].w = fmaf(e, v.w, a[r].w);
    }
  }
  for (int r = 0; r < SHARE; r++) *(float4*)&part[warp][r][lane * 4] = a[r];
  __syncthreads();
  for (int i = tid; i < SHARE * HD; i += blockDim.x) {
    float s = 0;
    for (int w = 0; w < WARPS; w++) s += part[w][i / HD][i % HD];
    out[i] = s / total[i / HD];
  }
}

extern "C" __global__ void gate(float* g, const float* up, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) g[i] = g[i] / (1.0f + expf(-g[i])) * up[i];
}

struct Ask { unsigned long long seed; int pos; int target; float heat; float min_p; };
struct Pick { int token; float top, second, logprob, target; int unused; unsigned long long print; };

__device__ __forceinline__ unsigned long long mix(unsigned long long z) {
  z += 0x9e3779b97f4a7c15ull;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

// Chooses the next token from its scores. Chance is not drawn from a stream: each (seed, position, token) has
// its own fixed noise, so the same request makes the same choices whatever else happens. `print` is a
// fingerprint of all scores: integer adding has no order, so equal prints mean equal bits.
extern "C" __global__ void pick(const float* scores, const Ask* asks, Pick* picks, int vocab) {
  __shared__ float shared[WARPS];
  __shared__ float best[256], next[256];
  __shared__ int who[256];
  __shared__ unsigned long long prints[256];
  Ask ask = asks[blockIdx.x];
  scores += (size_t)blockIdx.x * vocab;
  int tid = threadIdx.x;
  float b = -INFINITY, c = -INFINITY;
  int w = vocab;
  unsigned long long print = 0;
  for (int i = tid; i < vocab; i += blockDim.x) {
    float v = scores[i];
    print += mix(((unsigned long long)i << 32) | __float_as_uint(v));
    if (v > b) { c = b; b = v; w = i; } else if (v > c) c = v;
  }
  best[tid] = b; next[tid] = c; who[tid] = w; prints[tid] = print;
  __syncthreads();
  b = c = -INFINITY; w = vocab; print = 0;
  for (int i = 0; i < blockDim.x; i++) {
    print += prints[i];
    if (best[i] > b || (best[i] == b && who[i] < w)) { c = fmaxf(c, b); b = best[i]; w = who[i]; c = fmaxf(c, next[i]); }
    else c = fmaxf(c, best[i]);
  }
  __syncthreads();
  float s = 0;
  for (int i = tid; i < vocab; i += blockDim.x) s += expf(scores[i] - b);
  s = together(s, shared);
  if (ask.heat > 0) {
    float least = b + ask.heat * logf(ask.min_p), n = -INFINITY;
    unsigned long long key = mix(mix(ask.seed) ^ (unsigned long long)ask.pos);
    int at = vocab;
    for (int i = tid; i < vocab; i += blockDim.x) {
      if (scores[i] < least) continue;
      float u = ((float)(unsigned int)(mix(key ^ (unsigned long long)i) >> 41) + 0.5f) * 1.1920928955078125e-7f;
      float v = scores[i] / ask.heat - logf(-logf(u));
      if (v > n) { n = v; at = i; }
    }
    best[tid] = n; who[tid] = at;
    __syncthreads();
    n = -INFINITY;
    for (int i = 0; i < blockDim.x; i++) if (best[i] > n || (best[i] == n && who[i] < w)) { n = best[i]; w = who[i]; }
  }
  if (tid == 0) {
    Pick p;
    p.token = w; p.top = b; p.second = c; p.print = print;
    float all = b + logf(s);
    p.logprob = scores[w] - all;
    p.target = ask.target >= 0 ? scores[ask.target] - all : 0;
    p.unused = 0;
    picks[blockIdx.x] = p;
  }
}
