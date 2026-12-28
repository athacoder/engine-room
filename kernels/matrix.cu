// Y = X * W for packed W, stored in blocks of 256 numbers. In each block, a lane of a warp owns 8 numbers and
// adds up its share of the row, block after block. The 32 shares then join in a fixed tree. A warp works on
// SIDE rows at a time, so that each input is loaded once and used SIDE times. TT, the number of tokens done
// at once, and SIDE only change how much is done together. They never change the order in which one output is
// added up, so they cannot change a bit of it.
//
// With several tokens the inputs no longer fit the card's fast cache, so each group first copies the piece it
// needs into memory of its own (TILED). That made 16 tokens 1.7 times faster on an RTX 3050.
//
// LOOSE builds an engine of the usual kind, for comparison: a crowd is added up in another order than a lone token.
// LOOSE 2 also rounds each result to 16 bits (bf16), as servers do that run a model in its published format.

__device__ __forceinline__ float half(unsigned short h) { float r; asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h)); return r; }

__device__ __forceinline__ float dot(float4 a, float4 b, float s) {
  s = fmaf(a.x, b.x, s); s = fmaf(a.y, b.y, s); s = fmaf(a.z, b.z, s); return fmaf(a.w, b.w, s);
}

// Each format says which numbers of the block a lane owns (four from LOW, four from HIGH) and unpacks them.

#if FORMAT == 4
#define BYTES 144
#define LOW(lane) (((lane) >> 3) * 64 + 4 * ((lane) & 7))
#define HIGH(lane) (LOW(lane) + 32)
__device__ __forceinline__ void unpack(const unsigned int* h, int lane, bool last, float4& lo, float4& hi) {
  unsigned int both = h[0], a = h[1], m = h[2], c = h[3], w = h[4 + lane];
  float d = half(both & 0xffff), dmin = half(both >> 16), sc[2], mn[2];
  #pragma unroll
  for (int u = 0; u < 2; u++) {
    int j = 2 * (lane >> 3) + u, S, M, sh = 8 * (j & 3);
    if (j < 4) { S = (a >> sh) & 63; M = (m >> sh) & 63; }
    else {
      int top = (c >> sh) & 255;
      S = (top & 15) | (((a >> sh) & 255) >> 6 << 4);
      M = (top >> 4) | (((m >> sh) & 255) >> 6 << 4);
    }
    sc[u] = d * S; mn[u] = dmin * M;
  }
#if BUG_WRONG_SCALE
  if (last) sc[0] = sc[1];
#endif
  lo = make_float4((w & 15) * sc[0] - mn[0], ((w >> 8) & 15) * sc[0] - mn[0], ((w >> 16) & 15) * sc[0] - mn[0], ((w >> 24) & 15) * sc[0] - mn[0]);
  hi = make_float4(((w >> 4) & 15) * sc[1] - mn[1], ((w >> 12) & 15) * sc[1] - mn[1], ((w >> 20) & 15) * sc[1] - mn[1], (w >> 28) * sc[1] - mn[1]);
}
#elif FORMAT == 6
#define BYTES 212
#define LOW(lane) (((lane) >> 4) * 128 + 4 * ((lane) & 15))
#define HIGH(lane) (LOW(lane) + 64)
#define SIX(v, i) (float)((int)(((v) >> (8 * i)) & 255) - 32)
__device__ __forceinline__ void unpack(const unsigned int* h, int lane, bool last, float4& lo, float4& hi) {
  int part = lane >> 4, c = 4 * (lane & 15), quarter = c >> 5, l = c & 31, at = LOW(lane);
  const signed char* scale = (const signed char*)(h + 49);
  float d = half(h[0] & 0xffff);
  unsigned int w = h[1 + lane], top = h[33 + part * 8 + (l >> 2)];
  float s0 = d * scale[at >> 4], s1 = d * scale[(at + 64) >> 4];
  unsigned int v0 = (w & 0x0f0f0f0fu) | (((top >> (2 * quarter)) & 0x03030303u) << 4);
  unsigned int v1 = ((w >> 4) & 0x0f0f0f0fu) | (((top >> (2 * quarter + 4)) & 0x03030303u) << 4);
  lo = make_float4(SIX(v0, 0) * s0, SIX(v0, 1) * s0, SIX(v0, 2) * s0, SIX(v0, 3) * s0);
  hi = make_float4(SIX(v1, 0) * s1, SIX(v1, 1) * s1, SIX(v1, 2) * s1, SIX(v1, 3) * s1);
}
#else
// eight file blocks of 32 make one of ours: 8 scales, then 256 bytes
#define BYTES 272
#define LOW(lane) (8 * (lane))
#define HIGH(lane) (8 * (lane) + 4)
#define BYTE(w, i) (float)((int)((w) << (24 - 8 * i)) >> 24)
__device__ __forceinline__ void unpack(const unsigned int* h, int lane, bool last, float4& lo, float4& hi) {
  float d = half(((const unsigned short*)h)[lane >> 2]);
  uint2 w = *(const uint2*)(h + 4 + 2 * lane);
  lo = make_float4(BYTE(w.x, 0) * d, BYTE(w.x, 1) * d, BYTE(w.x, 2) * d, BYTE(w.x, 3) * d);
  hi = make_float4(BYTE(w.y, 0) * d, BYTE(w.y, 1) * d, BYTE(w.y, 2) * d, BYTE(w.y, 3) * d);
}
#endif

#if LOOSE && TILED
#define ADD(s) dot(lo[r], xl, dot(hi[r], xh, s))
#else
#define ADD(s) dot(hi[r], xh, dot(lo[r], xl, s))
#endif

extern "C" __global__ void product(const unsigned char* W, const float* X, float* Y, int rows, int cols) {
#if TILED
  __shared__ float4 tile[TT][64];
#endif
  int blocks = cols >> 8, lane = threadIdx.x & 31, warps = blockDim.x >> 5;
  // rows are a multiple of warps * SIDE, so all warps of a group take the same number of turns and meet at each barrier
  #pragma unroll 1
  for (int row = (blockIdx.x * warps + (threadIdx.x >> 5)) * SIDE; row < rows; row += gridDim.x * warps * SIDE) {
    float s[SIDE][TT] = {};
    #pragma unroll 1
    for (int b = 0; b < blocks; b++) {
#if TILED
      __syncthreads();
      #pragma unroll 1
      for (int i = threadIdx.x; i < TT * 64; i += blockDim.x) tile[i >> 6][i & 63] = ((const float4*)(X + (size_t)(i >> 6) * cols + b * 256))[i & 63];
      __syncthreads();
#endif
      float4 lo[SIDE], hi[SIDE];
      #pragma unroll
      for (int r = 0; r < SIDE; r++) unpack((const unsigned int*)(W + ((size_t)(row + r) * blocks + b) * BYTES), lane, b == blocks - 1, lo[r], hi[r]);
      #pragma unroll
      for (int t = 0; t < TT; t++) {
#if TILED
        const float4* x = tile[t];
#else
        const float4* x = (const float4*)(X + (size_t)t * cols + b * 256);
#endif
        float4 xl = x[LOW(lane) >> 2], xh = x[HIGH(lane) >> 2];
        #pragma unroll
        for (int r = 0; r < SIDE; r++) s[r][t] = ADD(s[r][t]);
      }
    }
    #pragma unroll
    for (int r = 0; r < SIDE; r++)
      #pragma unroll
      for (int t = 0; t < TT; t++) {
        float v = s[r][t];
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
#if LOOSE == 2
        unsigned int u = __float_as_uint(v);
        v = __uint_as_float((u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000u);
#endif
        if (lane == 0) Y[(size_t)t * rows + row + r] = v;
      }
  }
}
