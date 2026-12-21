// Exhaust all two-byte inputs, including signed zeros, subnormals and both NaNs.
#include "kernels/cuda/fp4_cvt.cuh"
#include "kernels/cuda/mx_mma.cuh"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {
__global__ void pairs(uint4* out) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned w = i | ((i ^ 0xffffu) << 16);
    uint32_t lo, hi;
    basalt::kernels::e4m3x4_f16x2(w, lo, hi);
    const __half2_raw ref = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(i), __NV_E4M3);
    out[i] = make_uint4(lo, hi, basalt::kernels::mxmma::e4m3x2_half2(w), uint32_t(ref.x) | (uint32_t(ref.y) << 16));
}

unsigned reference(unsigned byte) {
    const int exp = (byte >> 3) & 15, mant = byte & 7;
    if (exp == 15 && mant == 7) return 0x7fff;
    const double mag = std::ldexp(double(mant + (exp ? 8 : 0)), exp ? exp - 10 : -9);
    const __half_raw h = __float2half_rn(float(byte & 128 ? -mag : mag));
    return h.x;
}
unsigned expected(unsigned i) { return reference(i & 255) | (reference(i >> 8) << 16); }
}  // namespace

int main() {
    std::vector<uint4> host(65536);
    uint4* dev = nullptr;
    const size_t bytes = host.size() * sizeof(uint4);
    if (cudaMalloc(&dev, bytes) != cudaSuccess) return 1;
    pairs<<<256, 256>>>(dev);
    const auto status = cudaMemcpy(host.data(), dev, bytes, cudaMemcpyDeviceToHost);
    cudaFree(dev);
    if (status != cudaSuccess) return 1;
    for (unsigned i = 0; i < host.size(); ++i) {
        const auto v = host[i];
        if (v.x != expected(i) || v.y != expected(i ^ 0xffffu) || v.z != v.x || v.w != v.x) {
            std::fprintf(stderr, "pair %04x: lo %08x hi %08x mx %08x CUDA %08x CPU %08x\n", i, v.x, v.y, v.z, v.w, expected(i));
            return 1;
        }
    }
    std::puts("65536 E4M3 pairs: bit-exact vs CPU and CUDA");
}
