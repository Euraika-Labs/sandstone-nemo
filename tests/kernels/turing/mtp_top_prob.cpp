// SM75 MTP: compare mapped batched picks and probabilities against a CPU reference.
#include "basalt/kernels/sampler.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void run(int rows, int vocab, bool mapped) {
    std::vector<float> logits(rows * vocab), probs(rows);
    std::vector<int> map(vocab), picks(rows);
    for (int i = 0; i < vocab; ++i) map[i] = 2 * (vocab - i);
    for (int r = 0; r < rows; ++r) {
        float* l = logits.data() + r * vocab;
        for (int i = 0; i < vocab; ++i) l[i] = float((i * 131 + r * 71) % 257) / 32.f - 8.f;
        l[(r * 1025 + 13) % vocab] = 6.f;
        if (r % 2 == 0) l[vocab - 1] = 6.f;  // tie before mapping, not after
    }
    float *x, *p;
    int *m, *y;
    check(cudaMalloc(&x, logits.size() * sizeof(float)));
    check(cudaMalloc(&m, vocab * sizeof(int)));
    check(cudaMalloc(&p, rows * sizeof(float)));
    check(cudaMalloc(&y, rows * sizeof(int)));
    check(cudaMemcpy(x, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(m, map.data(), vocab * sizeof(int), cudaMemcpyHostToDevice));
    if (!basalt::kernels::sample_greedy_top_prob(x, rows, vocab, mapped ? m : nullptr, y, p, nullptr))
        throw std::runtime_error("sampler unavailable");
    check(cudaMemcpy(picks.data(), y, rows * sizeof(int), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(probs.data(), p, rows * sizeof(float), cudaMemcpyDeviceToHost));
    for (int r = 0; r < rows; ++r) {
        const float* l = logits.data() + r * vocab;
        const int id = int(std::max_element(l, l + vocab) - l);
        double sum = 0;
        for (int i = 0; i < vocab; ++i) sum += std::exp(double(l[i]) - l[id]);
        if (picks[r] != (mapped ? map[id] : id) || !std::isfinite(probs[r]) || std::abs(probs[r] * sum - 1.) > 1e-5)
            throw std::runtime_error("wrong token or probability");
    }
    check(cudaFree(x)); check(cudaFree(m)); check(cudaFree(p)); check(cudaFree(y));
}
}  // namespace
int main() {
    for (int rows : {1, 2, 3, 4, 17})
        for (int vocab : {1, 33, 1024, 4097, 65536, 262144})
            for (bool mapped : {false, true}) run(rows, vocab, mapped);
    std::puts("SM75 MTP sampler: 60 cases passed");
}
