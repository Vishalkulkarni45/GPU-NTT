#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "merge_ntt.cuh"

using namespace merge_ntt;

namespace
{
    float time_forward_once(int log_n)
    {
        const NttParams params(log_n);

        std::vector<Goldilocks> coeffs(params.n);
        for (int i = 0; i < params.n; ++i)
        {
            coeffs[i] = Goldilocks(17 + 131 * static_cast<std::uint64_t>(i));
        }

        const std::size_t bytes = params.n * sizeof(Goldilocks);
        Goldilocks* d_poly = nullptr;
        Goldilocks* d_twiddles = nullptr;
        cudaEvent_t start = nullptr;
        cudaEvent_t stop = nullptr;

        CUDA_CHECK(cudaMalloc(&d_poly, bytes));
        CUDA_CHECK(cudaMalloc(&d_twiddles, bytes));
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        CUDA_CHECK(
            cudaMemcpy(d_poly, coeffs.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_twiddles, params.twiddles.data(), bytes,
                              cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaEventRecord(start, 0));
        forward_ntt(d_poly, d_twiddles, log_n, 0);
        CUDA_CHECK(cudaEventRecord(stop, 0));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float ms = 0.0F;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
        CUDA_CHECK(cudaFree(d_poly));
        CUDA_CHECK(cudaFree(d_twiddles));

        return ms;
    }
} // namespace

int main(int argc, char* argv[])
{
    CUDA_CHECK(cudaSetDevice(0));

    int first = 8;
    int last = 18;
    if (argc > 1)
    {
        first = last = std::atoi(argv[1]);
    }

    std::cout << "logN,N,ms" << std::endl;
    for (int log_n = first; log_n <= last; ++log_n)
    {
        std::cout << log_n << "," << (1 << log_n) << ","
                  << time_forward_once(log_n) << std::endl;
    }

    return EXIT_SUCCESS;
}
