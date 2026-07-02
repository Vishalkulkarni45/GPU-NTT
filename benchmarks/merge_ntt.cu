#include <cuda_runtime.h>

#include <cstdlib>
#include <cstddef>
#include <iostream>
#include <vector>

#include "merge_ntt/common.cuh"
#include "merge_ntt/ntt.cuh"
#include "merge_ntt/ntt_parameters.cuh"

using namespace merge_ntt;

namespace
{
    std::vector<Goldilocks> make_coeffs(int n)
    {
        std::vector<Goldilocks> coeffs;
        coeffs.reserve(n);

        for (int i = 0; i < n; ++i)
        {
            const RawU64 raw =
                (17 + (static_cast<RawU64>(i) * 131)) % GOLDILOCKS_MODULUS;
            coeffs.push_back(Goldilocks::from_raw_u64_representative(raw));
        }

        return coeffs;
    }

    float time_forward_once(int log_n)
    {
        GoldilocksNegacyclicForwardNttParameters params(log_n);
        const std::vector<Goldilocks> coeffs = make_coeffs(params.n);
        const std::vector<Goldilocks> twiddles = params.build_twiddles();

        const std::size_t coeff_bytes = params.n * sizeof(Goldilocks);
        const std::size_t twiddle_bytes = twiddles.size() * sizeof(Goldilocks);

        Goldilocks* d_poly = nullptr;
        Goldilocks* d_twiddles = nullptr;
        cudaEvent_t start = nullptr;
        cudaEvent_t stop = nullptr;

        MERGE_NTT_CUDA_CHECK(cudaMalloc(&d_poly, coeff_bytes));
        MERGE_NTT_CUDA_CHECK(cudaMalloc(&d_twiddles, twiddle_bytes));
        MERGE_NTT_CUDA_CHECK(cudaEventCreate(&start));
        MERGE_NTT_CUDA_CHECK(cudaEventCreate(&stop));

        MERGE_NTT_CUDA_CHECK(cudaMemcpy(d_poly, coeffs.data(), coeff_bytes,
                                        cudaMemcpyHostToDevice));
        MERGE_NTT_CUDA_CHECK(cudaMemcpy(d_twiddles, twiddles.data(),
                                        twiddle_bytes, cudaMemcpyHostToDevice));

        MERGE_NTT_CUDA_CHECK(cudaEventRecord(start, 0));
        gpu_forward_merge_ntt_inplace(d_poly, d_twiddles, log_n, 0);
        MERGE_NTT_CUDA_CHECK(cudaEventRecord(stop, 0));
        MERGE_NTT_CUDA_CHECK(cudaEventSynchronize(stop));

        float ms = 0.0F;
        MERGE_NTT_CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

        MERGE_NTT_CUDA_CHECK(cudaEventDestroy(start));
        MERGE_NTT_CUDA_CHECK(cudaEventDestroy(stop));
        MERGE_NTT_CUDA_CHECK(cudaFree(d_poly));
        MERGE_NTT_CUDA_CHECK(cudaFree(d_twiddles));

        return ms;
    }
} // namespace

int main(int argc, char* argv[])
{
    MERGE_NTT_CUDA_CHECK(cudaSetDevice(0));

    int first_log_n = 8;
    int last_log_n = 18;

    if (argc > 1 && argv[1][0] >= '0' && argv[1][0] <= '9')
    {
        first_log_n = std::atoi(argv[1]);
        last_log_n = first_log_n;
    }

    std::cout << "logN,N,ms" << std::endl;
    for (int log_n = first_log_n; log_n <= last_log_n; ++log_n)
    {
        std::cout << log_n << "," << (1 << log_n) << ","
                  << time_forward_once(log_n) << std::endl;
    }

    return EXIT_SUCCESS;
}
