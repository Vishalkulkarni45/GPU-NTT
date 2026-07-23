#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "merge_ntt.cuh"

using namespace merge_ntt;

namespace
{
    std::vector<Goldilocks> make_coeffs(int n)
    {
        std::vector<Goldilocks> coeffs;
        coeffs.reserve(n);
        for (int i = 0; i < n; ++i)
        {
            coeffs.push_back(
                Goldilocks(17 + 131 * static_cast<std::uint64_t>(i)));
        }
        return coeffs;
    }

    // Reference CPU forward negacyclic NTT: natural in, bit-reversed out.
    std::vector<Goldilocks> cpu_forward(const NttParams& params,
                                        const std::vector<Goldilocks>& coeffs)
    {
        std::vector<Goldilocks> work = coeffs;
        int dist = params.n;

        for (int groups = 1; groups < params.n; groups <<= 1)
        {
            dist >>= 1;
            for (int j = 0; j < groups; ++j)
            {
                const Goldilocks tau =
                    params.psi_pows[bit_reverse(groups + j, params.log_n)];

                for (int left = 2 * j * dist; left < 2 * j * dist + dist;
                     ++left)
                {
                    const Goldilocks u = work[left];
                    const Goldilocks tv = work[left + dist] * tau;
                    work[left] = u + tv;
                    work[left + dist] = u - tv;
                }
            }
        }
        return work;
    }
} // namespace

int main(int argc, char* argv[])
{
    CUDA_CHECK(cudaSetDevice(0));

    const int log_n = (argc > 1) ? std::atoi(argv[1]) : 5;
    const NttParams params(log_n);

    const std::vector<Goldilocks> coeffs = make_coeffs(params.n);
    const std::vector<Goldilocks> want = cpu_forward(params, coeffs);

    const std::size_t bytes = params.n * sizeof(Goldilocks);
    Goldilocks* d_poly = nullptr;
    Goldilocks* d_twiddles = nullptr;
    CUDA_CHECK(cudaMalloc(&d_poly, bytes));
    CUDA_CHECK(cudaMalloc(&d_twiddles, bytes));
    CUDA_CHECK(
        cudaMemcpy(d_poly, coeffs.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_twiddles, params.twiddles.data(), bytes,
                          cudaMemcpyHostToDevice));

    forward_ntt(d_poly, d_twiddles, log_n, 0);

    std::vector<Goldilocks> got(params.n);
    CUDA_CHECK(cudaMemcpy(got.data(), d_poly, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_poly));
    CUDA_CHECK(cudaFree(d_twiddles));

    for (int i = 0; i < params.n; ++i)
    {
        if (got[i] != want[i])
        {
            std::cerr << "logN=" << log_n << ": mismatch at slot " << i
                      << ": " << got[i].v << " != " << want[i].v << std::endl;
            return EXIT_FAILURE;
        }
    }

    std::cout << "GPU forward NTT OK for logN=" << log_n << "." << std::endl;
    return EXIT_SUCCESS;
}
