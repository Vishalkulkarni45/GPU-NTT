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

    bool matches(const std::vector<Goldilocks>& got,
                 const std::vector<Goldilocks>& want)
    {
        for (std::size_t i = 0; i < got.size(); ++i)
        {
            if (got[i] != want[i])
            {
                std::cerr << "Mismatch at bit-reversed output slot " << i
                          << ": " << got[i] << " != " << want[i]
                          << std::endl;
                return false;
            }
        }

        return true;
    }

    std::vector<Goldilocks> cpu_forward(
        const GoldilocksNegacyclicForwardNttParameters& params,
        const std::vector<Goldilocks>& coeffs)
    {
        std::vector<Goldilocks> work = coeffs;

        int dist = params.n;
        int groups = 1;

        while (groups < params.n)
        {
            dist >>= 1;

            for (int j = 0; j < groups; ++j)
            {
                const int left0 = 2 * j * dist;
                const int left_end = left0 + dist;
                const int e = bit_reverse_low_bits(groups + j, params.log_n);
                const Goldilocks tau = params.psi_pows[e];

                for (int left = left0; left < left_end; ++left)
                {
                    const int right = left + dist;
                    const Goldilocks u = work[left];
                    const Goldilocks tau_v =
                        Goldilocks::multiply(work[right], tau);

                    work[left] = Goldilocks::add(u, tau_v);
                    work[right] = Goldilocks::subtract(u, tau_v);
                }
            }

            groups <<= 1;
        }

        return work;
    }
} // namespace

int main(int argc, char* argv[])
{
    MERGE_NTT_CUDA_CHECK(cudaSetDevice(0));

    const int log_n = (argc > 1) ? std::atoi(argv[1]) : 5;

    GoldilocksNegacyclicForwardNttParameters params(log_n);

    std::vector<Goldilocks> coeffs = make_coeffs(params.n);
    std::vector<Goldilocks> want = cpu_forward(params, coeffs);

    const std::size_t coeff_bytes = params.n * sizeof(Goldilocks);

    Goldilocks* d_poly = nullptr;
    MERGE_NTT_CUDA_CHECK(cudaMalloc(&d_poly, coeff_bytes));

    MERGE_NTT_CUDA_CHECK(cudaMemcpy(d_poly, coeffs.data(), coeff_bytes,
                                    cudaMemcpyHostToDevice));

    std::vector<Goldilocks> twiddles = params.build_twiddles();
    const std::size_t twiddle_bytes = twiddles.size() * sizeof(Goldilocks);

    Goldilocks* d_twiddles = nullptr;
    MERGE_NTT_CUDA_CHECK(cudaMalloc(&d_twiddles, twiddle_bytes));

    MERGE_NTT_CUDA_CHECK(cudaMemcpy(d_twiddles, twiddles.data(), twiddle_bytes,
                                    cudaMemcpyHostToDevice));

    gpu_forward_merge_ntt_inplace(d_poly, d_twiddles, log_n, 0);

    std::vector<Goldilocks> got(params.n);
    MERGE_NTT_CUDA_CHECK(cudaMemcpy(got.data(), d_poly, coeff_bytes,
                                    cudaMemcpyDeviceToHost));

    const bool ok = matches(got, want);

    MERGE_NTT_CUDA_CHECK(cudaFree(d_poly));
    MERGE_NTT_CUDA_CHECK(cudaFree(d_twiddles));

    if (!ok)
    {
        std::cerr << "GPU forward NTT failed for logN=" << log_n << "."
                  << std::endl;
        return EXIT_FAILURE;
    }

    std::cout << "GPU forward NTT OK for logN=" << log_n << "." << std::endl;
    return EXIT_SUCCESS;
}
