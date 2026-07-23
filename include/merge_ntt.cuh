// Goldilocks negacyclic forward NTT on the GPU.
// Paper: https://eprint.iacr.org/2023/1410

#ifndef MERGE_NTT_CUH
#define MERGE_NTT_CUH

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                       \
    do                                                                         \
    {                                                                          \
        cudaError_t err_ = (call);                                             \
        if (err_ != cudaSuccess)                                               \
        {                                                                      \
            throw std::runtime_error(std::string("CUDA error at ") + __FILE__ +\
                                     ":" + std::to_string(__LINE__) + ": " +   \
                                     cudaGetErrorString(err_));                \
        }                                                                      \
    } while (0)

namespace merge_ntt
{
    // p = 2^64 - 2^32 + 1.
    constexpr std::uint64_t MOD = 0xFFFFFFFF00000001ULL;

    // 2^64 == R (mod p).
    constexpr std::uint64_t R = 0xFFFFFFFFULL;

    // Field element mod p, always stored canonical (v < MOD).
    struct Goldilocks
    {
        std::uint64_t v;

        Goldilocks() = default;

        // Reduces any u64 once; 2 * MOD > 2^64, so once is enough.
        __host__ __device__ __forceinline__ explicit Goldilocks(
            std::uint64_t x)
            : v(x >= MOD ? x - MOD : x)
        {
        }

        friend __host__ __device__ __forceinline__ Goldilocks
        operator+(Goldilocks a, Goldilocks b)
        {
            std::uint64_t s = a.v + b.v;
            s += (s < a.v) ? R : 0; // wrapped past 2^64: +2^64 == +R (mod p)
            return Goldilocks(s);
        }

        friend __host__ __device__ __forceinline__ Goldilocks
        operator-(Goldilocks a, Goldilocks b)
        {
            std::uint64_t d = a.v - b.v;
            d -= (a.v < b.v) ? R : 0; // borrowed 2^64: -2^64 == -R (mod p)
            return Goldilocks(d);
        }

        friend __host__ __device__ __forceinline__ Goldilocks
        operator*(Goldilocks a, Goldilocks b)
        {
#ifdef __CUDA_ARCH__
            return reduce(__umul64hi(a.v, b.v), a.v * b.v);
#else
            const __uint128_t p =
                static_cast<__uint128_t>(a.v) * static_cast<__uint128_t>(b.v);
            return reduce(static_cast<std::uint64_t>(p >> 64),
                          static_cast<std::uint64_t>(p));
#endif
        }

        friend __host__ __device__ __forceinline__ bool
        operator==(Goldilocks a, Goldilocks b)
        {
            return a.v == b.v;
        }

        friend __host__ __device__ __forceinline__ bool
        operator!=(Goldilocks a, Goldilocks b)
        {
            return a.v != b.v;
        }

        // Reduce hi * 2^64 + lo mod p via 2^64 == 2^32 - 1 (mod p).
        static __host__ __device__ __forceinline__ Goldilocks reduce(
            std::uint64_t hi, std::uint64_t lo)
        {
            const std::uint64_t a0 = lo & R;
            const std::uint64_t a1 = lo >> 32;
            const std::uint64_t a2 = hi & R;
            const std::uint64_t a3 = hi >> 32;

            const std::uint64_t mid = a1 + a2;
            std::uint64_t x = ((mid & R) << 32) + a0 + (mid >> 32) * R;

            std::uint64_t under = static_cast<std::uint64_t>(x < a2);
            x -= a2;
            under |= static_cast<std::uint64_t>(x < a3);
            x -= a3;
            x -= under ? R : 0;

            return Goldilocks(x);
        }

        static __host__ Goldilocks pow(Goldilocks base, std::uint64_t exp)
        {
            Goldilocks acc(1);
            for (; exp; exp >>= 1)
            {
                if (exp & 1)
                {
                    acc = acc * base;
                }
                base = base * base;
            }
            return acc;
        }
    };

    // rev_b(x) = reverse the low `bits` bits of x.
    int bit_reverse(int x, int bits);

    // Tables for the size-N negacyclic NTT over X^N + 1, N = 2^log_n.
    struct NttParams
    {
        int log_n;
        int n;
        std::vector<Goldilocks> psi_pows; // psi_pows[e] = psi^e, ord(psi) = 2N
        std::vector<Goldilocks> twiddles; // twiddles[t] = psi^bit_reverse(t)

        explicit NttParams(int log_n);
    };

    // In place: input a_i in natural order -> output A_r in bit-reversed order.
    __host__ void forward_ntt(Goldilocks* poly, const Goldilocks* twiddles,
                              int log_n, cudaStream_t stream);

} // namespace merge_ntt

#endif // MERGE_NTT_CUH
