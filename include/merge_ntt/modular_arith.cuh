#ifndef MERGE_NTT_MODULAR_ARITH_CUH
#define MERGE_NTT_MODULAR_ARITH_CUH

#include <cstdint>
#include <ostream>
#include <type_traits>

#include "cuda_runtime.h"

namespace merge_ntt
{
    using RawU64 = std::uint64_t;

    // p = 2^64 - 2^32 + 1.
    static constexpr RawU64 GOLDILOCKS_MODULUS = 0xFFFFFFFF00000001ULL;

    // 2^64 == 2^32 - 1 (mod p).
    static constexpr RawU64 GOLDILOCKS_R = 0xFFFFFFFFULL;

    class Goldilocks
    {
      public:
        __host__ __device__ Goldilocks() : v_(0) {}

        __host__ __device__ __forceinline__ RawU64 canonical_value() const
        {
            return v_;
        }

        static __host__ __device__ __forceinline__ Goldilocks
        from_raw_u64_representative(RawU64 raw)
        {
            return from_canonical_value(sub_mod_if_needed(raw));
        }

        static __host__ __device__ __forceinline__ Goldilocks add(
            const Goldilocks& x, const Goldilocks& y)
        {
            RawU64 raw = x.canonical_value() + y.canonical_value();
            const RawU64 overflow =
                static_cast<RawU64>(raw < x.canonical_value());
            const RawU64 before = raw;

            raw += GOLDILOCKS_R & mask_if(overflow != 0);

            const RawU64 folded =
                overflow & static_cast<RawU64>(raw < before);
            raw += GOLDILOCKS_R & mask_if(folded != 0);

            return canon(raw);
        }

        static __host__ __device__ __forceinline__ Goldilocks subtract(
            const Goldilocks& x, const Goldilocks& y)
        {
            RawU64 raw = x.canonical_value() - y.canonical_value();
            const RawU64 borrow =
                static_cast<RawU64>(x.canonical_value() < y.canonical_value());

            raw -= GOLDILOCKS_R & mask_if(borrow != 0);

            return canon(raw);
        }

        static __host__ __device__ __forceinline__ Goldilocks multiply(
            const Goldilocks& x, const Goldilocks& y)
        {
            const RawU64 a = x.canonical_value();
            const RawU64 b = y.canonical_value();

#ifdef __CUDA_ARCH__
            const RawU64 lo = a * b;
            const RawU64 hi = __umul64hi(a, b);
            return reduce(hi, lo);
#else
            const __uint128_t product =
                static_cast<__uint128_t>(a) * static_cast<__uint128_t>(b);
            return reduce(static_cast<RawU64>(product >> 64),
                          static_cast<RawU64>(product));
#endif
        }

        static __host__ Goldilocks power(Goldilocks base, RawU64 exp)
        {
            Goldilocks acc = from_raw_u64_representative(1ULL);
            Goldilocks pow = base;

            while (exp > 0)
            {
                if (exp & 1)
                {
                    acc = multiply(acc, pow);
                }

                pow = multiply(pow, pow);
                exp >>= 1;
            }

            return acc;
        }

        friend __host__ __device__ __forceinline__ bool
        operator==(const Goldilocks& x, const Goldilocks& y)
        {
            return x.v_ == y.v_;
        }

        friend __host__ __device__ __forceinline__ bool
        operator!=(const Goldilocks& x, const Goldilocks& y)
        {
            return !(x == y);
        }

      private:
        static __host__ __device__ __forceinline__ RawU64 mask_if(bool bit)
        {
            return RawU64{0} - static_cast<RawU64>(bit);
        }

        static __host__ __device__ __forceinline__ RawU64 sub_mod_if_needed(
            RawU64 raw)
        {
            return raw - (GOLDILOCKS_MODULUS &
                          mask_if(raw >= GOLDILOCKS_MODULUS));
        }

        static __host__ __device__ __forceinline__ Goldilocks
        from_canonical_value(RawU64 raw)
        {
            Goldilocks x;
            x.v_ = raw;
            return x;
        }

        static __host__ __device__ __forceinline__ Goldilocks canon(RawU64 raw)
        {
            return from_canonical_value(sub_mod_if_needed(raw));
        }

        static __host__ __device__ __forceinline__ Goldilocks reduce(
            RawU64 hi, RawU64 lo)
        {
            constexpr RawU64 mask32 = GOLDILOCKS_R;

            const RawU64 a0 = lo & mask32;
            const RawU64 a1 = lo >> 32;
            const RawU64 a2 = hi & mask32;
            const RawU64 a3 = hi >> 32;

            const RawU64 mid = a1 + a2;
            const RawU64 carry = mid >> 32;
            const RawU64 mid_lo = mid & mask32;

            RawU64 raw = (mid_lo << 32) + a0 + (carry * GOLDILOCKS_R);

            RawU64 under = static_cast<RawU64>(raw < a2);
            raw -= a2;

            under |= static_cast<RawU64>(raw < a3);
            raw -= a3;

            raw -= GOLDILOCKS_R & mask_if(under != 0);

            return canon(raw);
        }

        RawU64 v_;
    };

    static_assert(sizeof(Goldilocks) == sizeof(RawU64),
                  "Goldilocks must stay a compact 64-bit field element.");

    static_assert(std::is_trivially_copyable<Goldilocks>::value,
                  "Goldilocks must stay trivially copyable for CUDA buffers.");

    inline std::ostream& operator<<(std::ostream& os, const Goldilocks& x)
    {
        return os << x.canonical_value();
    }

} // namespace merge_ntt

#endif // MERGE_NTT_MODULAR_ARITH_CUH
