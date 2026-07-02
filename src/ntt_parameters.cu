#include "merge_ntt/ntt_parameters.cuh"

#include <stdexcept>

namespace merge_ntt
{

    int bit_reverse_low_bits(int x, int bits)
    {
        int rev = 0;

        for (int i = 0; i < bits; ++i)
        {
            rev = (rev << 1) | (x & 1);
            x >>= 1;
        }

        return rev;
    }

    GoldilocksNegacyclicForwardNttParameters::
        GoldilocksNegacyclicForwardNttParameters(int ell)
        : log_n(ell), n(0)
    {
        if (log_n <= 0 || log_n > 28)
        {
            throw std::invalid_argument("log_n should be in range 1 to 28.");
        }

        n = 1 << log_n;

        constexpr RawU64 g_raw = 1753635133440165772ULL;
        const Goldilocks g = Goldilocks::from_raw_u64_representative(g_raw);

        // ord(psi) = 2N.
        const RawU64 exp = 1ULL << (31 - log_n);
        const Goldilocks psi = Goldilocks::power(g, exp);

        psi_pows.reserve(n);
        psi_pows.push_back(Goldilocks::from_raw_u64_representative(1ULL));

        for (int e = 1; e < n; ++e)
        {
            psi_pows.push_back(Goldilocks::multiply(psi_pows[e - 1], psi));
        }
    }

    std::vector<Goldilocks>
    GoldilocksNegacyclicForwardNttParameters::build_twiddles() const
    {
        std::vector<Goldilocks> twiddles;
        twiddles.reserve(n);

        for (int t = 0; t < n; ++t)
        {
            const int e = bit_reverse_low_bits(t, log_n);
            twiddles.push_back(psi_pows.at(e));
        }

        return twiddles;
    }

} // namespace merge_ntt
