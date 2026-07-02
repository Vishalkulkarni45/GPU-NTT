#ifndef MERGE_NTT_NTT_PARAMETERS_CUH
#define MERGE_NTT_NTT_PARAMETERS_CUH

#include <vector>
#include "merge_ntt/modular_arith.cuh"

namespace merge_ntt
{

    // rev_b(x) = reverse low b bits of x.
    int bit_reverse_low_bits(int x, int bits);

    // N = 2^ell.
    // ell = log_n.
    struct GoldilocksNegacyclicForwardNttParameters
    {
        int log_n; // ell = log2(N).
        int n;     // N.

        // Psi[e] = psi^e, 0 <= e < N.
        // ord(psi) = 2N, psi^N = -1, omega = psi^2.
        std::vector<Goldilocks> psi_pows;

        // ell = requested log_n.
        // N = 2^ell.
        explicit GoldilocksNegacyclicForwardNttParameters(int ell);

        // T[t] = Psi[rev_ell(t)] = psi^rev_ell(t).
        std::vector<Goldilocks> build_twiddles() const;
    };

} // namespace merge_ntt
#endif // MERGE_NTT_NTT_PARAMETERS_CUH
