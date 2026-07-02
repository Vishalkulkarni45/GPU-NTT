// Paper: https://eprint.iacr.org/2023/1410

#ifndef MERGE_NTT_NTT_CUH
#define MERGE_NTT_NTT_CUH

#include <cuda_runtime.h>

#include "merge_ntt/common.cuh"

namespace merge_ntt
{
    // input[i] = a_i -> output[r] = A_rev_ell(r), in place.
    __host__ void gpu_forward_merge_ntt_inplace(
        Goldilocks* poly, Goldilocks* twiddles, int log_n,
        cudaStream_t stream);
} // namespace merge_ntt

#endif // MERGE_NTT_NTT_CUH
