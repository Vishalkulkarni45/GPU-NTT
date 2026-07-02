#ifndef MERGE_NTT_COMMON_CUH
#define MERGE_NTT_COMMON_CUH

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "merge_ntt/modular_arith.cuh"

namespace merge_ntt
{
    // max N = 2^28 < 2^32.
    using CoefficientIndex = std::uint32_t;

#define MERGE_NTT_CUDA_CHECK(cuda_call)                                        \
    do                                                                         \
    {                                                                          \
        cudaError_t err = cuda_call;                                           \
        if (err != cudaSuccess)                                                \
        {                                                                      \
            throw std::runtime_error("CUDA Error in " + std::string(__FILE__) +\
                                     " at line " + std::to_string(__LINE__) +  \
                                     ": " + cudaGetErrorString(err));          \
        }                                                                      \
    } while (0)

    namespace ntt_detail
    {
        inline void validate_log_n(int log_n)
        {
            if (log_n <= 0 || log_n >= 29)
            {
                throw std::invalid_argument("Invalid log_n range!");
            }
        }

        struct SingleBlockLayout
        {
            int dist; // D_0 = N / 2.
            int left_sh;
            int right_sh;
            CoefficientIndex left;
            CoefficientIndex q;
        };

        __device__ __forceinline__ SingleBlockLayout single_block_layout(
            int log_n)
        {
            const int tx = threadIdx.x;
            const int dist = 1 << (log_n - 1);

            return SingleBlockLayout{
                dist,
                tx,
                tx + dist,
                static_cast<CoefficientIndex>(tx),
                static_cast<CoefficientIndex>(tx)};
        }

        struct SliceLayout
        {
            CoefficientIndex dist; // D_B = 2^(ell - B - 1).
            CoefficientIndex left;
            CoefficientIndex q;
            CoefficientIndex left_sh;
            CoefficientIndex right_sh;
        };

        template <bool SwapGridAxes>
        __device__ __forceinline__ SliceLayout slice_layout(int log_n,
                                                            int stage0,
                                                            int stages)
        {
            const CoefficientIndex tx = threadIdx.x;
            const CoefficientIndex ty = threadIdx.y;
            const CoefficientIndex bx = blockIdx.x;
            const CoefficientIndex by = blockIdx.y;

            const CoefficientIndex dist =
                static_cast<CoefficientIndex>(1) << (log_n - stage0 - 1);
            const CoefficientIndex rows =
                static_cast<CoefficientIndex>(1) << (stages - 1);
            const CoefficientIndex row_stride = dist / rows;

            const CoefficientIndex p = SwapGridAxes ? by : bx;
            const CoefficientIndex h = SwapGridAxes ? bx : by;
            const CoefficientIndex left_sh = tx + (ty * blockDim.x);
            const CoefficientIndex lambda =
                tx + (ty * row_stride) + (blockDim.x * p);

            return SliceLayout{dist,
                               lambda + (2 * h * dist),
                               lambda + (h * dist),
                               left_sh,
                               left_sh + (blockDim.x * blockDim.y)};
        }

        __device__ __forceinline__ CoefficientIndex stage_left_shared_index(
            CoefficientIndex thread_slot, int d)
        {
            const CoefficientIndex group = (thread_slot >> d) << d;
            return group + thread_slot;
        }
    } // namespace ntt_detail

} // namespace merge_ntt

#endif // MERGE_NTT_COMMON_CUH
