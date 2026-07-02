// Paper: https://eprint.iacr.org/2023/1410

#include "merge_ntt/ntt.cuh"
#include "merge_ntt/common.cuh"

#include <cstddef>
#include <stdexcept>

namespace merge_ntt
{
    namespace
    {
        constexpr int kWarpTailStages = 6;

        struct Slice
        {
            dim3 grid;
            dim3 block;
            std::size_t shmem;
            int first_d;
            int stage0;
            int stages;
            bool write_tmp;
        };

        std::size_t shmem_bytes(int log_coeffs)
        {
            return (static_cast<std::size_t>(1) << log_coeffs) *
                   sizeof(Goldilocks);
        }

        dim3 block_for_stages(int tile_log, int stages)
        {
            return dim3(1 << (tile_log - stages), 1 << (stages - 1), 1);
        }

        Slice single_block_slice(int log_n)
        {
            return Slice{dim3(1, 1, 1),
                         dim3(1 << (log_n - 1), 1, 1),
                         shmem_bytes(log_n),
                         log_n - 1,
                         0,
                         log_n,
                         false};
        }

        Slice prefix_slice(int log_n, int stages, int tile_log)
        {
            return Slice{dim3(1 << (log_n - tile_log), 1, 1),
                         block_for_stages(tile_log, stages),
                         shmem_bytes(tile_log),
                         tile_log - 1,
                         0,
                         stages,
                         true};
        }

        Slice middle_slice(int stage0, int stages, int tile_log)
        {
            return Slice{dim3(1 << stages, 1 << stage0, 1),
                         block_for_stages(tile_log, stages),
                         shmem_bytes(tile_log),
                         tile_log - 1,
                         stage0,
                         stages,
                         true};
        }

        Slice final_slice(int log_n, int stage0, int stages, int tile_log,
                          bool swapped_grid)
        {
            const int tiles = 1 << (log_n - tile_log);
            return Slice{swapped_grid ? dim3(tiles, 1, 1) :
                                        dim3(1, tiles, 1),
                         dim3(1 << (tile_log - 1), 1, 1),
                         shmem_bytes(tile_log),
                         tile_log - 1,
                         stage0,
                         stages,
                         false};
        }
    } // namespace

    __device__ __forceinline__ void butterfly(Goldilocks& u, Goldilocks& v,
                                              const Goldilocks& twiddle)
    {
        const Goldilocks old_u = u;
        const Goldilocks twiddled_v =
            Goldilocks::multiply(v, twiddle);

        u = Goldilocks::add(old_u, twiddled_v);
        v = Goldilocks::subtract(old_u, twiddled_v);
    }

    template <typename Layout>
    __device__ __forceinline__ CoefficientIndex stage_left(const Layout& layout,
                                                           int d)
    {
        return ntt_detail::stage_left_shared_index(layout.left_sh, d);
    }

    template <typename Layout>
    __device__ __forceinline__ void run_stage(
        Goldilocks* sh, const Goldilocks* twiddles, const Layout& layout,
        int& shift, int& d, int& dist, CoefficientIndex& twiddle_base,
        CoefficientIndex left)
    {
        const CoefficientIndex twiddle_i =
            twiddle_base + (layout.q >> shift);

        butterfly(sh[left], sh[left + dist], twiddles[twiddle_i]);

        dist >>= 1;
        --shift;
        --d;
        twiddle_base <<= 1;
    }

    template <bool SyncBefore, bool SyncAfter, bool UpdateAfterLast,
              typename Layout>
    __device__ __forceinline__ void run_stages(
        Goldilocks* sh, const Goldilocks* twiddles, const Layout& layout,
        int count, int& shift, int& d, int& dist,
        CoefficientIndex& twiddle_base, CoefficientIndex& left)
    {
#pragma unroll
        for (int stage = 0; stage < count; ++stage)
        {
            if constexpr (SyncBefore)
            {
                __syncthreads();
            }

            run_stage(sh, twiddles, layout, shift, d, dist, twiddle_base,
                      left);

            if (UpdateAfterLast || stage + 1 < count)
            {
                left = stage_left(layout, d);
            }

            if constexpr (SyncAfter)
            {
                __syncthreads();
            }
        }
    }

    __global__ void SingleBlockKernel(
        Goldilocks* poly, const Goldilocks* __restrict__ twiddles,
        int first_d, int log_n)
    {
        const auto layout =
            ntt_detail::single_block_layout(log_n);

        extern __shared__ char shmem_raw[];
        Goldilocks* sh = reinterpret_cast<Goldilocks*>(shmem_raw);

        int shift = log_n - 1;
        int d = first_d;
        int dist = 1 << d;
        CoefficientIndex twiddle_base = 1;
        CoefficientIndex left = stage_left(layout, d);

        sh[layout.left_sh] = poly[layout.left];
        sh[layout.right_sh] = poly[layout.left + layout.dist];

        __syncthreads();

        run_stages</* SyncBefore = */ false, /* SyncAfter = */ true,
                   /* UpdateAfterLast = */ false>(
            sh, twiddles, layout, first_d + 1, shift, d, dist, twiddle_base,
            left);

        poly[layout.left] = sh[layout.left_sh];
        poly[layout.left + layout.dist] = sh[layout.right_sh];
    }

    template <bool SwapAxes>
    __global__ void SliceKernel(
        Goldilocks* poly, const Goldilocks* __restrict__ twiddles, int first_d,
        int stage0, int stages, int log_n, bool write_tmp)
    {
        const auto layout =
            ntt_detail::slice_layout<SwapAxes>(log_n, stage0, stages);

        extern __shared__ char shmem_raw[];
        Goldilocks* sh = reinterpret_cast<Goldilocks*>(shmem_raw);

        int shift = log_n - stage0 - 1;
        int d = first_d;
        int dist = 1 << d;
        CoefficientIndex twiddle_base =
            static_cast<CoefficientIndex>(1) << stage0;
        CoefficientIndex left = stage_left(layout, d);

        const CoefficientIndex right = layout.left + layout.dist;

        sh[layout.left_sh] = poly[layout.left];
        sh[layout.right_sh] = poly[right];

        if (write_tmp)
        {
            run_stages</* SyncBefore = */ true, /* SyncAfter = */ false,
                       /* UpdateAfterLast = */ false>(
                sh, twiddles, layout, stages, shift, d, dist, twiddle_base,
                left);
            __syncthreads();
        }
        else
        {
            const int synced_stages = stages - kWarpTailStages;

            run_stages</* SyncBefore = */ true, /* SyncAfter = */ false,
                       /* UpdateAfterLast = */ true>(
                sh, twiddles, layout, synced_stages, shift, d, dist,
                twiddle_base, left);

            __syncthreads();

            run_stages</* SyncBefore = */ false, /* SyncAfter = */ false,
                       /* UpdateAfterLast = */ false>(
                sh, twiddles, layout, kWarpTailStages, shift, d, dist,
                twiddle_base, left);
            __syncthreads();
        }

        poly[layout.left] = sh[layout.left_sh];
        poly[right] = sh[layout.right_sh];
    }

    namespace
    {
        template <bool SwapGridAxes>
        __host__ void launch_slice(Goldilocks* poly, Goldilocks* twiddles,
                                   const Slice& slice, int log_n,
                                   cudaStream_t stream)
        {
            SliceKernel<SwapGridAxes>
                <<<slice.grid, slice.block, slice.shmem, stream>>>(
                    poly, twiddles, slice.first_d, slice.stage0, slice.stages,
                    log_n, slice.write_tmp);

            MERGE_NTT_CUDA_CHECK(cudaGetLastError());
        }

    } // namespace

    __host__ void gpu_forward_merge_ntt_inplace(Goldilocks* poly,
                                                Goldilocks* twiddles,
                                                int log_n,
                                                cudaStream_t stream)
    {
        ntt_detail::validate_log_n(log_n);

        switch (log_n)
        {
        case 1:
        case 2:
        case 3:
        case 4:
        case 5:
        case 6:
        case 7:
        case 8:
        case 9:
        {
            const Slice slice = single_block_slice(log_n);
            SingleBlockKernel<<<slice.grid, slice.block, slice.shmem, stream>>>(
                poly, twiddles, slice.first_d, log_n);
            MERGE_NTT_CUDA_CHECK(cudaGetLastError());
            return;
        }

        case 10:
            launch_slice<false>(
                poly, twiddles, final_slice(log_n, 0, 10, 10, false), log_n,
                stream);
            return;

        case 11:
        case 12:
        case 13:
        case 14:
        case 15:
        case 16:
        {
            constexpr int tile_log = 9;
            const int head = log_n - tile_log;

            launch_slice<false>(
                poly, twiddles, prefix_slice(log_n, head, tile_log), log_n,
                stream);
            launch_slice<false>(
                poly, twiddles,
                final_slice(log_n, head, tile_log, tile_log, false), log_n,
                stream);
            return;
        }

        case 17:
        case 18:
        case 19:
        case 20:
        case 21:
        case 22:
        case 23:
        {
            constexpr int tile_log = 9;
            const int head = log_n - tile_log;
            const int first = head / 2;
            const int second = head - first;

            launch_slice<false>(
                poly, twiddles, prefix_slice(log_n, first, tile_log), log_n,
                stream);
            launch_slice<false>(
                poly, twiddles, middle_slice(first, second, tile_log), log_n,
                stream);
            launch_slice<false>(
                poly, twiddles,
                final_slice(log_n, head, tile_log, tile_log, false), log_n,
                stream);
            return;
        }

        case 24:
        {
            constexpr int tile_log = 10;
            const int head = log_n - tile_log;
            const int first = head / 2;
            const int second = head - first;

            launch_slice<false>(
                poly, twiddles, prefix_slice(log_n, first, tile_log), log_n,
                stream);
            launch_slice<false>(
                poly, twiddles, middle_slice(first, second, tile_log), log_n,
                stream);
            launch_slice<false>(
                poly, twiddles,
                final_slice(log_n, head, tile_log, tile_log, false), log_n,
                stream);
            return;
        }

        case 25:
        case 26:
        case 27:
        case 28:
        {
            constexpr int tile_log = 10;
            const int head = log_n - tile_log;
            const int first = head / 2;
            const int second = head - first;

            launch_slice<false>(
                poly, twiddles, prefix_slice(log_n, first, tile_log), log_n,
                stream);
            launch_slice<false>(
                poly, twiddles, middle_slice(first, second, tile_log), log_n,
                stream);
            launch_slice<true>(
                poly, twiddles,
                final_slice(log_n, head, tile_log, tile_log, true), log_n,
                stream);
            return;
        }

        default:
            throw std::invalid_argument("Invalid log_n range!");
        }
    }

} // namespace merge_ntt
