// Merge NTT: twiddle tables, kernels, and the launch plan.
// Paper: https://eprint.iacr.org/2023/1410

#include "merge_ntt.cuh"

#include <cstddef>
#include <stdexcept>

namespace merge_ntt
{
    int bit_reverse(int x, int bits)
    {
        int rev = 0;
        for (int i = 0; i < bits; ++i, x >>= 1)
        {
            rev = (rev << 1) | (x & 1);
        }
        return rev;
    }

    NttParams::NttParams(int ell) : log_n(ell), n(0)
    {
        if (log_n < 1 || log_n > 28)
        {
            throw std::invalid_argument("log_n must be in 1..28");
        }
        n = 1 << log_n;

        // g has order 2^32, so psi = g^(2^(31 - log_n)) has order 2N:
        // psi^N = -1, the root condition for X^N + 1.
        const Goldilocks g(1753635133440165772ULL);
        const Goldilocks psi = Goldilocks::pow(g, 1ULL << (31 - log_n));

        psi_pows.resize(n);
        psi_pows[0] = Goldilocks(1);
        for (int e = 1; e < n; ++e)
        {
            psi_pows[e] = psi_pows[e - 1] * psi;
        }

        twiddles.resize(n);
        for (int t = 0; t < n; ++t)
        {
            twiddles[t] = psi_pows[bit_reverse(t, log_n)];
        }
    }

    namespace
    {
        // The last kWarpTailStages stages of a final slice keep every
        // butterfly inside one warp's 64-slot shared-memory region, so
        // block-wide syncs are skipped there.
        constexpr int kWarpTailStages = 6;

        // One CT butterfly: (u, v) <- (u + t*v, u - t*v).
        __device__ __forceinline__ void butterfly(Goldilocks& u, Goldilocks& v,
                                                  Goldilocks t)
        {
            const Goldilocks a = u;
            const Goldilocks b = v * t;
            u = a + b;
            v = a - b;
        }

        // Shared-memory index of a thread's left butterfly arm at distance 2^d.
        __device__ __forceinline__ unsigned left_index(unsigned slot, int d)
        {
            return ((slot >> d) << d) + slot;
        }

        // Whole transform in one block: N/2 threads, N shared slots.
        __global__ void single_block_kernel(
            Goldilocks* poly, const Goldilocks* __restrict__ twiddles,
            int log_n)
        {
            extern __shared__ char shmem_raw[];
            Goldilocks* sh = reinterpret_cast<Goldilocks*>(shmem_raw);

            const unsigned tx = threadIdx.x;
            const unsigned half = 1u << (log_n - 1);

            sh[tx] = poly[tx];
            sh[tx + half] = poly[tx + half];
            __syncthreads();

            for (int s = 0; s < log_n; ++s)
            {
                const int d = log_n - 1 - s;
                const unsigned left = left_index(tx, d);
                butterfly(sh[left], sh[left + (1u << d)],
                          twiddles[(1u << s) + (tx >> d)]);
                __syncthreads();
            }

            poly[tx] = sh[tx];
            poly[tx + half] = sh[tx + half];
        }

        // One launch runs `stages` consecutive stages starting at `stage0` on
        // a shared-memory tile of 2^(first_d + 1) coefficients. Index names
        // (p, h, lambda, q) follow the paper. warp_tail enables the unsynced
        // tail used only by the last launch.
        template <bool SwapAxes>
        __global__ void slice_kernel(Goldilocks* poly,
                                     const Goldilocks* __restrict__ twiddles,
                                     int first_d, int stage0, int stages,
                                     int log_n, bool warp_tail)
        {
            extern __shared__ char shmem_raw[];
            Goldilocks* sh = reinterpret_cast<Goldilocks*>(shmem_raw);

            const unsigned p = SwapAxes ? blockIdx.y : blockIdx.x;
            const unsigned h = SwapAxes ? blockIdx.x : blockIdx.y;

            const unsigned dist = 1u << (log_n - stage0 - 1);
            const unsigned row_stride = dist >> (stages - 1);
            const unsigned lane = threadIdx.x + threadIdx.y * blockDim.x;
            const unsigned lambda = threadIdx.x + threadIdx.y * row_stride +
                                    blockDim.x * p;
            const unsigned left = lambda + 2 * h * dist;
            const unsigned right = left + dist;
            const unsigned q = lambda + h * dist;
            const unsigned slots = blockDim.x * blockDim.y;

            sh[lane] = poly[left];
            sh[lane + slots] = poly[right];

            const int shift = log_n - stage0 - 1;
            const auto stage = [&](int s)
            {
                const int d = first_d - s;
                const unsigned l = left_index(lane, d);
                butterfly(sh[l], sh[l + (1u << d)],
                          twiddles[(1u << (stage0 + s)) + (q >> (shift - s))]);
            };

            const int synced = warp_tail ? stages - kWarpTailStages : stages;

            for (int s = 0; s < synced; ++s)
            {
                __syncthreads();
                stage(s);
            }
            __syncthreads();

            if (warp_tail)
            {
#pragma unroll
                for (int k = 0; k < kWarpTailStages; ++k)
                {
                    stage(synced + k);
                }
                __syncthreads();
            }

            poly[left] = sh[lane];
            poly[right] = sh[lane + slots];
        }
    } // namespace

    __host__ void forward_ntt(Goldilocks* poly, const Goldilocks* twiddles,
                              int log_n, cudaStream_t stream)
    {
        if (log_n < 1 || log_n > 28)
        {
            throw std::invalid_argument("log_n must be in 1..28");
        }

        if (log_n <= 9)
        {
            single_block_kernel<<<1, 1 << (log_n - 1),
                                  sizeof(Goldilocks) << log_n, stream>>>(
                poly, twiddles, log_n);
            CUDA_CHECK(cudaGetLastError());
            return;
        }

        // Split the log_n stages into up to two grouped launches plus one
        // final launch of `tile` stages; one tile fits a block's shared
        // memory. Tile sizes and split points follow the measured plan.
        const int tile = (log_n == 10 || log_n >= 24) ? 10 : 9;
        const int head = log_n - tile;
        const std::size_t shmem = sizeof(Goldilocks) << tile;

        const auto grouped = [&](int stage0, int stages, dim3 grid)
        {
            const dim3 block(1 << (tile - stages), 1 << (stages - 1));
            slice_kernel<false><<<grid, block, shmem, stream>>>(
                poly, twiddles, tile - 1, stage0, stages, log_n, false);
            CUDA_CHECK(cudaGetLastError());
        };

        if (head >= 8)
        {
            const int first = head / 2;
            const int second = head - first;
            grouped(0, first, dim3(1 << head, 1, 1));
            grouped(first, second, dim3(1 << second, 1 << first, 1));
        }
        else if (head > 0)
        {
            grouped(0, head, dim3(1 << head, 1, 1));
        }

        // Final launch: one block per tile, warp tail on. Grid axes swap for
        // log_n >= 25 to keep the block count in the roomier x dimension.
        const dim3 block(1 << (tile - 1), 1, 1);
        if (log_n >= 25)
        {
            slice_kernel<true><<<dim3(1 << head, 1, 1), block, shmem, stream>>>(
                poly, twiddles, tile - 1, head, tile, log_n, true);
        }
        else
        {
            slice_kernel<false><<<dim3(1, 1 << head, 1), block, shmem,
                                  stream>>>(
                poly, twiddles, tile - 1, head, tile, log_n, true);
        }
        CUDA_CHECK(cudaGetLastError());
    }

} // namespace merge_ntt
