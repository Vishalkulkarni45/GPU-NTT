# Goldilocks Merge NTT

This repository is a focused CUDA/C++ implementation of a forward negacyclic
Number Theoretic Transform. It converts one polynomial from coefficient form to
point-value form, so polynomial multiplication can later be done with pointwise
products.

The implementation is intentionally specialized to the Goldilocks field:

```text
p = 2^64 - 2^32 + 1 = 18446744069414584321
```

The reduction code and twiddle generation are for that prime only. CUDA kernels
run Merge-NTT stage slices for one polynomial; there is no generic modulus path.

The codebase keeps one path:

- Goldilocks `uint64_t` field arithmetic only
- `X^N + 1` polynomial ring only
- Single-polynomial forward GPU merge NTT only
- Natural-order input to bit-reversed negacyclic NTT output
- CPU forward NTT reference for correctness checks
- One GPU correctness test, one CUDA-event benchmark

The order-2N psi table uses `psi`, a root with multiplicative order `2N`, because `psi^N = -1`
is the root condition for `X^N + 1`. The order-`N` root would be
`omega = psi^2`; that is not the table stored here. The GPU table stores
`order-2N psi^bit_reverse(i)` so each CT-stage slice can read its multiplier
directly.

## Layout

```text
include/merge_ntt.cuh  Public header (field, tables, NTT entry point)
src/ntt.cu             Library implementation
tests/                 GPU forward NTT correctness test
benchmarks/            CUDA-event forward NTT benchmark
CMakeLists.txt         Single build script
```

## Quick Test

```bash
cmake -S . -B build/tests \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DNTT_TESTS=ON
cmake --build build/tests --parallel
ctest --test-dir build/tests --output-on-failure
```

Run one test directly:

```bash
./build/tests/merge_ntt_forward_test 12
```

## Benchmark

```bash
cmake -S . -B build/benchmarks \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DNTT_BENCH=ON
cmake --build build/benchmarks --target merge_ntt_benchmark --parallel
./build/benchmarks/merge_ntt_benchmark
```

The default benchmark sweep is `logN=8..18`. Pass one numeric argument to run a
single size:

```bash
./build/benchmarks/merge_ntt_benchmark 12
```

Recorded with `./build/benchmarks/merge_ntt_benchmark` on an NVIDIA GeForce
GTX 1650 (`sm_75`, 16 SMs, 4096 MiB, driver 576.80). The time column is from
the normal CUDA-event benchmark, so small sizes are launch dominated. Occupancy
is achieved occupancy from Nsight Compute metric
`sm__warps_active.avg.pct_of_peak_sustained_active`; multi-launch rows use the
average across that transform's launches.

| logN | N | launches | time | est. traffic | est. BW | block threads | shmem/block | achieved occupancy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 256 | 1 | 0.178176 ms | 0.012 MiB | 0.069 GB/s | 128 | 2 KiB | 12.49% |
| 9 | 512 | 1 | 0.059744 ms | 0.025 MiB | 0.446 GB/s | 256 | 4 KiB | 24.95% |
| 10 | 1024 | 1 | 0.061440 ms | 0.055 MiB | 0.933 GB/s | 512 | 8 KiB | 49.53% |
| 11 | 2048 | 2 | 0.199808 ms | 0.148 MiB | 0.779 GB/s | 256 | 4 KiB | 24.89% |
| 12 | 4096 | 2 | 0.022176 ms | 0.312 MiB | 14.776 GB/s | 256 | 4 KiB | 24.91% |
| 13 | 8192 | 2 | 0.016384 ms | 0.656 MiB | 42.000 GB/s | 256 | 4 KiB | 24.90% |
| 14 | 16384 | 2 | 0.235424 ms | 1.375 MiB | 6.124 GB/s | 256 | 4 KiB | 48.09% |
| 15 | 32768 | 2 | 0.121984 ms | 2.875 MiB | 24.714 GB/s | 256 | 4 KiB | 85.38% |
| 16 | 65536 | 2 | 0.501440 ms | 6.000 MiB | 12.547 GB/s | 256 | 4 KiB | 87.80% |
| 17 | 131072 | 3 | 0.210432 ms | 14.500 MiB | 72.253 GB/s | 256 | 4 KiB | 92.03% |
| 18 | 262144 | 3 | 0.283552 ms | 30.000 MiB | 110.940 GB/s | 256 | 4 KiB | 94.71% |

Estimated traffic is:

```text
traffic_bytes = N * (16 * launches + 4 * logN)
```

The `16 * N * launches` term is one 8-byte coefficient load plus one 8-byte
coefficient store per launched slice. The `4 * N * logN` term is one 8-byte
twiddle read for each of the `N / 2` butterflies in each stage. Estimated
bandwidth is `traffic_bytes / time`.

## Citation

The kept GPU path is the merge NTT implementation based on:

```bibtex
@misc{cryptoeprint:2023/1410,
      author = {Ali Şah Özcan and Erkay Savaş},
      title = {Two Algorithms for Fast GPU Implementation of NTT},
      howpublished = {Cryptology ePrint Archive, Paper 2023/1410},
      year = {2023},
      note = {\url{https://eprint.iacr.org/2023/1410}},
      url = {https://eprint.iacr.org/2023/1410}
}
```

## License

This project is licensed under the [Apache License](LICENSE).

## Disclaimer

This project is for learning and experimentation only. It is not production
level code and has not been hardened for real deployments.
