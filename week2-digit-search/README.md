# Shared-memory tiling and 1x2 register tiling beats naive GEMM on random seeded matrices where K = 64, K = 256, as well as on matrices representing real digits.

## Hypothesis

Normalized dot products directly measure the alignment of direction between two vectors, regardless of their lengths. Because shared memory tiling reduces repeated loads of matrix data from memory, we would expect larger matrices to receive greater benefit from tiling. For instance, for matrix multiplication with inner dimension K = 64, we would expect reduced tiling benefit compared to K = 256 due to the limit of reusable data for smaller matrices. As matrix sizes increase, the inefficiency of reloading the same data over and over again also increases, making it much more efficient to reuse data for larger matrix multiplication. The arithmetic intensity of these operations does not depend on whether the digits in the data are real or randomly seeded (though the patterns in the data caused by real digits such as sparsity may speed up processing), so 360x1437x256 (random) will benefit the most from tiling.

## Implementations compared

A naive CUDA kernel will perform a matrix multiplication whereby one thread computes the value for one output and reads input data directly from global memory for each thread.  
A tiled kernel (our tile16), where we pre-load "tiles" of the input matrices into shared memory (in our case 16x16 tiles), reduces the memory traffic for a computation since each thread does not need to load information from global memory. tile16 still uses one thread for one output element.  
Our student kernel combines shared-memory tiling with multiple outputs per thread to improve efficiency further. In order to do this, we have to define multiple output columns col0 and col1 according to our block/grid dimensions. col0 is the block index (x) multiplied by two times the block dimension (x) plus the thread index (x) (col0 = blockIdx.x * (2 * blockDim.x) + threadIdx.x). col1 is simply col0 plus the block dimension (x) (col1 = col0 + blockDim.x). Each thread's output will lie on the same row, so we simply define row as the block index (y) multiplied by the block dimension (y) plus the thread index (y) (row = blockIdx.y * blockDim.y + threadIdx.y). Therefore, for block 0 thread 0 with 16x16 blocks/tiles and a 64x64 output, output row = 0, col0 = 0, col1 = 16, while block 1 thread 0 gives us output row = 0, col0 = 32, col1 = 48. Because outputs on the same row of C will use the same row of A, this mechanism allows each thread to efficiently reuse the same row of A without reloading it to compute two output elements in C. Our kernel pads out of bounds loads with 0.0f by checking dimension sizes, and threads are synced after loading in values for the tiles of A and B, and after each thread computes its two output sums, only writing them to c if they are in bounds.
cuBLAS FP32 is included as a reference for NVIDIA's optimized library. 

## Measurements by input

| Input (M × N × K) | naive (ms) | student median (min–max ms) | tile16 (ms) | cuBLAS FP32 (ms) | naive / student |
| --- | ---: | ---: | ---: | ---: | ---: |
| digits 1797 (360 × 1437 × 64) | 0.0391 | 0.0275 (0.0266–0.0466) | 0.0309 | 0.0139 | 1.42× |
| random (360 × 1437 × 64) | 0.0532 | 0.0284 (0.0267–0.0460) | 0.0318 | 0.0133 | 1.87× |
| random (360 × 1437 × 256) | 0.1355 | 0.0902 (0.0901–0.0998) | 0.1025 | 0.0310 | 1.50× |

- Comparing `digits 1797` vs. `random 360×1437×64` isolates: How the pattern of the data including phenomena like sparsity impacts efficiency. Random patterns stress memory uniformly while real digits have more sparsity leading to less stress overall.
- Comparing `random 360×1437×64` vs. `random 360×1437×256` isolates: How matrix size alone by adjusting the inner dimension K from 64 to 256 impacts gains from kernel optimization.

## Numerical and retrieval checks

| Input (M × N × K) | FP64 dot checks | student rel_L2 | Nearest-image label agreement |
| --- | ---: | ---: | ---: |
| digits 1797 (360 × 1437 × 64) | 1026/517320 | 8.02189527e-08 | 343/360 |
| random (360 × 1437 × 64) | 1026/517320 | 1.44762989e-07 | n/a |
| random (360 × 1437 × 256) | 1026/517320 | 2.72218313e-07 | n/a |

It is important to keep track of rel_L2 against FP64 because label agreement only checks if the highest similarity score matches the actual digit label, but a buggy kernel could still have agreed labels even if the similarity scores drift wrongly, i.e. different images of the same digit are matched as the highest score, or one digit being labeled correctly but then becoming wrong plus one digit being labeled wrongly but then becoming correct. Checking rel_L2 against FP64 measures that our computed numbers are accurate across the whole matrix.

## What the experiment settled

I predicted that the K = 256 matrix would have the largest relative benefit from tiling, which actually failed. While student was about 0.0450ms faster than naive, it only corresponds to a 1.5x speedup, whereas the K = 64 matrix student kernel was about 0.0250ms faster than naive, this corresponds to a 1.87x speedup. There was additionally no overlap between student min-max and naive, so the evidence supports that despite having more room to benefit from efficiency, the K = 256 matrix experienced less relative speed compared to K = 64. This may be the case since K = 256 may still be too small and still completely fit in the L2 cache, reducing the benefit of shared memory tiling. Furthermore, overhead costs dominate at smaller matrix sizes, halving the number of blocks needed in the student matrix (via the 2 output per thread mechanism) may have a larger relative impact when the actual amount of arithmetic is relatively small in K = 64. The evidence does suggest that the student kernel with shared memory tiling and multiple outputs per thread does substantially increase speed across the board when compared to a naive kernel, however. I would be interested in testing an even larger shape K like 512 or 1024 to see if the pattern flips like I predicted. 

## Reproduce & Credits

- **Measured hardware & runtime:** NVIDIA GeForce RTX 5070 · sm_120 · runtime 12080 · driver API 13050 · median of 9 CUDA event measurements
- **Standalone replay:** Run `.\build-and-run.ps1` from inside this folder on a Windows machine with NVIDIA CUDA Toolkit, Visual Studio C++ Build Tools, CMake, and Ninja — it compiles `src/` cleanly and regenerates `runs.txt`.
- **Inspect the code:** See [`src/learner.cuh`](src/learner.cuh) (`student_gemm`) and [`src/gemm.cuh`](src/gemm.cuh) (`student_grid` launch); raw 9-trial CUDA-event timings and FP64 checks are in [`runs.txt`](runs.txt).
- **Starter vs. author work:** Baseline (`naive`), reference tiled (`tile16`), cuBLAS wrappers, and timing harness come from CUDA Studio; `student_gemm` in `src/learner.cuh` and its launch grid in `src/gemm.cuh` are the author’s edits.
- **Dataset credit:** E. Alpaydin and C. Kaynak, *Optical Recognition of Handwritten Digits*, UCI Machine Learning Repository (CC BY 4.0, DOI `10.24432/C50P49`). Conversion and checksum details are in [`src/data/DIGITS-CREDIT.md`](src/data/DIGITS-CREDIT.md).
