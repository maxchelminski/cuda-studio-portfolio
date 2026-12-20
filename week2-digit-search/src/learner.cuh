#pragma once

// Start here. Each kernel works on day one. Change one at a time and rebuild.
// The independent baselines, answer kernels, and CPU checkers stay available.

__global__ void student_gemm(const float* a, const float* b, float* c, int m, int n, int k) {
    const int col0 = blockIdx.x * (2 * blockDim.x) + threadIdx.x;
    const int col1 = col0 + blockDim.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;

    // Week 2 Day 3 tiled starter skeleton (uncomment and fill in TODO 1-5):
    constexpr int TILE = 16;
    __shared__ float aTile[TILE][TILE];
    __shared__ float bTile0[TILE][TILE];
    __shared__ float bTile1[TILE][TILE];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    float sum0 = 0.0f;
    float sum1 = 0.0f;

    // Step across the shared inner dimension K in TILE-wide phases.
    for (int k0 = 0; k0 < k; k0 += TILE) {
        // TODO 1: Load aTile[ty][tx] from a at (row, k0 + tx) if in bounds, else 0.0f
        if (row < m && k0 + tx < k) {
            aTile[ty][tx] = a[row * k + (k0 + tx)];
        } else {
            aTile[ty][tx] = 0.0f;
        }
        // TODO 2: Load bTile[ty][tx] from b at (k0 + ty, col) if in bounds, else 0.0f
        if (k0 + ty < k && col0 < n) {
            bTile0[ty][tx] = b[(k0 + ty) * n + col0];
        } else {
            bTile0[ty][tx] = 0.0f;
        }
        if (k0 + ty < k && col1 < n){
            bTile1[ty][tx] = b[(k0 + ty) * n + col1];
        } else {
            bTile1[ty][tx] = 0.0f;
        }
        // TODO 3: Wait for all threads in the block to finish loading aTile and bTile
        __syncthreads();
        for (int t = 0; t < TILE; ++t) {
            float aElement = aTile[ty][t];
            sum0 += aElement * bTile0[t][tx];
            sum1 += aElement * bTile1[t][tx];
        }

        // TODO 4: Wait before the next phase overwrites aTile and bTile
        __syncthreads();
    }

    // TODO 5: Store sum into c[row * n + col] ONLY if (row, col) is inside C
    if (row < m && col0 < n) c[row * n + col0] = sum0;
    if (row < m && col1 < n) c[row * n + col1] = sum1;
}

// A copy is another input vector transformed by the same sparse matrix.
__global__ void student_spmv(const int* offsets, const int* col, const float* values,
                             const float* x, float* y, int rows, int cols, int copies) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= rows * copies) return;
    const int row = index % rows;
    const int base = (index / rows) * cols;
    float sum = 0;
    for (int p = offsets[row]; p < offsets[row + 1]; ++p)
        sum += values[p] * x[base + col[p]];
    y[index] = sum;
}

__global__ void student_reduce(const unsigned* values, int count, unsigned long long* total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) atomicAdd(total, static_cast<unsigned long long>(values[i]));
}

__global__ void student_poisson(const float* current, const float* rhs, float* next, int w, int h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    const int i = y * w + x;
    if (x == 0 || y == 0 || x + 1 == w || y + 1 == h) { next[i] = 0; return; }
    next[i] = 0.25f * (current[i - 1] + current[i + 1] + current[i - w] + current[i + w] + rhs[i]);
}
