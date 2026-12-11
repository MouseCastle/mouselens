// mouselens · Canonical C++ Kernels (Single-Loop, Multi-Loop, 2D Row/Col)

void add_contiguous(const float* __restrict a,
                    const float* __restrict b,
                    float* __restrict out,
                    int n) {
    for (int i = 0; i < n; ++i) {
        out[i] = a[i] + b[i];
    }
}

float sum_strided(const float* __restrict a, int n) {
    float acc = 0.0f;
    for (int i = 0; i < n; ++i) {
        acc += a[i * 8];
    }
    return acc;
}

float sum_fp_reduction(const float* __restrict a, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += a[i];
    }
    return sum;
}

void add_aliased(const float* a,
                 const float* b,
                 float* out,
                 int n) {
    for (int i = 0; i < n; ++i) {
        out[i] = a[i] + b[i];
    }
}

// Single function containing TWO distinct loops (FMA+ReLU map -> scalar reduction)
float pipeline_multi_loop(const float* __restrict a,
                          const float* __restrict w,
                          const float* __restrict b,
                          float* __restrict out,
                          int n) {
    for (int i = 0; i < n; ++i) {
        float t = a[i] * w[i] + b[i];
        out[i] = t > 0.0f ? t : 0.0f;
    }
    float total = 0.0f;
    for (int i = 0; i < n; ++i) {
        total += out[i];
    }
    return total;
}

// 2D nested loops: row-major (contiguous) vs col-major (strided jump)
float matrix_row_major(const float* __restrict mat, int rows, int cols) {
    float acc = 0.0f;
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            acc += mat[i * cols + j];
        }
    }
    return acc;
}

float matrix_col_major(const float* __restrict mat, int rows, int cols) {
    float acc = 0.0f;
    for (int i = 0; i < cols; ++i) {
        for (int j = 0; j < rows; ++j) {
            acc += mat[j * cols + i];
        }
    }
    return acc;
}
