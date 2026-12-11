// mouselens · Complex CPU C++ Kernels (3D MatMul, AoS vs SoA, 1D Stencil, Branchless FMA)

// 1. Baseline contiguous add
void add_contiguous(const float* __restrict a,
                    const float* __restrict b,
                    float* __restrict out,
                    int n) {
    for (int i = 0; i < n; ++i) {
        out[i] = a[i] + b[i];
    }
}

// 2. 3-point 1D Stencil / Convolution (sliding window + FMA)
void stencil_1d(const float* __restrict a, float* __restrict out, int n) {
    for (int i = 1; i < n - 1; ++i) {
        out[i] = 0.25f * a[i - 1] + 0.5f * a[i] + 0.25f * a[i + 1];
    }
}

// 3. Matrix Multiply: i-j-k (column-major B stride -> cache waste)
void matmul_ijk(const float* __restrict a,
                const float* __restrict b,
                float* __restrict c,
                int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < n; ++k) {
                acc += a[i * n + k] * b[k * n + j];
            }
            c[i * n + j] = acc;
        }
    }
}

// 4. Matrix Multiply: i-k-j (direct indexing -> MSVC C5002:1200)
void matmul_ikj(const float* __restrict a,
                const float* __restrict b,
                float* __restrict c,
                int n) {
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < n; ++k) {
            float aik = a[i * n + k];
            for (int j = 0; j < n; ++j) {
                c[i * n + j] += aik * b[k * n + j];
            }
        }
    }
}

// 4b. Matrix Multiply: i-k-j with local row pointers (proves alias-free -> AVX2 FMA!)
void matmul_ikj_rowptr(const float* __restrict a,
                       const float* __restrict b,
                       float* __restrict c,
                       int n) {
    for (int i = 0; i < n; ++i) {
        float* __restrict ci = c + i * n;
        for (int k = 0; k < n; ++k) {
            const float aik = a[i * n + k];
            const float* __restrict bk = b + k * n;
            for (int j = 0; j < n; ++j) {
                ci[j] += aik * bk[j];
            }
        }
    }
}

// 5. AoS vs SoA Particle Step (32B struct stride gather/scatter vs 4B contiguous)
struct Particle {
    float x, y, z, vx, vy, vz, mass, pad;
};

void step_aos(Particle* __restrict p, float dt, int n) {
    for (int i = 0; i < n; ++i) {
        p[i].x += p[i].vx * dt;
    }
}

void step_soa(float* __restrict x, const float* __restrict vx, float dt, int n) {
    for (int i = 0; i < n; ++i) {
        x[i] += vx[i] * dt;
    }
}

// 6. Branchy conditional transform (branchless mask vs scalar branch)
void threshold_fma(const float* __restrict a,
                   const float* __restrict w,
                   float* __restrict out,
                   float thr,
                   int n) {
    for (int i = 0; i < n; ++i) {
        float v = a[i] * w[i];
        out[i] = v > thr ? v : 0.0f;
    }
}
