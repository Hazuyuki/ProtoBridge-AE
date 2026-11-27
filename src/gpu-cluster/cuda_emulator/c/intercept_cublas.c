/*
 * cuBLAS/cuBLASLt intercepts.
 * GEMM stubs fill output with random data and trace kernel-level metadata
 * matching what nsys/CUPTI captures on real GPU.
 */

#pragma GCC visibility push(default)

#include "cuda_emulator_internal.h"
#include <math.h>
#include <time.h>

/* ------------------------------------------------------------------ */
/* cuBLAS kernel name + grid/block for Ampere (sm_80) bf16 GEMMs      */
/* Derived from nsys captures on A800.                                 */
/* ------------------------------------------------------------------ */

/* Write a GEMM kernel trace entry at kernel launch level (same as nsys). */
static void trace_gemm_kernel(int m, int n, int k, int dtype, int device_id, int stream_id) {
    /* cuBLAS data type: CUDA_R_16BF = 3 (runtime API), CUBLAS_DATA_BF16 = 14 (cuBLAS API) */
    int is_bf16 = (dtype == 3 || dtype == 14);
    int is_fp16 = (dtype == 2);  /* CUDA_R_16F */
    int gridX, gridY, gridZ, blockX, blockY, blockZ;
    const char *kernel_name;

    /* Tiny GEMMs that don't produce kernel launches on real GPU:
     * cuBLAS handles dot/scalar products (m*n == 1) internally.
     * Skip tracing to match nsys kernel-level output. */
    if (m * n <= 1 && k <= 1) return;

    if (is_bf16 && m >= 151936) {
        /* lm_head: very large m vocab GEMM → Ampere ldg8 (non-sliced) variant */
        kernel_name = "ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x5_tn";
        int tiles = ((m + 127) / 128) * ((n + 63) / 64);
        gridX = tiles > 48 ? tiles : 48;
        gridY = 1; gridZ = 1;
        blockX = 128; blockY = 1; blockZ = 1;
    } else if (is_bf16 && n <= 7 && m >= 3072 && k >= 1024) {
        /* Large bf16 gemv (m>=3072, k>=1024): cuBLAS picks Ampere sliced tensor core.
         * E.g. gate/up_proj of Qwen3-0.6B (m=3072, n=1, k=1024) */
        kernel_name = "ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x6_tn";
        gridX = 48;  /* cuBLAS uses fixed grid=48 for this kernel variant */
        gridY = 1; gridZ = 1;
        blockX = 128; blockY = 1; blockZ = 1;
    } else if ((is_bf16 || is_fp16) && n >= 8 && m >= 256 && k >= 128) {
        /* Large bf16/fp16 GEMM (n>=8) → Ampere sliced tensor core */
        kernel_name = "ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x6_tn";
        int tiles = ((m + 127) / 128) * ((n + 63) / 64);
        gridX = tiles > 48 ? tiles : 48;
        gridY = 1; gridZ = 1;
        blockX = 128; blockY = 1; blockZ = 1;
    } else if (is_bf16 && m >= 64) {
        /* bf16 gemv (n<=7, m<3072): standard gemvx kernel */
        kernel_name = "std::enable_if<!T7, void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, float, (bool)0, (bool)1, (bool)1, (bool)0, (int)7, (bool)0, cublasGemvParamsEx<int, cublasGemvTensorStridedBatched<const __nv_bfloat16>, cublasGemvTensorStridedBatched<const __nv_bfloat16>, cublasGemvTensorStridedBatched<__nv_bfloat16>, float>>(T13)";
        /* n=1 decode: grid=128 for m<=1024, grid=256 for 1024<m<3072 */
        gridX = m <= 1024 ? 128 : 256;
        gridY = 1; gridZ = 1;
        blockX = 16; blockY = 8; blockZ = 1;
    } else if (is_fp16 && m >= 64) {
        /* fp16 gemv → gemvx fp16 variant */
        kernel_name = "std::enable_if<!T7, void>::type internal::gemvx::kernel<int, int, __half, __half, __half, float, (bool)0, (bool)1, (bool)1, (bool)0, (int)7, (bool)0, cublasGemvParamsEx<int, cublasGemvTensorStridedBatched<const __half>, cublasGemvTensorStridedBatched<const __half>, cublasGemvTensorStridedBatched<__half>, float>>(T13)";
        gridX = m <= 1024 ? 128 : 256;
        gridY = 1; gridZ = 1;
        blockX = 16; blockY = 8; blockZ = 1;
    } else {
        /* FP32 gemv / small GEMM → gemmk1 kernel */
        kernel_name = "void gemmk1_kernel<int, float, (int)256, (int)5, (bool)1, (bool)0, (bool)0, (bool)0, cublasGemvTensorStridedBatched<const float>, cublasGemvTensorStridedBatched<const float>, cublasGemvTensorStridedBatched<float>, float, (int)0>(cublasGemmk1Params<T2, T9, T10, T11, T12, biasType<T11::value_type, T12>::type>)";
        gridX = (m + 255) / 256;
        if (gridX < 1) gridX = 1;
        gridY = 1; gridZ = 1;
        blockX = 256; blockY = 1; blockZ = 1;
    }

    /* Append the true GEMM dimensions so the ns-3 trace converter can apply a
     * Roofline compute model (flops = 2*m*n*k, bytes = (m*k+k*n+m*n)*dtype).
     * The synthesized cuBLAS kernel name above mimics nsys; the suffix carries
     * the API-level m/n/k/dtype that nsys kernel traces do not expose. */
    char kernel_name_dims[768];
    snprintf(kernel_name_dims, sizeof(kernel_name_dims),
             "%s __dims_m%d_n%d_k%d_dt%d", kernel_name, m, n, k, dtype);

    trace_write_kernel(kernel_name_dims, device_id, stream_id,
                       gridX, gridY, gridZ, blockX, blockY, blockZ);
}

typedef int cublasStatus_t;
#define CUBLAS_STATUS_SUCCESS 0

/* CUDA data type constants */
#define CUDA_R_32F   0
#define CUDA_R_64F   1
#define CUDA_R_16F   2
#define CUDA_R_16BF  3
#define CUDA_R_8I    4
#define CUDA_R_8U    5
#define CUDA_R_32I   6
#define CUDA_R_32U   7

/* cuBLASLt attribute constants */
#define CUBLASLT_MATMUL_DESC_COMPUTE_TYPE         0
#define CUBLASLT_MATMUL_DESC_SCALE_TYPE           1
#define CUBLASLT_MATMUL_DESC_TRANSA               2
#define CUBLASLT_MATMUL_DESC_TRANSB               3
#define CUBLASLT_MATMUL_DESC_EPILOGUE              6
#define CUBLASLT_MATMUL_DESC_BIAS_POINTER          9

#define CUBLASLT_MATRIX_LAYOUT_TYPE               0
#define CUBLASLT_MATRIX_LAYOUT_ORDER              1
#define CUBLASLT_MATRIX_LAYOUT_ROWS               2
#define CUBLASLT_MATRIX_LAYOUT_COLS               3
#define CUBLASLT_MATRIX_LAYOUT_LD                 4
#define CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT        5
#define CUBLASLT_MATRIX_LAYOUT_STRIDE_BATCH_OFFSET 6

typedef struct { void *stream; int pointer_mode; int math_mode; } fake_cublas_handle_t;
typedef struct { int type; int order; int rows; int cols; int ld; long long batch_count; long long stride_batch_offset; } fake_cublaslt_layout_t;
typedef struct { int compute_type; int scale_type; int transa; int transb; int epilogue; void *bias_pointer; } fake_cublaslt_matmul_desc_t;
typedef struct { int max_ws; } fake_cublaslt_pref_t;

/* ---- Random fill helpers ---- */
static uint32_t xorshift32_state = 1;

static inline uint32_t xorshift32(void) {
    uint32_t x = xorshift32_state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    xorshift32_state = x;
    return x;
}

static void seed_rng(void) {
    xorshift32_state = (uint32_t)(getpid() ^ (uint32_t)time(NULL));
    if (xorshift32_state == 0) xorshift32_state = 1;
}

static void fill_random_f32(void *buf, size_t count) {
    float *f = (float *)buf;
    for (size_t i = 0; i < count; i++)
        f[i] = ((float)(xorshift32() & 0x7FFFFFFF) / (float)0x3FFFFFFF) - 1.0f;
}

static void fill_random_f64(void *buf, size_t count) {
    double *d = (double *)buf;
    for (size_t i = 0; i < count; i++)
        d[i] = ((double)(xorshift32() & 0x7FFFFFFF) / (double)0x3FFFFFFF) - 1.0;
}

static void fill_random_f16(void *buf, size_t count) {
    uint16_t *h = (uint16_t *)buf;
    for (size_t i = 0; i < count; i++) {
        float val = ((float)(xorshift32() & 0x7FFFFFFF) / (float)0x3FFFFFFF) - 1.0f;
        uint32_t fbits; memcpy(&fbits, &val, 4);
        uint16_t sign = (fbits >> 16) & 0x8000;
        uint16_t exp = ((fbits >> 23) & 0xFF) - 127 + 15;
        uint16_t frac = (fbits >> 13) & 0x3FF;
        if (exp <= 0) { exp = 0; frac = 0; }
        if (exp >= 31) { exp = 31; frac = 0; }
        h[i] = sign | (exp << 10) | frac;
    }
}

static void fill_random_bf16(void *buf, size_t count) {
    uint16_t *b = (uint16_t *)buf;
    for (size_t i = 0; i < count; i++) {
        float val = ((float)(xorshift32() & 0x7FFFFFFF) / (float)0x3FFFFFFF) - 1.0f;
        uint32_t fbits; memcpy(&fbits, &val, 4);
        b[i] = (uint16_t)(fbits >> 16);
    }
}

static inline size_t elem_size(int cuda_type) {
    switch (cuda_type) {
        case CUDA_R_32F:  return 4;
        case CUDA_R_64F:  return 8;
        case CUDA_R_16F:  return 2;
        case CUDA_R_16BF: return 2;
        case CUDA_R_8I:   return 1;
        default:          return 4;
    }
}

/* Random-fill output C of a GEMM */
static int random_fill_gemm(void *C, int m, int n, int ctype, long long batch_count) {
    static int rng_seeded = 0;
    if (!rng_seeded) { seed_rng(); rng_seeded = 1; }
    if (C == NULL || m <= 0 || n <= 0) return 0;

    alloc_record_t *rec = memory_manager_lookup(C);
    /* Only fill confirmed-accessible (ALLOC_REAL) allocations. Unregistered
     * pointers (torch tensor data_ptrs that bypassed our cudaMalloc intercept,
     * e.g. caching-allocator slabs or host malloc) and PROT_NONE virtual
     * regions are skipped — writing them risks SIGSEGV under the tracing
     * emulator. Filling the output only exists to keep downstream ops from
     * NaN-ing on stale data; registered REAL allocations cover the common
     * torch-allocated path (Qwen3 MoE), and skipped outputs stay zero/garbage
     * which the patched no-op/CPU-fallback downstream tolerates. */
    if (!rec || rec->type != ALLOC_REAL) return 0;

    size_t total = (size_t)m * (size_t)n * (size_t)batch_count;
    switch (ctype) {
        case CUDA_R_32F:  fill_random_f32(C, total); break;
        case CUDA_R_64F:  fill_random_f64(C, total); break;
        case CUDA_R_16F:  fill_random_f16(C, total); break;
        case CUDA_R_16BF: fill_random_bf16(C, total); break;
        default:          fill_random_f32(C, total); break;
    }
    return 1;
}

/* ---- Handle Management ---- */
cublasStatus_t cublasCreate_v2(void **handle) {
    fake_cublas_handle_t *h = calloc(1, sizeof(*h));
    *handle = h;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasDestroy_v2(void *handle) { if (handle) free(handle); return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasSetStream_v2(void *handle, void *stream) { if (handle) ((fake_cublas_handle_t*)handle)->stream = stream; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasSetPointerMode_v2(void *handle, int mode) { if (handle) ((fake_cublas_handle_t*)handle)->pointer_mode = mode; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasGetPointerMode_v2(void *handle, int *mode) { *mode = handle ? ((fake_cublas_handle_t*)handle)->pointer_mode : 0; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasSetMathMode(void *handle, int mode) { if (handle) ((fake_cublas_handle_t*)handle)->math_mode = mode; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasGetMathMode(void *handle, int *mode) { *mode = handle ? ((fake_cublas_handle_t*)handle)->math_mode : 0; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasSetWorkspace_v2(void *handle, void *ws, size_t wsSize) { return CUBLAS_STATUS_SUCCESS; }

/* ---- GEMM Operations ---- */
cublasStatus_t cublasGemmEx(void *h, int transa, int transb, int m, int n, int k,
    const void *alpha, const void *A, int Atype, int lda,
    const void *B, int Btype, int ldb, const void *beta,
    void *C, int Ctype, int ldc, int computeType, int algo) {
    random_fill_gemm(C, m, n, Ctype, 1);
    trace_gemm_kernel(m, n, k, Ctype, 0, 0);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGemmStridedBatchedEx(void *h, int transa, int transb,
    int m, int n, int k, const void *alpha,
    const void *A, int Atype, int lda, long long strideA,
    const void *B, int Btype, int ldb, long long strideB,
    const void *beta, void *C, int Ctype, int ldc, long long strideC,
    long long batchCount, int computeType, int algo) {
    random_fill_gemm(C, m, n, Ctype, batchCount);
    trace_gemm_kernel(m, n, k, Ctype, 0, 0);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSgemm_v2(void *h, int transa, int transb, int m, int n, int k,
    const float *alpha, const float *A, int lda, const float *B, int ldb,
    const float *beta, float *C, int ldc) {
    random_fill_gemm(C, m, n, CUDA_R_32F, 1);
    trace_gemm_kernel(m, n, k, CUDA_R_32F, 0, 0);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasDgemm_v2(void *h, int transa, int transb, int m, int n, int k,
    const double *alpha, const double *A, int lda, const double *B, int ldb,
    const double *beta, double *C, int ldc) {
    random_fill_gemm(C, m, n, CUDA_R_64F, 1);
    trace_gemm_kernel(m, n, k, CUDA_R_64F, 0, 0);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasHgemm(void *h, int transa, int transb, int m, int n, int k,
    const void *alpha, const void *A, int lda, const void *B, int ldb,
    const void *beta, void *C, int ldc) {
    random_fill_gemm(C, m, n, CUDA_R_16F, 1);
    trace_gemm_kernel(m, n, k, CUDA_R_16F, 0, 0);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSgemmStridedBatched(void *h, int transa, int transb, int m, int n, int k,
    const float *alpha, const float *A, int lda, long long strideA,
    const float *B, int ldb, long long strideB, const float *beta,
    float *C, int ldc, long long strideC, long long batchCount) {
    random_fill_gemm(C, m, n, CUDA_R_32F, batchCount);
    trace_gemm_kernel(m, n, k, CUDA_R_32F, 0, 0);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasDgemmStridedBatched(void *h, int transa, int transb, int m, int n, int k,
    const double *alpha, const double *A, int lda, long long strideA,
    const double *B, int ldb, long long strideB, const double *beta,
    double *C, int ldc, long long strideC, long long batchCount) {
    random_fill_gemm(C, m, n, CUDA_R_64F, batchCount);
    trace_gemm_kernel(m, n, k, CUDA_R_64F, 0, 0);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSgemmEx(void *handle, int transa, int transb, int m, int n, int k,
    const float *alpha, const float *A, int Atype, int lda,
    const float *B, int Btype, int ldb, const float *beta,
    float *C, int Ctype, int ldc) {
    random_fill_gemm(C, m, n, CUDA_R_32F, 1);
    trace_gemm_kernel(m, n, k, CUDA_R_32F, 0, 0);
    return CUBLAS_STATUS_SUCCESS;
}

/* BLAS Level 1 stubs */
cublasStatus_t cublasSdot_v2(void *h, int n, const float *x, int incx, const float *y, int incy, float *result) { *result = 0; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasDdot_v2(void *h, int n, const double *x, int incx, const double *y, int incy, double *result) { *result = 0; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasSscal_v2(void *h, int n, const float *alpha, float *x, int incx) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasDscal_v2(void *h, int n, const double *alpha, double *x, int incx) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasSaxpy_v2(void *h, int n, const float *alpha, const float *x, int incx, float *y, int incy) { return CUBLAS_STATUS_SUCCESS; }

/* BLAS Level 2 stubs */
cublasStatus_t cublasSgemv_v2(void *h, int trans, int m, int n, const float *alpha, const float *A, int lda, const float *x, int incx, const float *beta, float *y, int incy) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasDgemv_v2(void *h, int trans, int m, int n, const double *alpha, const double *A, int lda, const double *x, int incx, const double *beta, double *y, int incy) { return CUBLAS_STATUS_SUCCESS; }

/* ---- cuBLASLt ---- */
cublasStatus_t cublasLtMatmul(void *lightHandle, void *matmulDesc,
    const void *alpha, const void *A, void *Adesc, const void *B, void *Bdesc,
    const void *beta, void *C, void *Cdesc, void *D, void *Ddesc,
    void *algo, void *workspace, size_t workspaceSize, void *stream) {
    fake_cublaslt_layout_t *clayout = (fake_cublaslt_layout_t *)Cdesc;
    fake_cublaslt_layout_t *alayout = (fake_cublaslt_layout_t *)Adesc;
    fake_cublaslt_matmul_desc_t *mdesc = (fake_cublaslt_matmul_desc_t *)matmulDesc;
    if (clayout) {
        long long batch = clayout->batch_count > 0 ? clayout->batch_count : 1;
        random_fill_gemm(C, clayout->rows, clayout->cols, clayout->type, batch);
        if (D && D != C) {
            fake_cublaslt_layout_t *dlayout = (fake_cublaslt_layout_t *)Ddesc;
            if (dlayout) {
                long long dbatch = dlayout->batch_count > 0 ? dlayout->batch_count : 1;
                random_fill_gemm(D, dlayout->rows, dlayout->cols, dlayout->type, dbatch);
            }
        }
        /* Derive k from A layout: C = A×B, so k = inner dimension of A.
         * transa=0 (no transpose): A is m×k → k = cols
         * transa=1 (transpose): A is k×m → k = rows */
        int k = 0;
        if (alayout) {
            k = (mdesc && mdesc->transa) ? alayout->rows : alayout->cols;
        }
        trace_gemm_kernel(clayout->rows, clayout->cols, k, clayout->type, 0, 0);
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescCreate(void *desc, int computeType, int scaleType) {
    fake_cublaslt_matmul_desc_t *d = calloc(1, sizeof(*d));
    d->compute_type = computeType; d->scale_type = scaleType;
    *((void**)desc) = d;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatmulDescDestroy(void *desc) { if (desc) free(desc); return CUBLAS_STATUS_SUCCESS; }

cublasStatus_t cublasLtMatmulDescSetAttribute(void *desc, int attr, const void *buf, size_t size) {
    fake_cublaslt_matmul_desc_t *d = (fake_cublaslt_matmul_desc_t*)desc;
    if (!d) return CUBLAS_STATUS_SUCCESS;
    switch (attr) {
        case CUBLASLT_MATMUL_DESC_COMPUTE_TYPE: if (size == sizeof(int)) d->compute_type = *(int*)buf; break;
        case CUBLASLT_MATMUL_DESC_SCALE_TYPE:   if (size == sizeof(int)) d->scale_type = *(int*)buf; break;
        case CUBLASLT_MATMUL_DESC_TRANSA:       if (size == sizeof(int)) d->transa = *(int*)buf; break;
        case CUBLASLT_MATMUL_DESC_TRANSB:       if (size == sizeof(int)) d->transb = *(int*)buf; break;
        case CUBLASLT_MATMUL_DESC_EPILOGUE:     if (size == sizeof(int)) d->epilogue = *(int*)buf; break;
        case CUBLASLT_MATMUL_DESC_BIAS_POINTER: if (size == sizeof(void*)) d->bias_pointer = *(void**)buf; break;
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescGetAttribute(void *desc, int attr, void *buf, size_t size, size_t *sizeWritten) {
    fake_cublaslt_matmul_desc_t *d = (fake_cublaslt_matmul_desc_t*)desc;
    if (!d) return CUBLAS_STATUS_SUCCESS;
    switch (attr) {
        case CUBLASLT_MATMUL_DESC_COMPUTE_TYPE: if (buf && size >= sizeof(int)) *(int*)buf = d->compute_type; if (sizeWritten) *sizeWritten = sizeof(int); break;
        case CUBLASLT_MATMUL_DESC_SCALE_TYPE:   if (buf && size >= sizeof(int)) *(int*)buf = d->scale_type; if (sizeWritten) *sizeWritten = sizeof(int); break;
        case CUBLASLT_MATMUL_DESC_TRANSA:       if (buf && size >= sizeof(int)) *(int*)buf = d->transa; if (sizeWritten) *sizeWritten = sizeof(int); break;
        case CUBLASLT_MATMUL_DESC_TRANSB:       if (buf && size >= sizeof(int)) *(int*)buf = d->transb; if (sizeWritten) *sizeWritten = sizeof(int); break;
        case CUBLASLT_MATMUL_DESC_EPILOGUE:     if (buf && size >= sizeof(int)) *(int*)buf = d->epilogue; if (sizeWritten) *sizeWritten = sizeof(int); break;
        case CUBLASLT_MATMUL_DESC_BIAS_POINTER: if (buf && size >= sizeof(void*)) *(void**)buf = d->bias_pointer; if (sizeWritten) *sizeWritten = sizeof(void*); break;
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulPreferenceCreate(void *pref) { *((void**)pref) = calloc(1, sizeof(fake_cublaslt_pref_t)); return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulPreferenceDestroy(void *pref) { if (pref) free(pref); return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulPreferenceSetAttribute(void *pref, int attr, const void *buf, size_t size) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtMatmulPreferenceGetAttribute(void *pref, int attr, void *buf, size_t size, size_t *sizeWritten) { return CUBLAS_STATUS_SUCCESS; }

cublasStatus_t cublasLtMatmulAlgoGetHeuristic(void *lightHandle, void *matmulDesc,
    void *Adesc, void *Bdesc, void *Cdesc, void *Ddesc, void *pref,
    int requestedAlgoCount, int *returnedAlgoCount, void *heuristicResultsArray) {
    *returnedAlgoCount = 1;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulAlgoCapAttribute(void *algo, int attr, void *buf, size_t size, size_t *sizeWritten) { return CUBLAS_STATUS_SUCCESS; }

cublasStatus_t cublasLtMatrixLayoutCreate(void *layout, int type, int rows, int cols, int ld) {
    fake_cublaslt_layout_t *l = calloc(1, sizeof(*l));
    l->type = type; l->rows = rows; l->cols = cols; l->ld = ld;
    *((void**)layout) = l;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasLtMatrixLayoutDestroy(void *layout) { if (layout) free(layout); return CUBLAS_STATUS_SUCCESS; }

cublasStatus_t cublasLtMatrixLayoutSetAttribute(void *layout, int attr, const void *buf, size_t size) {
    fake_cublaslt_layout_t *l = (fake_cublaslt_layout_t*)layout;
    if (!l) return CUBLAS_STATUS_SUCCESS;
    switch (attr) {
        case CUBLASLT_MATRIX_LAYOUT_TYPE:               if (size == sizeof(int)) l->type = *(int*)buf; break;
        case CUBLASLT_MATRIX_LAYOUT_ORDER:              if (size == sizeof(int)) l->order = *(int*)buf; break;
        case CUBLASLT_MATRIX_LAYOUT_ROWS:               if (size == sizeof(int)) l->rows = *(int*)buf; break;
        case CUBLASLT_MATRIX_LAYOUT_COLS:               if (size == sizeof(int)) l->cols = *(int*)buf; break;
        case CUBLASLT_MATRIX_LAYOUT_LD:                 if (size == sizeof(int)) l->ld = *(int*)buf; break;
        case CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT:        if (size == sizeof(long long)) l->batch_count = *(long long*)buf; break;
        case CUBLASLT_MATRIX_LAYOUT_STRIDE_BATCH_OFFSET: if (size == sizeof(long long)) l->stride_batch_offset = *(long long*)buf; break;
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixLayoutGetAttribute(void *layout, int attr, void *buf, size_t size, size_t *sizeWritten) {
    fake_cublaslt_layout_t *l = (fake_cublaslt_layout_t*)layout;
    if (!l) return CUBLAS_STATUS_SUCCESS;
    switch (attr) {
        case CUBLASLT_MATRIX_LAYOUT_TYPE:               if (buf && size >= sizeof(int)) *(int*)buf = l->type; if (sizeWritten) *sizeWritten = sizeof(int); break;
        case CUBLASLT_MATRIX_LAYOUT_ORDER:              if (buf && size >= sizeof(int)) *(int*)buf = l->order; if (sizeWritten) *sizeWritten = sizeof(int); break;
        case CUBLASLT_MATRIX_LAYOUT_ROWS:               if (buf && size >= sizeof(int)) *(int*)buf = l->rows; if (sizeWritten) *sizeWritten = sizeof(int); break;
        case CUBLASLT_MATRIX_LAYOUT_COLS:               if (buf && size >= sizeof(int)) *(int*)buf = l->cols; if (sizeWritten) *sizeWritten = sizeof(int); break;
        case CUBLASLT_MATRIX_LAYOUT_LD:                 if (buf && size >= sizeof(int)) *(int*)buf = l->ld; if (sizeWritten) *sizeWritten = sizeof(int); break;
        case CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT:        if (buf && size >= sizeof(long long)) *(long long*)buf = l->batch_count; if (sizeWritten) *sizeWritten = sizeof(long long); break;
        case CUBLASLT_MATRIX_LAYOUT_STRIDE_BATCH_OFFSET: if (buf && size >= sizeof(long long)) *(long long*)buf = l->stride_batch_offset; if (sizeWritten) *sizeWritten = sizeof(long long); break;
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtInit(void *lightHandle) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasLtDestroy(void *lightHandle) { return CUBLAS_STATUS_SUCCESS; }

#pragma GCC visibility pop