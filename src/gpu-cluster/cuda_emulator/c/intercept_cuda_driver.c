/*
 * CUDA Driver API interceptor for LD_PRELOAD emulation.
 *
 * Intercepts ~60 essential CUDA driver symbols that SGLang/torch actually call.
 * The critical function is cuLaunchKernel, which captures kernel metadata and
 * writes it to the trace file via trace_write_kernel().
 *
 * cuModuleGetFunction stores function name mappings in a hash table so that
 * cuLaunchKernel can resolve CUfunction -> kernel_name.
 *
 * Kernel launch metadata captured via cuLaunchKernel.
 * our implementations when handle == RTLD_NEXT.
 *
 * Build: CMakeLists.txt sets C_VISIBILITY_PRESET hidden, so only symbols
 * within the #pragma GCC visibility push(default) block are exported.
 */

#pragma GCC visibility push(default)

#include "cuda_emulator_internal.h"

/* ========================================================================
 * CUDA type definitions (opaque handles — no real GPU, just pointers)
 * ======================================================================== */

typedef int CUresult;                /* 0 = CUDA_SUCCESS */
typedef void* CUcontext;
typedef void* CUmodule;
typedef void* CUfunction;
typedef void* CUstream;
typedef void* CUevent;
typedef void* CUlinkState;
typedef unsigned int CUdevice_v1;
typedef int CUdevice;                /* modern type */
typedef unsigned long long CUdeviceptr;

/* CUctx_flags */
#define CU_CTX_SCHED_AUTO          0

/* CUevent_flags */
#define CU_EVENT_DEFAULT           0
#define CU_EVENT_DISABLE_TIMING    2

/* CUmem_attach_flags */
#define CU_MEM_ATTACH_GLOBAL       1

/* CUfunction_attribute */
#define CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK    0
#define CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES         1
#define CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES          2
#define CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES          3
#define CU_FUNC_ATTRIBUTE_NUM_REGS                  4
#define CU_FUNC_ATTRIBUTE_PTX_VERSION               5
#define CU_FUNC_ATTRIBUTE_BINARY_VERSION             6

/* CUdevice_attribute — only the ones we handle */
#define CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK                1
#define CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X                      2
#define CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y                      3
#define CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z                      4
#define CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X                       5
#define CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y                       6
#define CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z                       7
#define CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK          8
#define CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY                9
#define CU_DEVICE_ATTRIBUTE_WARP_SIZE                            10
#define CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK              12
#define CU_DEVICE_ATTRIBUTE_CLOCK_RATE                           13
#define CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT                    14
#define CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT                 16
#define CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT                  18
#define CU_DEVICE_ATTRIBUTE_INTEGRATED                           19
#define CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY                  20
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR             75
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR             76
#define CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR       39
#define CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH              45
#define CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE                        46
#define CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR 97
#define CU_DEVICE_ATTRIBUTE_COMPUTE_PREEMPTION_SUPPORTED         90
#define CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS                   31
#define CU_DEVICE_ATTRIBUTE_PCI_BUS_ID                           33
#define CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID                        34
#define CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE                    36
#define CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH              45
#define CU_DEVICE_ATTRIBUTE_TOTAL_MEMORY                         26
#define CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS            82
#define CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH                   95
#define CU_DEVICE_ATTRIBUTE_COOPERATIVE_MULTI_DEVICE_LAUNCH      96
#define CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM 102

/* CUoccupancy_flags */
#define CU_OCCUPANCY_DEFAULT       0

/* ========================================================================
 * Internal state
 * ======================================================================== */

/* Simulated device count — default 8 for A800 8-GPU node */
static int g_device_count = 8;
static int g_initialized = 0;

/* Current context (simplified — single context per process) */
static CUcontext g_current_ctx = NULL;

/* Next stream ID for trace correlation */
static int g_next_stream_id = 1;

/* Function name hash table: CUfunction -> name string
 * Simple open-addressing hash with linear probing.
 */
#define FUNC_TABLE_SIZE 4096

typedef struct {
    CUfunction key;
    char name[256];
} func_entry_t;

static func_entry_t g_func_table[FUNC_TABLE_SIZE];

/* Module tracking: CUmodule -> fat binary data pointer (for cuModuleLoadFatBinary) */
#define MODULE_TABLE_SIZE 256

typedef struct {
    CUmodule key;
    int valid;
} module_entry_t;

static module_entry_t g_module_table[MODULE_TABLE_SIZE];
static int g_module_count = 0;

/* Event pool */
#define MAX_EVENTS 1024

typedef struct {
    CUevent handle;
    int valid;
    int stream_id;
} event_entry_t;

static event_entry_t g_events[MAX_EVENTS];
static int g_event_count = 0;

/* ========================================================================
 * Helpers
 * ======================================================================== */

static void ensure_init(void) {
    if (g_initialized) return;
    g_initialized = 1;

    memory_manager_init();
    trace_writer_init();

    memset(g_func_table, 0, sizeof(g_func_table));
    memset(g_module_table, 0, sizeof(g_module_table));
    memset(g_events, 0, sizeof(g_events));

    const char *dev_count_env = getenv("CUDA_EMULATOR_DEVICE_COUNT");
    if (dev_count_env) {
        int n = atoi(dev_count_env);
        if (n > 0 && n <= 256) g_device_count = n;
    }

    EMU_LOG_DEBUG("CUDA Driver interceptor initialized (devices=%d)\n", g_device_count);
}

/* Hash function for pointer keys */
static unsigned ptr_hash(void *ptr) {
    uintptr_t v = (uintptr_t)ptr;
    v = ((v >> 16) ^ v) * 0x45d9f3b;
    v = ((v >> 16) ^ v) * 0x45d9f3b;
    return (unsigned)((v >> 16) ^ v) % FUNC_TABLE_SIZE;
}

/* Store function name mapping */
static void func_table_put(CUfunction func, const char *name) {
    unsigned idx = ptr_hash(func);
    for (int i = 0; i < FUNC_TABLE_SIZE; i++) {
        unsigned slot = (idx + i) % FUNC_TABLE_SIZE;
        if (g_func_table[slot].key == NULL || g_func_table[slot].key == func) {
            g_func_table[slot].key = func;
            strncpy(g_func_table[slot].name, name, sizeof(g_func_table[slot].name) - 1);
            g_func_table[slot].name[sizeof(g_func_table[slot].name) - 1] = '\0';
            return;
        }
    }
    fprintf(stderr, "[EMU] Function table full, cannot store %s\n", name);
}

/* Look up function name by CUfunction handle */
static const char *func_table_get(CUfunction func) {
    if (!func) return "(null)";
    unsigned idx = ptr_hash(func);
    for (int i = 0; i < FUNC_TABLE_SIZE; i++) {
        unsigned slot = (idx + i) % FUNC_TABLE_SIZE;
        if (g_func_table[slot].key == func)
            return g_func_table[slot].name;
        if (g_func_table[slot].key == NULL)
            break;  /* not found */
    }
    return "(unknown_kernel)";
}

/* Extract stream ID from CUstream handle for trace */
static int stream_to_id(CUstream stream) {
    if (!stream) return 0;  /* default stream */
    /* We store a small ID in the lower bits via stream creation */
    return (int)(intptr_t)stream;
}

/* ========================================================================
 * CUDA Driver API — Initialization / Device
 * ======================================================================== */

CUresult cuInit(unsigned int Flags) {
    (void)Flags;
    ensure_init();
    return 0;
}

CUresult cuDeviceGetCount(int *count) {
    ensure_init();
    if (count) *count = g_device_count;
    return 0;
}

CUresult cuDeviceGet(CUdevice *device, int ordinal) {
    ensure_init();
    if (ordinal < 0 || ordinal >= g_device_count) {
        return 1; /* CUDA_ERROR_INVALID_DEVICE */
    }
    if (device) *device = ordinal;
    return 0;
}

CUresult cuDeviceGetAttribute(int *pi, int attrib, CUdevice dev) {
    (void)dev;
    ensure_init();
    if (!pi) return 1;

    /* Return A800-like values */
    switch (attrib) {
        case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR:      *pi = 8;  break;
        case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR:      *pi = 0;  break;
        case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK:         *pi = 1024; break;
        case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X:               *pi = 1024; break;
        case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y:               *pi = 1024; break;
        case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z:               *pi = 64;  break;
        case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X:                *pi = 2147483647; break;
        case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y:                *pi = 65535; break;
        case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z:                *pi = 65535; break;
        case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK:   *pi = 49152; break;
        case CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY:         *pi = 65536; break;
        case CU_DEVICE_ATTRIBUTE_WARP_SIZE:                     *pi = 32;  break;
        case CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK:       *pi = 65536; break;
        case CU_DEVICE_ATTRIBUTE_CLOCK_RATE:                    *pi = 1410000; break;  /* 1410 MHz */
        case CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT:             *pi = 512; break;
        case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT:          *pi = 108; break;  /* A800 SM count */
        case CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT:           *pi = 0;   break;
        case CU_DEVICE_ATTRIBUTE_INTEGRATED:                    *pi = 0;   break;
        case CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY:           *pi = 1;   break;
        case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR: *pi = 2048; break;
        case CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH:       *pi = 512; break;  /* 512-bit */
        case CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE:                 *pi = 41943040; break;  /* 40 MB */
        case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: *pi = 101376; break;
        case CU_DEVICE_ATTRIBUTE_COMPUTE_PREEMPTION_SUPPORTED:  *pi = 1;   break;
        case CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS:            *pi = 1;   break;
        case CU_DEVICE_ATTRIBUTE_PCI_BUS_ID:                    *pi = 0;   break;
        case CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID:                 *pi = 0;   break;
        case CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE:             *pi = 1512000; break;  /* 1512 MHz */
        case CU_DEVICE_ATTRIBUTE_TOTAL_MEMORY:                  *pi = 1;   break;  /* deprecated, use cuDeviceTotalMem */
        case CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS:     *pi = 1;   break;
        case CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH:            *pi = 1;   break;
        case CU_DEVICE_ATTRIBUTE_COOPERATIVE_MULTI_DEVICE_LAUNCH: *pi = 1; break;
        case CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM: *pi = 1; break;
        default: *pi = 0; break;
    }
    return 0;
}

CUresult cuDeviceGetName(char *name, int len, CUdevice dev) {
    (void)dev;
    if (name && len > 0) {
        strncpy(name, "NVIDIA A800-SXM4-80GB", len - 1);
        name[len - 1] = '\0';
    }
    return 0;
}

CUresult cuDeviceTotalMem_v2(size_t *bytes, CUdevice dev) {
    (void)dev;
    if (bytes) *bytes = (size_t)80ULL * 1024 * 1024 * 1024;  /* 80 GB */
    return 0;
}

/* ========================================================================
 * Context management
 * ======================================================================== */

CUresult cuCtxCreate_v2(CUcontext *pctx, unsigned int flags, CUdevice dev) {
    (void)flags;
    (void)dev;
    ensure_init();
    if (!pctx) return 1;
    /* Allocate a sentinel pointer as context handle */
    *pctx = (CUcontext)(intptr_t)1;
    g_current_ctx = *pctx;
    return 0;
}

CUresult cuCtxDestroy_v2(CUcontext ctx) {
    if (ctx == g_current_ctx) g_current_ctx = NULL;
    return 0;
}

CUresult cuCtxSetCurrent(CUcontext ctx) {
    g_current_ctx = ctx;
    return 0;
}

CUresult cuCtxGetCurrent(CUcontext *pctx) {
    if (pctx) *pctx = g_current_ctx;
    return 0;
}

CUresult cuCtxSynchronize(void) {
    return 0;
}

CUresult cuCtxPushCurrent_v2(CUcontext ctx) {
    g_current_ctx = ctx;
    return 0;
}

CUresult cuCtxPopCurrent_v2(CUcontext *pctx) {
    if (pctx) *pctx = g_current_ctx;
    g_current_ctx = NULL;
    return 0;
}

CUresult cuCtxGetDevice(CUdevice *device) {
    if (device) *device = 0;
    return 0;
}

CUresult cuDevicePrimaryCtxRetain(CUcontext *pctx, CUdevice dev) {
    (void)dev;
    if (pctx) {
        *pctx = (CUcontext)(intptr_t)1;
        g_current_ctx = *pctx;
    }
    return 0;
}

CUresult cuDevicePrimaryCtxRelease(CUdevice dev) {
    (void)dev;
    return 0;
}

CUresult cuDevicePrimaryCtxReset(CUdevice dev) {
    (void)dev;
    return 0;
}

/* ========================================================================
 * Memory management
 * ======================================================================== */

CUresult cuMemAlloc_v2(CUdeviceptr *dptr, size_t bytesize) {
    ensure_init();
    if (!dptr) return 1;
    alloc_type_t type = getenv("CUDA_EMULATOR_ACCESSIBLE_ALLOC") ? ALLOC_REAL : ALLOC_VIRTUAL;
    void *ptr = memory_manager_alloc(bytesize, 0, type);
    if (!ptr) return 2; /* CUDA_ERROR_OUT_OF_MEMORY */
    *dptr = (CUdeviceptr)ptr;
    EMU_LOG_DEBUG("cuMemAlloc_v2: %zu bytes -> %p\n", bytesize, ptr);
    return 0;
}

CUresult cuMemFree_v2(CUdeviceptr dptr) {
    if (dptr) memory_manager_free((void *)dptr);
    return 0;
}

CUresult cuMemAllocManaged(CUdeviceptr *dptr, size_t bytesize, unsigned int flags) {
    (void)flags;
    ensure_init();
    if (!dptr) return 1;
    void *ptr = memory_manager_alloc(bytesize, 0, ALLOC_REAL);
    if (!ptr) return 2;
    *dptr = (CUdeviceptr)ptr;
    return 0;
}

CUresult cuMemGetInfo_v2(size_t *free, size_t *total) {
    if (total) *total = (size_t)80ULL * 1024 * 1024 * 1024;  /* 80 GB */
    if (free)  *free  = (size_t)70ULL * 1024 * 1024 * 1024;  /* 70 GB free */
    return 0;
}

CUresult cuMemHostRegister(void *p, size_t bytesize, unsigned int Flags) {
    (void)p;
    (void)bytesize;
    (void)Flags;
    return 0;
}

CUresult cuMemHostUnregister(void *p) {
    (void)p;
    return 0;
}

CUresult cuMemHostGetDevicePointer_v2(CUdeviceptr *pdptr, void *p, unsigned int Flags) {
    (void)Flags;
    if (pdptr) *pdptr = (CUdeviceptr)p;  /* unified addressing */
    return 0;
}

/* ========================================================================
 * Memory copy
 * ======================================================================== */

CUresult cuMemcpyHtoD_v2(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount) {
    if (ByteCount == 0) return 0;
    if (!dstDevice || !srcHost) return 1;
    /* Device memory is mmap'd CPU memory. Make virtual allocs accessible. */
    alloc_record_t *rec = memory_manager_lookup((void*)dstDevice);
    if (rec && rec->type == ALLOC_VIRTUAL) {
        memory_manager_make_accessible((void*)dstDevice);
    }
    memcpy((void*)dstDevice, srcHost, ByteCount);
    return 0;
}

CUresult cuMemcpyDtoH_v2(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount) {
    if (ByteCount == 0) return 0;
    if (!dstHost || !srcDevice) return 1;
    alloc_record_t *rec = memory_manager_lookup((void*)srcDevice);
    if (rec && rec->type == ALLOC_VIRTUAL) {
        memory_manager_make_accessible((void*)srcDevice);
    }
    memcpy(dstHost, (void*)srcDevice, ByteCount);
    return 0;
}

CUresult cuMemcpyDtoD_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount) {
    if (ByteCount == 0) return 0;
    if (!dstDevice || !srcDevice) return 1;
    alloc_record_t *drec = memory_manager_lookup((void*)dstDevice);
    if (drec && drec->type == ALLOC_VIRTUAL) {
        memory_manager_make_accessible((void*)dstDevice);
    }
    alloc_record_t *srec = memory_manager_lookup((void*)srcDevice);
    if (srec && srec->type == ALLOC_VIRTUAL) {
        memory_manager_make_accessible((void*)srcDevice);
    }
    /* Use memmove: fake-device regions may overlap (e.g. tensor views). */
    memmove((void*)dstDevice, (void*)srcDevice, ByteCount);
    return 0;
}

CUresult cuMemcpyHtoDAsync_v2(CUdeviceptr dstDevice, const void *srcHost,
                               size_t ByteCount, CUstream hStream) {
    (void)hStream;
    return cuMemcpyHtoD_v2(dstDevice, srcHost, ByteCount);
}

CUresult cuMemcpyDtoHAsync_v2(void *dstHost, CUdeviceptr srcDevice,
                               size_t ByteCount, CUstream hStream) {
    (void)hStream;
    return cuMemcpyDtoH_v2(dstHost, srcDevice, ByteCount);
}

/* ========================================================================
 * Stream management
 * ======================================================================== */

CUresult cuStreamCreate(CUstream *phStream, unsigned int Flags) {
    (void)Flags;
    ensure_init();
    if (!phStream) return 1;
    /* Use incrementing IDs as stream handles */
    int id = g_next_stream_id++;
    *phStream = (CUstream)(intptr_t)id;
    return 0;
}

CUresult cuStreamDestroy(CUstream hStream) {
    (void)hStream;
    return 0;
}

CUresult cuStreamSynchronize(CUstream hStream) {
    (void)hStream;
    return 0;
}

CUresult cuStreamCreateWithPriority(CUstream *phStream, unsigned int Flags,
                                     int priority) {
    (void)Flags;
    (void)priority;
    return cuStreamCreate(phStream, 0);
}

/* ========================================================================
 * Module loading — the key to tracking kernel names
 * ======================================================================== */

CUresult cuModuleLoadData(CUmodule *module, const void *image) {
    (void)image;
    ensure_init();
    if (!module) return 1;
    /* Return a unique sentinel as the module handle */
    void *h = (void *)(intptr_t)(0x1000 + g_module_count);
    *module = h;
    if (g_module_count < MODULE_TABLE_SIZE) {
        g_module_table[g_module_count].key = h;
        g_module_table[g_module_count].valid = 1;
        g_module_count++;
    }
    return 0;
}

CUresult cuModuleLoadDataEx(CUmodule *module, const void *image,
                             unsigned int numOptions, void *options,
                             void *optionValues) {
    (void)numOptions;
    (void)options;
    (void)optionValues;
    return cuModuleLoadData(module, image);
}

CUresult cuModuleLoadFatBinary(CUmodule *module, const void *fatCubin) {
    (void)fatCubin;
    ensure_init();
    if (!module) return 1;
    void *h = (void *)(intptr_t)(0x2000 + g_module_count);
    *module = h;
    if (g_module_count < MODULE_TABLE_SIZE) {
        g_module_table[g_module_count].key = h;
        g_module_table[g_module_count].valid = 1;
        g_module_count++;
    }
    return 0;
}

CUresult cuModuleUnload(CUmodule hmod) {
    (void)hmod;
    return 0;
}

CUresult cuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name) {
    (void)hmod;
    ensure_init();
    if (!hfunc || !name) return 1;

    /*
     * Allocate a unique pointer for this function handle.
     * We use a simple counter-based scheme: each call gets a new address.
     * Since we only need the mapping CUfunction -> name, we create a
     * sentinel pointer by incrementing a counter and store the mapping.
     */
    static intptr_t func_counter = 0x10000;
    func_counter++;
    CUfunction func = (CUfunction)(intptr_t)func_counter;

    func_table_put(func, name);
    *hfunc = func;

    EMU_LOG_DEBUG("cuModuleGetFunction: %s -> %p\n", name, (void *)func);
    return 0;
}

/* ========================================================================
 * Linker API (JIT compilation support used by torch)
 * ======================================================================== */

CUresult cuLinkCreate_v2(unsigned int numOptions, void *options,
                          void *optionValues, CUlinkState *stateOut) {
    (void)numOptions;
    (void)options;
    (void)optionValues;
    ensure_init();
    if (!stateOut) return 1;
    /* Return a sentinel */
    static intptr_t link_counter = 0x50000;
    link_counter++;
    *stateOut = (CUlinkState)(intptr_t)link_counter;
    return 0;
}

CUresult cuLinkAddData_v2(CUlinkState state, unsigned int type, void *data,
                           size_t size, const char *name, unsigned int numOptions,
                           void *options, void *optionValues) {
    (void)state;
    (void)type;
    (void)data;
    (void)size;
    (void)name;
    (void)numOptions;
    (void)options;
    (void)optionValues;
    return 0;
}

CUresult cuLinkAddFile_v2(CUlinkState state, unsigned int type, const char *path,
                           unsigned int numOptions, void *options,
                           void *optionValues) {
    (void)state;
    (void)type;
    (void)path;
    (void)numOptions;
    (void)options;
    (void)optionValues;
    return 0;
}

CUresult cuLinkComplete(CUlinkState state, void **cubinOut, size_t *sizeOut) {
    (void)state;
    /* Return a minimal valid cubin — just enough for cuModuleLoadData to succeed */
    static char fake_cubin[16] = {0};
    if (cubinOut) *cubinOut = fake_cubin;
    if (sizeOut)  *sizeOut = sizeof(fake_cubin);
    return 0;
}

CUresult cuLinkDestroy(CUlinkState state) {
    (void)state;
    return 0;
}

/* ========================================================================
 * Kernel launch — THE critical function
 * ======================================================================== */

CUresult cuLaunchKernel(CUfunction f, unsigned int gridDimX,
                        unsigned int gridDimY, unsigned int gridDimZ,
                        unsigned int blockDimX, unsigned int blockDimY,
                        unsigned int blockDimZ,
                        unsigned int sharedMemBytes, CUstream hStream,
                        void **kernelParams, void **extra) {
    (void)sharedMemBytes;
    (void)kernelParams;
    (void)extra;
    ensure_init();

    const char *kernel_name = func_table_get(f);
    int sid = stream_to_id(hStream);

    trace_write_kernel(kernel_name, 0, sid,
                       (int)gridDimX, (int)gridDimY, (int)gridDimZ,
                       (int)blockDimX, (int)blockDimY, (int)blockDimZ);

    EMU_LOG_DEBUG("cuLaunchKernel: %s grid=%u/%u/%u block=%u/%u/%u stream=%d\n",
                  kernel_name, gridDimX, gridDimY, gridDimZ,
                  blockDimX, blockDimY, blockDimZ, sid);
    return 0;
}

CUresult cuLaunchCooperativeKernel(CUfunction f, unsigned int gridDimX,
                                    unsigned int gridDimY, unsigned int gridDimZ,
                                    unsigned int blockDimX, unsigned int blockDimY,
                                    unsigned int blockDimZ,
                                    unsigned int sharedMemBytes,
                                    CUstream hStream, void **kernelParams) {
    return cuLaunchKernel(f, gridDimX, gridDimY, gridDimZ,
                          blockDimX, blockDimY, blockDimZ,
                          sharedMemBytes, hStream, kernelParams, NULL);
}

CUresult cuLaunchHostFunc(CUstream hStream, void *fn, void *userData) {
    (void)hStream;
    (void)fn;
    (void)userData;
    return 0;
}

/* ========================================================================
 * Error / version queries
 * ======================================================================== */

CUresult cuGetErrorString(CUresult error, const char **pStr) {
    if (!pStr) return 1;
    static const char *success = "no error";
    static const char *unknown = "unknown error";
    if (error == 0) *pStr = success;
    else            *pStr = unknown;
    return 0;
}

CUresult cuGetErrorName(CUresult error, const char **pStr) {
    if (!pStr) return 1;
    static const char *success = "CUDA_SUCCESS";
    static const char *unknown = "CUDA_ERROR_UNKNOWN";
    if (error == 0) *pStr = success;
    else            *pStr = unknown;
    return 0;
}

CUresult cuDriverGetVersion(int *driverVersion) {
    if (driverVersion) *driverVersion = 12060;  /* CUDA 12.6 */
    return 0;
}

/* ========================================================================
 * Function attributes
 * ======================================================================== */

CUresult cuFuncSetAttribute(CUfunction hfunc, int attrib, int value) {
    (void)hfunc;
    (void)attrib;
    (void)value;
    return 0;
}

CUresult cuFuncGetAttribute(int *pi, int attrib, CUfunction hfunc) {
    (void)hfunc;
    if (!pi) return 1;
    switch (attrib) {
        case CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: *pi = 1024; break;
        case CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES:     *pi = 0;    break;
        case CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES:      *pi = 0;    break;
        case CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES:      *pi = 0;    break;
        case CU_FUNC_ATTRIBUTE_NUM_REGS:              *pi = 32;   break;
        case CU_FUNC_ATTRIBUTE_PTX_VERSION:           *pi = 80;   break;
        case CU_FUNC_ATTRIBUTE_BINARY_VERSION:         *pi = 80;   break;
        default:                                      *pi = 0;    break;
    }
    return 0;
}

CUresult cuOccupancyMaxActiveBlocksPerMultiprocessor(int *numBlocks,
                                                      CUfunction func,
                                                      int blockSize,
                                                      size_t dynamicSMemSize) {
    (void)func;
    (void)dynamicSMemSize;
    if (numBlocks) {
        /* Simple model: SM can hold 2048 threads, each block has blockSize threads */
        if (blockSize <= 0) *numBlocks = 0;
        else *numBlocks = 2048 / blockSize;
        if (*numBlocks > 32) *numBlocks = 32;  /* max resident blocks per SM */
    }
    return 0;
}

/* ========================================================================
 * Event management
 * ======================================================================== */

CUresult cuEventCreate(CUevent *phEvent, unsigned int Flags) {
    (void)Flags;
    ensure_init();
    if (!phEvent) return 1;
    static intptr_t event_counter = 0x80000;
    event_counter++;
    CUevent ev = (CUevent)(intptr_t)event_counter;
    *phEvent = ev;
    if (g_event_count < MAX_EVENTS) {
        g_events[g_event_count].handle = ev;
        g_events[g_event_count].valid = 1;
        g_events[g_event_count].stream_id = 0;
        g_event_count++;
    }
    return 0;
}

CUresult cuEventRecord(CUevent hEvent, CUstream hStream) {
    (void)hEvent;
    (void)hStream;
    return 0;
}

CUresult cuEventSynchronize(CUevent hEvent) {
    (void)hEvent;
    return 0;
}

CUresult cuEventDestroy(CUevent hEvent) {
    (void)hEvent;
    return 0;
}

/* ========================================================================
 * Primary context management — _v2 versions + cuDevicePrimaryCtxGetState
 * ======================================================================== */

CUresult cuDevicePrimaryCtxGetState(CUdevice dev, unsigned int *flags,
                                     int *active) {
    (void)dev;
    /* Return: context not active, flags = SCHED_AUTO */
    if (flags) *flags = CU_CTX_SCHED_AUTO;
    if (active) *active = 0;
    return 0;
}

CUresult cuDevicePrimaryCtxSetFlags(CUdevice dev, unsigned int flags) {
    (void)dev;
    (void)flags;
    return 0;
}

CUresult cuDevicePrimaryCtxSetFlags_v2(CUdevice dev, unsigned int flags) {
    return cuDevicePrimaryCtxSetFlags(dev, flags);
}

CUresult cuDevicePrimaryCtxRelease_v2(CUdevice dev) {
    return cuDevicePrimaryCtxRelease(dev);
}

CUresult cuDevicePrimaryCtxReset_v2(CUdevice dev) {
    return cuDevicePrimaryCtxReset(dev);
}

/* ========================================================================
 * Context management — flags, limits, config, version, priority
 * ======================================================================== */

CUresult cuCtxGetFlags(unsigned int *flags) {
    if (flags) *flags = CU_CTX_SCHED_AUTO;
    return 0;
}

CUresult cuCtxSetFlags(unsigned int flags) {
    (void)flags;
    return 0;
}

CUresult cuCtxGetApiVersion(CUcontext ctx, unsigned int *version) {
    (void)ctx;
    if (version) *version = 12060;
    return 0;
}

CUresult cuCtxGetStreamPriorityRange(int *leastPriority,
                                      int *greatestPriority) {
    if (leastPriority)   *leastPriority   = 0;
    if (greatestPriority) *greatestPriority = 0;
    return 0;
}

CUresult cuCtxSetLimit(int limit, size_t value) {
    (void)limit;
    (void)value;
    return 0;
}

CUresult cuCtxGetLimit(size_t *value, int limit) {
    (void)limit;
    if (value) *value = (size_t)1 << 20; /* 1 MB default */
    return 0;
}

CUresult cuCtxGetCacheConfig(int *config) {
    if (config) *config = 0; /* CU_FUNC_CACHE_PREFER_NONE */
    return 0;
}

CUresult cuCtxSetCacheConfig(int config) {
    (void)config;
    return 0;
}

CUresult cuCtxGetSharedMemConfig(int *config) {
    if (config) *config = 0; /* CU_SHARED_MEM_CONFIG_DEFAULT_BANK_SIZE */
    return 0;
}

CUresult cuCtxSetSharedMemConfig(int config) {
    (void)config;
    return 0;
}

CUresult cuCtxResetPersistingL2Cache(void) {
    return 0;
}

CUresult cuCtxGetId(CUcontext ctx, unsigned long long *ctxId) {
    (void)ctx;
    if (ctxId) *ctxId = 1;
    return 0;
}

CUresult cuCtxGetExecAffinity(void *pExecAffinity, int type) {
    (void)pExecAffinity;
    (void)type;
    return 0;
}

CUresult cuCtxAttach(CUcontext *pctx, unsigned int flags) {
    (void)flags;
    if (pctx) *pctx = g_current_ctx;
    return 0;
}

CUresult cuCtxDetach(CUcontext ctx) {
    (void)ctx;
    return 0;
}

/* ========================================================================
 * Device — properties, peer access, UUID, PCI
 * ======================================================================== */

CUresult cuDeviceGetProperties(void *prop, CUdevice dev) {
    (void)prop;
    (void)dev;
    return 0;
}

CUresult cuDeviceComputeCapability(int *major, int *minor, CUdevice dev) {
    (void)dev;
    if (major) *major = 8;
    if (minor) *minor = 0;
    return 0;
}

CUresult cuDeviceGetUuid(void *uuid, CUdevice dev) {
    (void)uuid;
    (void)dev;
    return 0;
}

CUresult cuDeviceGetUuid_v2(void *uuid, CUdevice dev) {
    return cuDeviceGetUuid(uuid, dev);
}

CUresult cuDeviceGetLuid(void *luid, unsigned int *luidDeviceNodeMask,
                          unsigned int flags) {
    (void)luid;
    (void)luidDeviceNodeMask;
    (void)flags;
    return 0;
}

CUresult cuDeviceGetByPCIBusId(CUdevice *dev, const char *pciBusId) {
    (void)pciBusId;
    if (dev) *dev = 0;
    return 0;
}

CUresult cuDeviceGetPCIBusId(char *pciBusId, int len, CUdevice dev) {
    (void)dev;
    if (pciBusId && len > 0) {
        strncpy(pciBusId, "0000:41:00.0", len);
        pciBusId[len - 1] = '\0';
    }
    return 0;
}

CUresult cuDeviceCanAccessPeer(int *canAccessPeer, CUdevice dev,
                                CUdevice peerDev) {
    (void)dev;
    (void)peerDev;
    if (canAccessPeer) *canAccessPeer = 1; /* full NVLink mesh */
    return 0;
}

CUresult cuCtxEnablePeerAccess(CUcontext peerContext, unsigned int Flags) {
    (void)peerContext;
    (void)Flags;
    return 0;
}

CUresult cuCtxDisablePeerAccess(CUcontext peerContext) {
    (void)peerContext;
    return 0;
}

CUresult cuDeviceGetP2PAttribute(int *value, int attrib, CUdevice srcDev,
                                  CUdevice dstDev) {
    (void)attrib;
    (void)srcDev;
    (void)dstDev;
    if (value) *value = 1; /* most P2P attributes enabled */
    return 0;
}

CUresult cuDeviceGetDefaultMemPool(void *pool_out, CUdevice dev) {
    (void)dev;
    /* Return a sentinel pool handle */
    static intptr_t default_pool = 0xA00000;
    if (pool_out) *(void**)pool_out = (void*)default_pool;
    return 0;
}

CUresult cuDeviceSetMemPool(CUdevice dev, void *pool) {
    (void)dev;
    (void)pool;
    return 0;
}

CUresult cuDeviceGetMemPool(void *pool_out, CUdevice dev) {
    return cuDeviceGetDefaultMemPool(pool_out, dev);
}

CUresult cuDeviceGetExecAffinitySupport(int *pi, int attrib, CUdevice dev) {
    (void)attrib;
    (void)dev;
    if (pi) *pi = 0;
    return 0;
}

/* ========================================================================
 * Stream management — extended API
 * ======================================================================== */

CUresult cuStreamWaitEvent(CUstream hStream, CUevent hEvent,
                            unsigned int Flags) {
    (void)hStream;
    (void)hEvent;
    (void)Flags;
    return 0;
}

CUresult cuStreamGetPriority(CUstream hStream, int *priority) {
    (void)hStream;
    if (priority) *priority = 0;
    return 0;
}

CUresult cuStreamGetFlags(CUstream hStream, unsigned int *flags) {
    (void)hStream;
    if (flags) *flags = 0; /* CU_STREAM_FLAG_DEFAULT */
    return 0;
}

CUresult cuStreamGetId(CUstream hStream, unsigned long long *streamId) {
    (void)hStream;
    if (streamId) *streamId = stream_to_id(hStream);
    return 0;
}

CUresult cuStreamGetCtx(CUstream hStream, CUcontext *pctx) {
    (void)hStream;
    if (pctx) *pctx = g_current_ctx;
    return 0;
}

CUresult cuStreamQuery(CUstream hStream) {
    (void)hStream;
    return 0; /* CUDA_SUCCESS = all operations complete */
}

CUresult cuStreamDestroy_v2(CUstream hStream) {
    return cuStreamDestroy(hStream);
}

CUresult cuStreamAddCallback(CUstream hStream, void *callback,
                              void *userData, unsigned int flags) {
    (void)hStream;
    (void)callback;
    (void)userData;
    (void)flags;
    return 0;
}

CUresult cuStreamAttachMemAsync(CUstream hStream, CUdeviceptr dptr,
                                 size_t length, unsigned int flags) {
    (void)hStream;
    (void)dptr;
    (void)length;
    (void)flags;
    return 0;
}

CUresult cuStreamCopyAttributes(CUstream dstStream, CUstream srcStream) {
    (void)dstStream;
    (void)srcStream;
    return 0;
}

CUresult cuStreamGetAttribute(CUstream hStream, int attr, void *valueOut) {
    (void)hStream;
    (void)attr;
    (void)valueOut;
    return 0;
}

CUresult cuStreamSetAttribute(CUstream hStream, int attr, void *value) {
    (void)hStream;
    (void)attr;
    (void)value;
    return 0;
}

/* ========================================================================
 * Event management — extended API
 * ======================================================================== */

CUresult cuEventRecordWithFlags(CUevent hEvent, CUstream hStream,
                                 unsigned int flags) {
    (void)hEvent;
    (void)hStream;
    (void)flags;
    return 0;
}

CUresult cuEventDestroy_v2(CUevent hEvent) {
    return cuEventDestroy(hEvent);
}

CUresult cuEventQuery(CUevent hEvent) {
    (void)hEvent;
    return 0; /* CUDA_SUCCESS = event completed */
}

CUresult cuEventElapsedTime(float *pMilliseconds, CUevent hStart,
                             CUevent hEnd) {
    (void)hStart;
    (void)hEnd;
    if (pMilliseconds) *pMilliseconds = 0.001f;
    return 0;
}

CUresult cuEventCreateWithFlags(CUevent *phEvent, unsigned int Flags) {
    return cuEventCreate(phEvent, Flags);
}

/* ========================================================================
 * Virtual memory API — torch driver_api.h REQUIRED symbols
 * ======================================================================== */

CUresult cuMemAddressReserve(CUdeviceptr *ptr, size_t size,
                              size_t alignment, CUdeviceptr addr,
                              unsigned int flags) {
    (void)alignment;
    (void)addr;
    (void)flags;
    ensure_init();
    if (!ptr) return 1;
    alloc_type_t type = getenv("CUDA_EMULATOR_ACCESSIBLE_ALLOC") ? ALLOC_REAL : ALLOC_VIRTUAL;
    void *p = memory_manager_alloc(size, 0, type);
    if (!p) return 2;
    *ptr = (CUdeviceptr)p;
    return 0;
}

CUresult cuMemAddressFree(CUdeviceptr ptr, size_t size) {
    (void)size;
    if (ptr) memory_manager_free((void *)ptr);
    return 0;
}

CUresult cuMemCreate(void *handle, size_t size, const void *prop,
                     unsigned long long flags) {
    (void)size;
    (void)prop;
    (void)flags;
    ensure_init();
    static intptr_t mem_handle_counter = 0x90000;
    mem_handle_counter++;
    if (handle) *(void **)handle = (void *)(intptr_t)mem_handle_counter;
    return 0;
}

CUresult cuMemRelease(void *handle) {
    (void)handle;
    return 0;
}

CUresult cuMemMap(CUdeviceptr ptr, size_t size, size_t offset,
                  void *handle, unsigned long long flags) {
    (void)ptr;
    (void)size;
    (void)offset;
    (void)handle;
    (void)flags;
    return 0;
}

CUresult cuMemUnmap(CUdeviceptr ptr, size_t size) {
    (void)ptr;
    (void)size;
    return 0;
}

CUresult cuMemSetAccess(CUdeviceptr ptr, size_t size, const void *desc,
                        size_t count) {
    (void)ptr;
    (void)size;
    (void)desc;
    (void)count;
    return 0;
}

CUresult cuMemGetAccess(unsigned int *access, const void *location,
                        CUdeviceptr ptr) {
    (void)location;
    (void)ptr;
    if (access) *access = 3; /* READWRITE */
    return 0;
}

CUresult cuMemGetAllocationGranularity(size_t *granularity,
                                       const void *prop, int type) {
    (void)prop;
    (void)type;
    if (granularity) *granularity = 2097152; /* 2 MB like real GPU */
    return 0;
}

CUresult cuMemExportToShareableHandle(void *shareableHandleOut,
                                      void *handle, int handleType,
                                      unsigned long long flags) {
    (void)handle;
    (void)handleType;
    (void)flags;
    if (shareableHandleOut) *(intptr_t *)shareableHandleOut = 0xDEAD;
    return 0;
}

CUresult cuMemImportFromShareableHandle(void *handleOut,
                                         void *shareableHandle,
                                         int handleType,
                                         unsigned long long flags) {
    (void)shareableHandle;
    (void)handleType;
    (void)flags;
    ensure_init();
    static intptr_t import_counter = 0x91000;
    import_counter++;
    if (handleOut) *(void **)handleOut = (void *)(intptr_t)import_counter;
    return 0;
}

CUresult cuMemGetAllocationPropertiesFromHandle(void *prop, void *handle) {
    (void)prop;
    (void)handle;
    return 0;
}

CUresult cuMemRetainAllocationHandle(void *handle, void *allocPtr) {
    (void)allocPtr;
    ensure_init();
    static intptr_t retain_counter = 0x92000;
    retain_counter++;
    if (handle) *(void **)handle = (void *)(intptr_t)retain_counter;
    return 0;
}

CUresult cuMemGetHandleForAddressRange(void *shareableHandleOut,
                                       CUdeviceptr ptr, size_t size,
                                       int handleType,
                                       unsigned long long flags) {
    (void)ptr;
    (void)size;
    (void)handleType;
    (void)flags;
    if (shareableHandleOut) *(intptr_t *)shareableHandleOut = 0xBEEF;
    return 0;
}

/* ========================================================================
 * Async memory management — pools, async alloc/free
 * ======================================================================== */

CUresult cuMemAllocAsync(CUdeviceptr *dptr, size_t bytesize, CUstream hStream) {
    (void)hStream;
    return cuMemAlloc_v2(dptr, bytesize);
}

CUresult cuMemFreeAsync(CUdeviceptr dptr, CUstream hStream) {
    (void)hStream;
    return cuMemFree_v2(dptr);
}

CUresult cuMemPoolCreate(void *pool, const void *prop) {
    (void)prop;
    ensure_init();
    static intptr_t pool_counter = 0xA10000;
    pool_counter++;
    if (pool) *(void **)pool = (void *)(intptr_t)pool_counter;
    return 0;
}

CUresult cuMemPoolDestroy(void *pool) {
    (void)pool;
    return 0;
}

CUresult cuMemPoolTrimTo(void *pool, size_t minBytesToKeep) {
    (void)pool;
    (void)minBytesToKeep;
    return 0;
}

CUresult cuMemPoolSetAttribute(void *pool, int attr, void *value) {
    (void)pool;
    (void)attr;
    (void)value;
    return 0;
}

CUresult cuMemPoolGetAttribute(void *pool, int attr, void *value) {
    (void)pool;
    (void)attr;
    if (value) *(int *)value = 0;
    return 0;
}

CUresult cuMemPoolSetAccess(void *pool, const void *desc, size_t count) {
    (void)pool;
    (void)desc;
    (void)count;
    return 0;
}

CUresult cuMemPoolGetAccess(int *access, void *pool, const void *location) {
    (void)pool;
    (void)location;
    if (access) *access = 3; /* CU_MEM_ACCESS_FLAGS_PROT_RW */
    return 0;
}

CUresult cuMemAllocFromPoolAsync(CUdeviceptr *dptr, size_t bytesize,
                                  void *pool, CUstream hStream) {
    (void)pool;
    return cuMemAllocAsync(dptr, bytesize, hStream);
}

CUresult cuMemPoolExportToShareableHandle(void *shareableHandleOut,
                                          void *pool, int handleType,
                                          unsigned long long flags) {
    (void)pool;
    (void)handleType;
    (void)flags;
    if (shareableHandleOut) *(intptr_t *)shareableHandleOut = 0xCAFE;
    return 0;
}

CUresult cuMemPoolImportFromShareableHandle(void *poolOut,
                                            void *shareableHandle,
                                            int handleType,
                                            unsigned long long flags) {
    (void)shareableHandle;
    (void)handleType;
    (void)flags;
    return cuMemPoolCreate(poolOut, NULL);
}

CUresult cuMemPoolExportPointer(void *shareablePointerOut, CUdeviceptr ptr) {
    (void)ptr;
    if (shareablePointerOut) *(intptr_t *)shareablePointerOut = 0xFACE;
    return 0;
}

CUresult cuMemPoolImportPointer(CUdeviceptr *ptrOut, void *pool,
                                void *shareablePointer) {
    (void)pool;
    (void)shareablePointer;
    /* Just allocate something */
    return cuMemAlloc_v2(ptrOut, 4096);
}

/* ========================================================================
 * Host memory management
 * ======================================================================== */

CUresult cuMemAllocHost_v2(void **pp, size_t bytesize) {
    ensure_init();
    if (!pp) return 1;
    *pp = malloc(bytesize);
    if (!*pp) return 2;
    return 0;
}

CUresult cuMemFreeHost(void *p) {
    if (p) free(p);
    return 0;
}

CUresult cuMemHostAlloc(void **pp, size_t bytesize, unsigned int Flags) {
    (void)Flags;
    ensure_init();
    if (!pp) return 1;
    *pp = malloc(bytesize);
    if (!*pp) return 2;
    return 0;
}

CUresult cuMemHostGetFlags(unsigned int *pFlags, void *p) {
    (void)p;
    if (pFlags) *pFlags = CU_MEM_ATTACH_GLOBAL;
    return 0;
}

CUresult cuMemHostRegister_v2(void *p, size_t bytesize, unsigned int Flags) {
    (void)p;
    (void)bytesize;
    (void)Flags;
    return 0;
}

/* ========================================================================
 * Memory copy — extended variants
 * ======================================================================== */

CUresult cuMemcpy(CUdeviceptr dst, CUdeviceptr src, size_t ByteCount) {
    return cuMemcpyDtoD_v2(dst, src, ByteCount);
}

CUresult cuMemcpyAsync(CUdeviceptr dst, CUdeviceptr src, size_t ByteCount,
                        CUstream hStream) {
    (void)hStream;
    return cuMemcpyDtoD_v2(dst, src, ByteCount);
}

CUresult cuMemcpyPeer(CUdeviceptr dstDevice, CUcontext dstContext,
                       CUdeviceptr srcDevice, CUcontext srcContext,
                       size_t ByteCount) {
    (void)dstContext;
    (void)srcContext;
    return cuMemcpyDtoD_v2(dstDevice, srcDevice, ByteCount);
}

CUresult cuMemcpyPeerAsync(CUdeviceptr dstDevice, CUcontext dstContext,
                            CUdeviceptr srcDevice, CUcontext srcContext,
                            size_t ByteCount, CUstream hStream) {
    (void)dstContext;
    (void)srcContext;
    (void)hStream;
    return cuMemcpyDtoD_v2(dstDevice, srcDevice, ByteCount);
}

CUresult cuMemcpy2D_v2(const void *pCopy) {
    (void)pCopy;
    return 0;
}

CUresult cuMemcpy2DUnaligned_v2(const void *pCopy) {
    (void)pCopy;
    return 0;
}

CUresult cuMemcpy3D_v2(const void *pCopy) {
    (void)pCopy;
    return 0;
}

CUresult cuMemcpy2DAsync_v2(const void *pCopy, CUstream hStream) {
    (void)pCopy;
    (void)hStream;
    return 0;
}

CUresult cuMemcpy3DAsync_v2(const void *pCopy, CUstream hStream) {
    (void)pCopy;
    (void)hStream;
    return 0;
}

CUresult cuMemcpyDtoDAsync_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice,
                               size_t ByteCount, CUstream hStream) {
    (void)hStream;
    return cuMemcpyDtoD_v2(dstDevice, srcDevice, ByteCount);
}

/* ========================================================================
 * Memory set — _v2 and async variants
 * ======================================================================== */

CUresult cuMemsetD8_v2(CUdeviceptr dstDevice, unsigned char uc,
                        size_t Start, size_t Len) {
    if (Len == 0 || !dstDevice) return 0;
    alloc_record_t *rec = memory_manager_lookup((void*)dstDevice);
    if (rec && rec->type == ALLOC_VIRTUAL) {
        memory_manager_make_accessible((void*)dstDevice);
    }
    memset((unsigned char*)dstDevice + Start, uc, Len);
    return 0;
}

CUresult cuMemsetD16_v2(CUdeviceptr dstDevice, unsigned short us,
                         size_t Start, size_t Len) {
    if (Len == 0 || !dstDevice) return 0;
    alloc_record_t *rec = memory_manager_lookup((void*)dstDevice);
    if (rec && rec->type == ALLOC_VIRTUAL) {
        memory_manager_make_accessible((void*)dstDevice);
    }
    for (size_t i = 0; i < Len; i++) {
        ((unsigned short*)((unsigned char*)dstDevice + Start))[i] = us;
    }
    return 0;
}

CUresult cuMemsetD32_v2(CUdeviceptr dstDevice, unsigned int ui,
                         size_t Start, size_t Len) {
    if (Len == 0 || !dstDevice) return 0;
    alloc_record_t *rec = memory_manager_lookup((void*)dstDevice);
    if (rec && rec->type == ALLOC_VIRTUAL) {
        memory_manager_make_accessible((void*)dstDevice);
    }
    for (size_t i = 0; i < Len; i++) {
        ((unsigned int*)((unsigned char*)dstDevice + Start))[i] = ui;
    }
    return 0;
}

CUresult cuMemsetD2D8_v2(CUdeviceptr dstDevice, size_t dstPitch,
                          unsigned char uc, size_t Width, size_t Height) {
    if (!dstDevice || Width == 0 || Height == 0) return 0;
    alloc_record_t *rec = memory_manager_lookup((void*)dstDevice);
    if (rec && rec->type == ALLOC_VIRTUAL) {
        memory_manager_make_accessible((void*)dstDevice);
    }
    for (size_t y = 0; y < Height; y++) {
        memset((unsigned char*)dstDevice + y * dstPitch, uc, Width);
    }
    return 0;
}

CUresult cuMemsetD2D16_v2(CUdeviceptr dstDevice, size_t dstPitch,
                           unsigned short us, size_t Width, size_t Height) {
    if (!dstDevice || Width == 0 || Height == 0) return 0;
    alloc_record_t *rec = memory_manager_lookup((void*)dstDevice);
    if (rec && rec->type == ALLOC_VIRTUAL) {
        memory_manager_make_accessible((void*)dstDevice);
    }
    for (size_t y = 0; y < Height; y++) {
        unsigned short *row = (unsigned short*)((unsigned char*)dstDevice + y * dstPitch);
        for (size_t x = 0; x < Width / 2; x++) row[x] = us;
    }
    return 0;
}

CUresult cuMemsetD2D32_v2(CUdeviceptr dstDevice, size_t dstPitch,
                           unsigned int ui, size_t Width, size_t Height) {
    if (!dstDevice || Width == 0 || Height == 0) return 0;
    alloc_record_t *rec = memory_manager_lookup((void*)dstDevice);
    if (rec && rec->type == ALLOC_VIRTUAL) {
        memory_manager_make_accessible((void*)dstDevice);
    }
    for (size_t y = 0; y < Height; y++) {
        unsigned int *row = (unsigned int*)((unsigned char*)dstDevice + y * dstPitch);
        for (size_t x = 0; x < Width / 4; x++) row[x] = ui;
    }
    return 0;
}

CUresult cuMemsetD8Async(CUdeviceptr dstDevice, unsigned char uc,
                          size_t Start, size_t Len, CUstream hStream) {
    (void)hStream;
    return cuMemsetD8_v2(dstDevice, uc, Start, Len);
}

CUresult cuMemsetD16Async(CUdeviceptr dstDevice, unsigned short us,
                           size_t Start, size_t Len, CUstream hStream) {
    (void)hStream;
    return cuMemsetD16_v2(dstDevice, us, Start, Len);
}

CUresult cuMemsetD32Async(CUdeviceptr dstDevice, unsigned int ui,
                          size_t Start, size_t Len, CUstream hStream) {
    (void)hStream;
    return cuMemsetD32_v2(dstDevice, ui, Start, Len);
}

CUresult cuMemsetD2D8Async(CUdeviceptr dstDevice, size_t dstPitch,
                            unsigned char uc, size_t Width, size_t Height,
                            CUstream hStream) {
    (void)hStream;
    return cuMemsetD2D8_v2(dstDevice, dstPitch, uc, Width, Height);
}

CUresult cuMemsetD2D16Async(CUdeviceptr dstDevice, size_t dstPitch,
                             unsigned short us, size_t Width, size_t Height,
                             CUstream hStream) {
    (void)hStream;
    return cuMemsetD2D16_v2(dstDevice, dstPitch, us, Width, Height);
}

CUresult cuMemsetD2D32Async(CUdeviceptr dstDevice, size_t dstPitch,
                             unsigned int ui, size_t Width, size_t Height,
                             CUstream hStream) {
    (void)hStream;
    return cuMemsetD2D32_v2(dstDevice, dstPitch, ui, Width, Height);
}

/* ========================================================================
 * Memory allocation — pitch, address range
 * ======================================================================== */

CUresult cuMemAllocPitch_v2(CUdeviceptr *dptr, size_t *pPitch,
                             size_t WidthInBytes, size_t Height,
                             unsigned int ElementSizeBytes) {
    (void)pPitch;
    (void)WidthInBytes;
    (void)Height;
    (void)ElementSizeBytes;
    ensure_init();
    if (!dptr) return 1;
    size_t sz = WidthInBytes * Height + 256;
    void *ptr = memory_manager_alloc(sz, 0, ALLOC_VIRTUAL);
    if (!ptr) return 2;
    *dptr = (CUdeviceptr)ptr;
    if (pPitch) *pPitch = WidthInBytes + 256;
    return 0;
}

CUresult cuMemGetAddressRange_v2(CUdeviceptr *pBase, size_t *pSize,
                                 CUdeviceptr dptr) {
    (void)dptr;
    if (pBase) *pBase = 0;
    if (pSize) *pSize = 0;
    return 0;
}

/* ========================================================================
 * Pointer attribute queries
 * ======================================================================== */

CUresult cuPointerGetAttribute(void *data, int attribute,
                               CUdeviceptr ptr) {
    (void)ptr;
    if (!data) return 1;
    switch (attribute) {
        case 1:  /* CU_POINTER_ATTRIBUTE_CONTEXT */
            *(CUcontext *)data = g_current_ctx;
            break;
        case 2:  /* CU_POINTER_ATTRIBUTE_MEMORY_TYPE */
            *(int *)data = 1; /* CU_MEMORYTYPE_DEVICE */
            break;
        case 3:  /* CU_POINTER_ATTRIBUTE_DEVICE_POINTER */
            *(CUdeviceptr *)data = ptr;
            break;
        case 4:  /* CU_POINTER_ATTRIBUTE_HOST_POINTER */
            *(void **)data = NULL;
            break;
        case 5:  /* CU_POINTER_ATTRIBUTE_IS_MANAGED */
            *(int *)data = 0;
            break;
        default:
            *(int *)data = 0;
            break;
    }
    return 0;
}

CUresult cuPointerGetAttributes(unsigned int numAttributes,
                                 void **data, int *attributes,
                                 CUdeviceptr ptr) {
    (void)ptr;
    if (!data || !attributes) return 1;
    for (unsigned int i = 0; i < numAttributes; i++) {
        cuPointerGetAttribute(data[i], attributes[i], ptr);
    }
    return 0;
}

CUresult cuPointerSetAttribute(const void *data, int attribute,
                               CUdeviceptr ptr) {
    (void)data;
    (void)attribute;
    (void)ptr;
    return 0;
}

CUresult cuMemGetAttribute(int attrib, void *data) {
    (void)attrib;
    if (data) *(int *)data = 0;
    return 0;
}

CUresult cuMemGetAttribute_v2(int attrib, void *data) {
    return cuMemGetAttribute(attrib, data);
}

/* ========================================================================
 * Module loading — globals
 * ======================================================================== */

CUresult cuModuleGetGlobal_v2(CUdeviceptr *dptr, size_t *bytes,
                               CUmodule hmod, const char *name) {
    (void)hmod;
    (void)name;
    if (dptr) *dptr = 0;
    if (bytes) *bytes = 0;
    return 1; /* not found — most globals don't exist in our stubs */
}

CUresult cuModuleGetLoadingMode(unsigned int *mode) {
    if (mode) *mode = 0; /* CU_MODULE_LOADING_MODE_EAGER */
    return 0;
}

/* ========================================================================
 * IPC — inter-process communication
 * ======================================================================== */

CUresult cuIpcGetEventHandle(void *pHandle, CUevent event) {
    (void)event;
    if (pHandle) memset(pHandle, 0, 64);
    return 0;
}

CUresult cuIpcOpenEventHandle(CUevent *phEvent, const void *handle) {
    (void)handle;
    return cuEventCreate(phEvent, 0);
}

CUresult cuIpcGetMemHandle(void *pHandle, CUdeviceptr dptr) {
    (void)dptr;
    if (pHandle) memset(pHandle, 0, 64);
    return 0;
}

CUresult cuIpcOpenMemHandle_v2(CUdeviceptr *pdptr, const void *handle,
                                unsigned int Flags) {
    (void)handle;
    (void)Flags;
    ensure_init();
    if (!pdptr) return 1;
    void *p = memory_manager_alloc(4096, 0, ALLOC_VIRTUAL);
    if (!p) return 2;
    *pdptr = (CUdeviceptr)p;
    return 0;
}

CUresult cuIpcCloseMemHandle(CUdeviceptr dptr) {
    if (dptr) memory_manager_free((void *)dptr);
    return 0;
}

/* ========================================================================
 * cuGetProcAddress — critical for modern CUDA runtime symbol resolution
 *
 * When libcudart.so calls cuGetProcAddress for symbols we don't have
 * (graphs, stream capture, etc.), returning CUDA_ERROR_INVALID_VALUE (1)
 * causes libcudart to set its internal error state, which torch later
 * detects as "invalid argument". Instead, return a generic no-op stub
 * for missing symbols so libcudart doesn't cache an error.
 * ======================================================================== */

/* Generic no-op stub for missing driver symbols.
 * Returns CUDA_SUCCESS (0) so libcudart treats it as "feature available
 * but no-op". The caller's subsequent invocation will also succeed. */
static CUresult cu_generic_stub(void) {
    return 0; /* CUDA_SUCCESS */
}

CUresult cuGetProcAddress(const char *symbol, void **pfn,
                          int cudaVersion, unsigned int flags) {
    (void)cudaVersion;
    (void)flags;
    if (!symbol || !pfn) return 1;
    /* Resolve from our own .so — RTLD_DEFAULT searches all loaded libs */
    void *fn = dlsym(RTLD_DEFAULT, symbol);
    if (!fn) {
        EMU_LOG_DEBUG("cuGetProcAddress: returning generic stub for: %s\n", symbol);
        /* Return generic stub instead of error — prevents libcudart caching
         * CUDA_ERROR_INVALID_VALUE as its internal error state */
        *pfn = (void *)&cu_generic_stub;
        return 0; /* CUDA_SUCCESS */
    }
    *pfn = fn;
    return 0;
}

CUresult cuGetProcAddress_v2(const char *symbol, void **pfn,
                              int cudaVersion, unsigned int flags) {
    return cuGetProcAddress(symbol, pfn, cudaVersion, flags);
}

/* ========================================================================
 * Occupancy — extended API
 * ======================================================================== */

CUresult cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int *numBlocks, CUfunction func, int blockSize,
    size_t dynamicSMemSize, unsigned int flags) {
    (void)flags;
    return cuOccupancyMaxActiveBlocksPerMultiprocessor(
        numBlocks, func, blockSize, dynamicSMemSize);
}

CUresult cuOccupancyMaxPotentialBlockSize(int *minGridSize,
                                           int *blockSize,
                                           CUfunction func,
                                           void *blockSizeToDynamicSMemSize,
                                           size_t dynamicSMemSize,
                                           int blockSizeLimit) {
    (void)func;
    (void)blockSizeToDynamicSMemSize;
    (void)dynamicSMemSize;
    if (minGridSize) *minGridSize = 1;
    if (blockSize)   *blockSize   = (blockSizeLimit > 0 && blockSizeLimit < 1024)
                                    ? blockSizeLimit : 1024;
    return 0;
}

CUresult cuOccupancyMaxPotentialBlockSizeWithFlags(
    int *minGridSize, int *blockSize, CUfunction func,
    void *blockSizeToDynamicSMemSize, size_t dynamicSMemSize,
    int blockSizeLimit, unsigned int flags) {
    (void)flags;
    return cuOccupancyMaxPotentialBlockSize(
        minGridSize, blockSize, func,
        blockSizeToDynamicSMemSize, dynamicSMemSize, blockSizeLimit);
}

/* ========================================================================
 * Function — extended API
 * ======================================================================== */

CUresult cuFuncSetCacheConfig(CUfunction hfunc, int config) {
    (void)hfunc;
    (void)config;
    return 0;
}

CUresult cuFuncSetSharedMemConfig(CUfunction hfunc, int config) {
    (void)hfunc;
    (void)config;
    return 0;
}

CUresult cuFuncGetModule(CUmodule *hmod, CUfunction hfunc) {
    (void)hfunc;
    if (hmod) *hmod = NULL;
    return 0;
}

/* ========================================================================
 * Stream value operations — torch REQUIRED
 * ======================================================================== */

CUresult cuStreamWriteValue32(CUstream hStream, CUdeviceptr ptr,
                               unsigned int value, unsigned int flags) {
    (void)hStream;
    (void)ptr;
    (void)value;
    (void)flags;
    return 0;
}

CUresult cuStreamWaitValue32(CUstream hStream, CUdeviceptr ptr,
                              unsigned int value, unsigned int flags) {
    (void)hStream;
    (void)ptr;
    (void)value;
    (void)flags;
    return 0;
}

/* ========================================================================
 * Profiler
 * ======================================================================== */

CUresult cuProfilerInitialize(const char *configFile,
                               const char *outputFile,
                               int outputMode) {
    (void)configFile;
    (void)outputFile;
    (void)outputMode;
    return 0;
}

CUresult cuProfilerStart(void) {
    return 0;
}

CUresult cuProfilerStop(void) {
    return 0;
}

/* ========================================================================
 * cuMemPrefetchAsync / cuMemAdvise — managed memory hints
 * ======================================================================== */

CUresult cuMemPrefetchAsync(CUdeviceptr devPtr, size_t count,
                             CUdevice dstDevice, CUstream hStream) {
    (void)devPtr;
    (void)count;
    (void)dstDevice;
    (void)hStream;
    return 0;
}

CUresult cuMemAdvise(CUdeviceptr devPtr, size_t count, int advice,
                     CUdevice device) {
    (void)devPtr;
    (void)count;
    (void)advice;
    (void)device;
    return 0;
}

/* ========================================================================
 * Multicast API (NVLS) — torch OPTIONAL
 * ======================================================================== */

CUresult cuMulticastCreate(void *mcHandle, unsigned int numDevices) {
    (void)numDevices;
    ensure_init();
    static intptr_t mc_counter = 0xC00000;
    mc_counter++;
    if (mcHandle) *(void **)mcHandle = (void *)(intptr_t)mc_counter;
    return 0;
}

CUresult cuMulticastAddDevice(void *mcHandle, CUdevice dev) {
    (void)mcHandle;
    (void)dev;
    return 0;
}

CUresult cuMulticastBindMem(void *mcHandle, size_t mcOffset,
                             void *memHandle, size_t memOffset,
                             size_t size, unsigned long long flags) {
    (void)mcHandle;
    (void)mcOffset;
    (void)memHandle;
    (void)memOffset;
    (void)size;
    (void)flags;
    return 0;
}

CUresult cuMulticastUnbind(void *mcHandle, CUdevice dev,
                            size_t mcOffset, size_t size) {
    (void)mcHandle;
    (void)dev;
    (void)mcOffset;
    (void)size;
    return 0;
}

CUresult cuMulticastGetGranularity(size_t *granularity,
                                    const void *prop, int type) {
    (void)prop;
    (void)type;
    if (granularity) *granularity = 2097152;
    return 0;
}

/* ========================================================================
 * Flush / misc
 * ======================================================================== */

CUresult cuFlushGPUDirectRDMAWrites(int scope, int location) {
    (void)scope;
    (void)location;
    return 0;
}

CUresult cuGetExportTable(const void **ppExportTable,
                          const void *pExportTableId) {
    (void)ppExportTable;
    (void)pExportTableId;
    return 1; /* no export table */
}

/* ========================================================================
 * Non-_v2 aliases — libcudart.so calls cuGetProcAddress for the
 * unversioned names (cuCtxCreate, cuMemAlloc, etc.).  Our .so only
 * exports the _v2 versions, so dlsym("cuCtxCreate") fails and our
 * cuGetProcAddress returns a generic stub that doesn't set output
 * parameters.  These aliases map the old names to the _v2 versions
 * so libcudart gets real working implementations.
 * ======================================================================== */

/* Context management — non-_v2 aliases */
CUresult cuCtxCreate(CUcontext *pctx, unsigned int flags, CUdevice dev) {
    return cuCtxCreate_v2(pctx, flags, dev);
}
CUresult cuCtxDestroy(CUcontext ctx) {
    return cuCtxDestroy_v2(ctx);
}
CUresult cuCtxPopCurrent(CUcontext *pctx) {
    return cuCtxPopCurrent_v2(pctx);
}
CUresult cuCtxPushCurrent(CUcontext ctx) {
    return cuCtxPushCurrent_v2(ctx);
}

/* Memory management — non-_v2 aliases */
CUresult cuMemAlloc(CUdeviceptr *dptr, size_t bytesize) {
    return cuMemAlloc_v2(dptr, bytesize);
}
CUresult cuMemFree(CUdeviceptr dptr) {
    return cuMemFree_v2(dptr);
}
CUresult cuMemAllocHost(void **pp, size_t bytesize) {
    return cuMemAllocHost_v2(pp, bytesize);
}
CUresult cuMemHostGetDevicePointer(CUdeviceptr *pdptr, void *p, unsigned int Flags) {
    return cuMemHostGetDevicePointer_v2(pdptr, p, Flags);
}
CUresult cuMemGetAddressRange(CUdeviceptr *pBase, size_t *pSize, CUdeviceptr dptr) {
    return cuMemGetAddressRange_v2(pBase, pSize, dptr);
}
CUresult cuMemGetInfo(size_t *free, size_t *total) {
    return cuMemGetInfo_v2(free, total);
}
CUresult cuMemAllocPitch(CUdeviceptr *dptr, size_t *pPitch,
                          size_t WidthInBytes, size_t Height,
                          unsigned int ElementSizeBytes) {
    return cuMemAllocPitch_v2(dptr, pPitch, WidthInBytes, Height, ElementSizeBytes);
}
/* cuMemHostRegister already defined above (line 401) as non-_v2 */
/* cuMemHostRegister_v2 alias calls the existing one */

/* Memcpy — non-_v2 aliases */
CUresult cuMemcpyHtoD(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount) {
    return cuMemcpyHtoD_v2(dstDevice, srcHost, ByteCount);
}
CUresult cuMemcpyDtoH(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount) {
    return cuMemcpyDtoH_v2(dstHost, srcDevice, ByteCount);
}
CUresult cuMemcpyDtoD(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount) {
    return cuMemcpyDtoD_v2(dstDevice, srcDevice, ByteCount);
}
CUresult cuMemcpyHtoDAsync(CUdeviceptr dstDevice, const void *srcHost,
                             size_t ByteCount, CUstream hStream) {
    return cuMemcpyHtoDAsync_v2(dstDevice, srcHost, ByteCount, hStream);
}
CUresult cuMemcpyDtoHAsync(void *dstHost, CUdeviceptr srcDevice,
                             size_t ByteCount, CUstream hStream) {
    return cuMemcpyDtoHAsync_v2(dstHost, srcDevice, ByteCount, hStream);
}
CUresult cuMemcpyDtoDAsync(CUdeviceptr dstDevice, CUdeviceptr srcDevice,
                            size_t ByteCount, CUstream hStream) {
    return cuMemcpyDtoDAsync_v2(dstDevice, srcDevice, ByteCount, hStream);
}
CUresult cuMemcpy2D(const void *pCopy) {
    return cuMemcpy2D_v2(pCopy);
}
CUresult cuMemcpy2DUnaligned(const void *pCopy) {
    return cuMemcpy2DUnaligned_v2(pCopy);
}
CUresult cuMemcpy3D(const void *pCopy) {
    return cuMemcpy3D_v2(pCopy);
}
CUresult cuMemcpy2DAsync(const void *pCopy, CUstream hStream) {
    return cuMemcpy2DAsync_v2(pCopy, hStream);
}
CUresult cuMemcpy3DAsync(const void *pCopy, CUstream hStream) {
    return cuMemcpy3DAsync_v2(pCopy, hStream);
}

/* Memset — non-_v2 aliases */
CUresult cuMemsetD8(CUdeviceptr dstDevice, unsigned char uc, size_t Start, size_t Len) {
    return cuMemsetD8_v2(dstDevice, uc, Start, Len);
}
CUresult cuMemsetD16(CUdeviceptr dstDevice, unsigned short us, size_t Start, size_t Len) {
    return cuMemsetD16_v2(dstDevice, us, Start, Len);
}
CUresult cuMemsetD32(CUdeviceptr dstDevice, unsigned int ui, size_t Start, size_t Len) {
    return cuMemsetD32_v2(dstDevice, ui, Start, Len);
}
CUresult cuMemsetD2D8(CUdeviceptr dstDevice, size_t dstPitch, unsigned char uc,
                       size_t Width, size_t Height) {
    return cuMemsetD2D8_v2(dstDevice, dstPitch, uc, Width, Height);
}
CUresult cuMemsetD2D16(CUdeviceptr dstDevice, size_t dstPitch, unsigned short us,
                        size_t Width, size_t Height) {
    return cuMemsetD2D16_v2(dstDevice, dstPitch, us, Width, Height);
}
CUresult cuMemsetD2D32(CUdeviceptr dstDevice, size_t dstPitch, unsigned int ui,
                        size_t Width, size_t Height) {
    return cuMemsetD2D32_v2(dstDevice, dstPitch, ui, Width, Height);
}

/* Stream / Event — non-_v2 aliases */
/* cuStreamDestroy already defined above (line 477) as non-_v2 */
/* cuStreamDestroy_v2 alias calls the existing one */
/* cuEventDestroy already defined above (line 768) as non-_v2 */
/* cuEventDestroy_v2 alias calls the existing one */
CUresult cuIpcOpenMemHandle(CUdeviceptr *pdptr, void *handle, unsigned int Flags) {
    return cuIpcOpenMemHandle_v2(pdptr, handle, Flags);
}

/* Module — non-_v2 aliases */
CUresult cuModuleGetGlobal(CUdeviceptr *dptr, size_t *bytes,
                            CUmodule hmod, const char *name) {
    return cuModuleGetGlobal_v2(dptr, bytes, hmod, name);
}

/* Linker — non-_v2 aliases */
CUresult cuLinkCreate(unsigned int numOptions, void *options,
                       void *optionValues, CUlinkState *stateOut) {
    return cuLinkCreate_v2(numOptions, options, optionValues, stateOut);
}
CUresult cuLinkAddData(CUlinkState state, unsigned int type, void *data,
                        size_t size, const char *name, unsigned int numOptions,
                        void *options, void *optionValues) {
    return cuLinkAddData_v2(state, type, data, size, name, numOptions, options, optionValues);
}
CUresult cuLinkAddFile(CUlinkState state, unsigned int type, const char *path,
                        unsigned int numOptions, void *options, void *optionValues) {
    return cuLinkAddFile_v2(state, type, path, numOptions, options, optionValues);
}

/* Module loading from file (not from data) */
CUresult cuModuleLoad(CUmodule *module, const char *fname) {
    (void)fname;
    ensure_init();
    if (!module) return 1;
    void *h = (void *)(intptr_t)(0x3000 + g_module_count);
    *module = h;
    if (g_module_count < MODULE_TABLE_SIZE) {
        g_module_table[g_module_count].key = h;
        g_module_table[g_module_count].valid = 1;
        g_module_count++;
    }
    return 0;
}

/* cuDeviceTotalMem — non-_v2 alias */
CUresult cuDeviceTotalMem(size_t *bytes, CUdevice dev) {
    return cuDeviceTotalMem_v2(bytes, dev);
}

/* ========================================================================
 * cuLaunchKernelEx — newer kernel launch API
 * ======================================================================== */

CUresult cuLaunchKernelEx(void *config, CUfunction f,
                          unsigned int gridDimX, unsigned int gridDimY,
                          unsigned int gridDimZ,
                          unsigned int blockDimX, unsigned int blockDimY,
                          unsigned int blockDimZ,
                          unsigned int sharedMemBytes, CUstream hStream,
                          void **kernelParams, void **extra) {
    (void)config;
    return cuLaunchKernel(f, gridDimX, gridDimY, gridDimZ,
                          blockDimX, blockDimY, blockDimZ,
                          sharedMemBytes, hStream, kernelParams, extra);
}

#pragma GCC visibility pop
