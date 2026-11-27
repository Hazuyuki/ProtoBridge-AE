/*
 * LD_PRELOAD interceptor for CUDA Runtime API calls.
 * Allows SGLang to run in "GPU mode" without a real GPU by faking
 * all cudaRuntime calls with mmap-backed CPU memory and trace logging.
 */

#pragma GCC visibility push(default)

#include "cuda_emulator_internal.h"
#include <time.h>

/* ------------------------------------------------------------------ */
/* CUDA error codes                                                    */
/* ------------------------------------------------------------------ */
#define EMU_CUDA_SUCCESS                0
#define EMU_CUDA_ERROR_INVALID_VALUE    1
#define EMU_CUDA_ERROR_OUT_OF_MEMORY    2
#define EMU_CUDA_ERROR_NOT_READY        4
#define EMU_CUDA_ERROR_INVALID_DEVICE   10
#define EMU_CUDA_ERROR_INVALID_RESOURCE_HANDLE  23
#define EMU_CUDA_ERROR_NOT_SUPPORTED    35

/* cudaMemcpyKind */
#define EMU_CUDA_MEMCPY_HOST_TO_HOST     0
#define EMU_CUDA_MEMCPY_HOST_TO_DEVICE   1
#define EMU_CUDA_MEMCPY_DEVICE_TO_HOST   2
#define EMU_CUDA_MEMCPY_DEVICE_TO_DEVICE 3
#define EMU_CUDA_MEMCPY_DEFAULT          4

/* dim3 struct - matches CUDA's definition for ABI compatibility */
typedef struct {
    unsigned int x, y, z;
} dim3;

/* cudaMemAttach flags */
#define EMU_CUDA_MEM_ATTACH_GLOBAL       1
#define EMU_CUDA_MEM_ATTACH_HOST         2

/* cudaStream flags */
#define EMU_CUDA_STREAM_DEFAULT          0
#define EMU_CUDA_STREAM_NON_BLOCKING     1

/* cudaEvent flags */
#define EMU_CUDA_EVENT_DEFAULT           0
#define EMU_CUDA_EVENT_BLOCKING_SYNC     1
#define EMU_CUDA_EVENT_DISABLE_TIMING    2
#define EMU_CUDA_EVENT_INTERPROCESS      4

/* cudaDeviceAttr */
#define EMU_CUDA_DEV_ATTR_MAX_THREADS_PER_BLOCK            1
#define EMU_CUDA_DEV_ATTR_MAX_BLOCK_DIM_X                  2
#define EMU_CUDA_DEV_ATTR_MAX_BLOCK_DIM_Y                  3
#define EMU_CUDA_DEV_ATTR_MAX_BLOCK_DIM_Z                  4
#define EMU_CUDA_DEV_ATTR_MAX_GRID_DIM_X                   5
#define EMU_CUDA_DEV_ATTR_MAX_GRID_DIM_Y                   6
#define EMU_CUDA_DEV_ATTR_MAX_GRID_DIM_Z                   7
#define EMU_CUDA_DEV_ATTR_MAX_SHARED_MEMORY_PER_BLOCK      8
#define EMU_CUDA_DEV_ATTR_TOTAL_CONSTANT_MEMORY            9
#define EMU_CUDA_DEV_ATTR_WARP_SIZE                        10
#define EMU_CUDA_DEV_ATTR_MAX_PITCH                        11
#define EMU_CUDA_DEV_ATTR_MAX_REGISTERS_PER_BLOCK          12
#define EMU_CUDA_DEV_ATTR_CLOCK_RATE                       13
#define EMU_CUDA_DEV_ATTR_TEXTURE_ALIGNMENT                14
#define EMU_CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT             16
#define EMU_CUDA_DEV_ATTR_KERNEL_EXEC_TIMEOUT              17
#define EMU_CUDA_DEV_ATTR_INTEGRATED                       18
#define EMU_CUDA_DEV_ATTR_CAN_MAP_HOST_MEMORY              19
#define EMU_CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR         75
#define EMU_CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MINOR         76
#define EMU_CUDA_DEV_ATTR_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR  81
#define EMU_CUDA_DEV_ATTR_MAX_REGISTERS_PER_MULTIPROCESSOR      82
#define EMU_CUDA_DEV_ATTR_CONCURRENT_KERNELS             31
#define EMU_CUDA_DEV_ATTR_PCI_BUS_ID                    33
#define EMU_CUDA_DEV_ATTR_PCI_DEVICE_ID                 34
#define EMU_CUDA_DEV_ATTR_MEMORY_CLOCK_RATE             36
#define EMU_CUDA_DEV_ATTR_GLOBAL_MEMORY_BUS_WIDTH       37
#define EMU_CUDA_DEV_ATTR_L2_CACHE_SIZE                 38
#define EMU_CUDA_DEV_ATTR_MAX_THREADS_PER_MULTIPROCESSOR 39

/* cudaMemoryType */
#define EMU_CUDA_MEMORY_TYPE_HOST    1
#define EMU_CUDA_MEMORY_TYPE_DEVICE  2
#define EMU_CUDA_MEMORY_TYPE_MANAGED 3

/* ------------------------------------------------------------------ */
/* Internal state                                                      */
/* ------------------------------------------------------------------ */
static int g_current_device = 0;
static int g_device_count = 8; /* A800 8-GPU node */
static int g_initialized = 0;

/* Simple stream / event handles (opaque pointers) */
static int g_stream_counter = 1; /* 0 = default stream */
static int g_event_counter = 1;

/* ------------------------------------------------------------------ */
/* Runtime function registration table (hostFun -> deviceName)          */
/* __cudaRegisterFunction stores the host stub pointer and the kernel   */
/* name; cudaLaunchKernel receives the same host pointer.              */
/* ------------------------------------------------------------------ */
#define RT_FUNC_TABLE_SIZE 65536
#define RT_FUNC_NAME_MAX 512

typedef struct {
    const void *hostFun;
    char name[RT_FUNC_NAME_MAX];
} rt_func_entry_t;

static rt_func_entry_t g_rt_func_table[RT_FUNC_TABLE_SIZE];
static int g_rt_func_count = 0;

static void rt_func_table_put(const void *hostFun, const char *name) {
    if (g_rt_func_count >= RT_FUNC_TABLE_SIZE) return;
    rt_func_entry_t *e = &g_rt_func_table[g_rt_func_count++];
    e->hostFun = hostFun;
    strncpy(e->name, name, sizeof(e->name) - 1);
    e->name[sizeof(e->name) - 1] = '\0';
}

static const char *rt_func_table_get(const void *hostFun) {
    for (int i = 0; i < g_rt_func_count; i++) {
        if (g_rt_func_table[i].hostFun == hostFun)
            return g_rt_func_table[i].name;
    }
    return NULL;
}

typedef struct {
    int id;
    int flags;
    int priority;
} emu_stream_t;

typedef struct {
    int id;
    int flags;
    double timestamp; /* for elapsed time calculation */
} emu_event_t;

static void emu_ensure_init(void) {
    if (g_initialized) return;
    g_initialized = 1;
    memory_manager_init();
    trace_writer_init();
    const char *dev_count_env = getenv("CUDA_EMULATOR_DEVICE_COUNT");
    if (dev_count_env) {
        int n = atoi(dev_count_env);
        if (n > 0 && n <= 256) g_device_count = n;
    }
    EMU_LOG("cuda_runtime interceptor initialized, %d devices\n", g_device_count);
}

/* ------------------------------------------------------------------ */
/* Memory allocation                                                   */
/* ------------------------------------------------------------------ */

int cudaMalloc(void **devPtr, size_t size) {
    emu_ensure_init();
    if (!devPtr) return EMU_CUDA_ERROR_INVALID_VALUE;
    if (size == 0) {
        *devPtr = NULL;
        return EMU_CUDA_SUCCESS;
    }
    alloc_type_t type = getenv("CUDA_EMULATOR_ACCESSIBLE_ALLOC") ? ALLOC_REAL : ALLOC_VIRTUAL;
    void *ptr = memory_manager_alloc(size, g_current_device, type);
    if (!ptr) return EMU_CUDA_ERROR_OUT_OF_MEMORY;
    *devPtr = ptr;
    EMU_LOG_DEBUG("cudaMalloc size=%zu -> %p (dev=%d)\n", size, ptr, g_current_device);
    return EMU_CUDA_SUCCESS;
}

int cudaFree(void *devPtr) {
    emu_ensure_init();
    memory_manager_free(devPtr);
    return EMU_CUDA_SUCCESS;
}

int cudaMallocManaged(void **devPtr, size_t size, unsigned int flags) {
    emu_ensure_init();
    if (!devPtr) return EMU_CUDA_ERROR_INVALID_VALUE;
    if (size == 0) {
        *devPtr = NULL;
        return EMU_CUDA_SUCCESS;
    }
    /* Managed memory is always accessible */
    void *ptr = memory_manager_alloc(size, g_current_device, ALLOC_REAL);
    if (!ptr) return EMU_CUDA_ERROR_OUT_OF_MEMORY;
    *devPtr = ptr;
    return EMU_CUDA_SUCCESS;
}

int cudaMallocHost(void **ptr, size_t size) {
    emu_ensure_init();
    if (!ptr) return EMU_CUDA_ERROR_INVALID_VALUE;
    if (size == 0) {
        *ptr = NULL;
        return EMU_CUDA_SUCCESS;
    }
    /* Host-allocated memory is always accessible */
    void *p = memory_manager_alloc(size, g_current_device, ALLOC_REAL);
    if (!p) return EMU_CUDA_ERROR_OUT_OF_MEMORY;
    *ptr = p;
    return EMU_CUDA_SUCCESS;
}

int cudaFreeHost(void *ptr) {
    emu_ensure_init();
    memory_manager_free(ptr);
    return EMU_CUDA_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* Memory copy / set                                                   */
/* ------------------------------------------------------------------ */

int cudaMemcpy(void *dst, const void *src, size_t count, int kind) {
    emu_ensure_init();
    if (count == 0) return EMU_CUDA_SUCCESS;
    if (!dst || !src) return EMU_CUDA_ERROR_INVALID_VALUE;

    /* All our "device" pointers are really CPU mmap'd memory,
       so memcpy works regardless of kind. */
    /* If dst is virtual (PROT_NONE), make it accessible first. */
    alloc_record_t *dst_rec = memory_manager_lookup(dst);
    if (dst_rec && dst_rec->type == ALLOC_VIRTUAL) {
        memory_manager_make_accessible(dst);
    }
    alloc_record_t *src_rec = memory_manager_lookup((void *)src);
    if (src_rec && src_rec->type == ALLOC_VIRTUAL) {
        memory_manager_make_accessible((void *)src);
    }

    memcpy(dst, src, count);
    return EMU_CUDA_SUCCESS;
}

int cudaMemcpyAsync(void *dst, const void *src, size_t count, int kind, void *stream) {
    /* In emulator, async is same as sync — no real GPU pipeline */
    return cudaMemcpy(dst, src, count, kind);
}

int cudaMemcpyPeer(void *dst, int dstDevice, const void *src, int srcDevice, size_t count) {
    emu_ensure_init();
    if (count == 0) return EMU_CUDA_SUCCESS;
    if (!dst || !src) return EMU_CUDA_ERROR_INVALID_VALUE;

    alloc_record_t *dst_rec = memory_manager_lookup(dst);
    if (dst_rec && dst_rec->type == ALLOC_VIRTUAL) {
        memory_manager_make_accessible(dst);
    }
    alloc_record_t *src_rec = memory_manager_lookup((void *)src);
    if (src_rec && src_rec->type == ALLOC_VIRTUAL) {
        memory_manager_make_accessible((void *)src);
    }

    memcpy(dst, src, count);
    return EMU_CUDA_SUCCESS;
}

int cudaMemcpyPeerAsync(void *dst, int dstDevice, const void *src, int srcDevice, size_t count, void *stream) {
    return cudaMemcpyPeer(dst, dstDevice, src, srcDevice, count);
}

int cudaMemset(void *devPtr, int value, size_t count) {
    emu_ensure_init();
    if (!devPtr) return EMU_CUDA_ERROR_INVALID_VALUE;
    if (count == 0) return EMU_CUDA_SUCCESS;

    alloc_record_t *rec = memory_manager_lookup(devPtr);
    if (rec && rec->type == ALLOC_VIRTUAL) {
        memory_manager_make_accessible(devPtr);
    }

    memset(devPtr, value, count);
    return EMU_CUDA_SUCCESS;
}

int cudaMemsetAsync(void *devPtr, int value, size_t count, void *stream) {
    return cudaMemset(devPtr, value, count);
}

/* ------------------------------------------------------------------ */
/* Stream management                                                   */
/* ------------------------------------------------------------------ */

int cudaStreamCreate(void **pStream) {
    emu_ensure_init();
    if (!pStream) return EMU_CUDA_ERROR_INVALID_VALUE;
    emu_stream_t *s = (emu_stream_t *)calloc(1, sizeof(emu_stream_t));
    if (!s) return EMU_CUDA_ERROR_OUT_OF_MEMORY;
    s->id = g_stream_counter++;
    s->flags = EMU_CUDA_STREAM_DEFAULT;
    s->priority = 0;
    *pStream = s;
    EMU_LOG_DEBUG("cudaStreamCreate -> stream %d\n", s->id);
    return EMU_CUDA_SUCCESS;
}

int cudaStreamCreateWithFlags(void **pStream, unsigned int flags) {
    emu_ensure_init();
    if (!pStream) return EMU_CUDA_ERROR_INVALID_VALUE;
    emu_stream_t *s = (emu_stream_t *)calloc(1, sizeof(emu_stream_t));
    if (!s) return EMU_CUDA_ERROR_OUT_OF_MEMORY;
    s->id = g_stream_counter++;
    s->flags = (int)flags;
    s->priority = 0;
    *pStream = s;
    return EMU_CUDA_SUCCESS;
}

int cudaStreamCreateWithPriority(void **pStream, unsigned int flags, int priority) {
    emu_ensure_init();
    if (!pStream) return EMU_CUDA_ERROR_INVALID_VALUE;
    emu_stream_t *s = (emu_stream_t *)calloc(1, sizeof(emu_stream_t));
    if (!s) return EMU_CUDA_ERROR_OUT_OF_MEMORY;
    s->id = g_stream_counter++;
    s->flags = (int)flags;
    s->priority = priority;
    *pStream = s;
    return EMU_CUDA_SUCCESS;
}

int cudaStreamDestroy(void *stream) {
    emu_ensure_init();
    if (stream) free(stream);
    return EMU_CUDA_SUCCESS;
}

int cudaStreamSynchronize(void *stream) {
    /* No real GPU — nothing to synchronize */
    return EMU_CUDA_SUCCESS;
}

int cudaStreamWaitEvent(void *stream, void *event, unsigned int flags) {
    /* No real GPU pipeline — no-op */
    return EMU_CUDA_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* Event management                                                    */
/* ------------------------------------------------------------------ */

int cudaEventCreate(void **event) {
    emu_ensure_init();
    if (!event) return EMU_CUDA_ERROR_INVALID_VALUE;
    emu_event_t *e = (emu_event_t *)calloc(1, sizeof(emu_event_t));
    if (!e) return EMU_CUDA_ERROR_OUT_OF_MEMORY;
    e->id = g_event_counter++;
    e->flags = EMU_CUDA_EVENT_DEFAULT;
    e->timestamp = 0.0;
    *event = e;
    return EMU_CUDA_SUCCESS;
}

int cudaEventCreateWithFlags(void **event, unsigned int flags) {
    emu_ensure_init();
    if (!event) return EMU_CUDA_ERROR_INVALID_VALUE;
    emu_event_t *e = (emu_event_t *)calloc(1, sizeof(emu_event_t));
    if (!e) return EMU_CUDA_ERROR_OUT_OF_MEMORY;
    e->id = g_event_counter++;
    e->flags = (int)flags;
    e->timestamp = 0.0;
    *event = e;
    return EMU_CUDA_SUCCESS;
}

int cudaEventRecord(void *event, void *stream) {
    emu_ensure_init();
    if (!event) return EMU_CUDA_ERROR_INVALID_VALUE;
    emu_event_t *e = (emu_event_t *)event;
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    e->timestamp = (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
    return EMU_CUDA_SUCCESS;
}

int cudaEventSynchronize(void *event) {
    /* No real GPU — nothing to wait for */
    return EMU_CUDA_SUCCESS;
}

int cudaEventDestroy(void *event) {
    emu_ensure_init();
    if (event) free(event);
    return EMU_CUDA_SUCCESS;
}

int cudaEventElapsedTime(float *ms, void *start, void *end) {
    emu_ensure_init();
    if (!ms) return EMU_CUDA_ERROR_INVALID_VALUE;
    if (!start || !end) return EMU_CUDA_ERROR_INVALID_RESOURCE_HANDLE;
    emu_event_t *s = (emu_event_t *)start;
    emu_event_t *e = (emu_event_t *)end;
    *ms = (float)((e->timestamp - s->timestamp) * 1000.0);
    if (*ms < 0.0f) *ms = 0.0f;
    return EMU_CUDA_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* Device management                                                   */
/* ------------------------------------------------------------------ */

int cudaDeviceSynchronize(void) {
    return EMU_CUDA_SUCCESS;
}

int cudaDeviceReset(void) {
    emu_ensure_init();
    EMU_LOG_DEBUG("cudaDeviceReset dev=%d\n", g_current_device);
    return EMU_CUDA_SUCCESS;
}

int cudaGetDevice(int *device) {
    emu_ensure_init();
    if (!device) return EMU_CUDA_ERROR_INVALID_VALUE;
    *device = g_current_device;
    return EMU_CUDA_SUCCESS;
}

int cudaSetDevice(int device) {
    emu_ensure_init();
    if (device < 0 || device >= g_device_count)
        return EMU_CUDA_ERROR_INVALID_DEVICE;
    g_current_device = device;
    EMU_LOG_DEBUG("cudaSetDevice -> %d\n", device);
    return EMU_CUDA_SUCCESS;
}

int cudaGetDeviceCount(int *count) {
    emu_ensure_init();
    if (!count) return EMU_CUDA_ERROR_INVALID_VALUE;
    *count = g_device_count;
    return EMU_CUDA_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* Device properties — fake A800-SXM4-80GB                             */
/* ------------------------------------------------------------------ */

/* cudaDeviceProp struct layout matching CUDA 12 SDK (driver_types.h) */
typedef struct {
    char name[256];
    char uuid[16];                    /* cudaUUID_t: 16-byte unique identifier */
    char luid[8];                     /* 8-byte locally unique identifier */
    unsigned int luidDeviceNodeMask;  /* LUID device node mask */
    size_t totalGlobalMem;
    size_t sharedMemPerBlock;
    int regsPerBlock;
    int warpSize;
    size_t memPitch;
    int maxThreadsPerBlock;
    int maxThreadsDim[3];
    int maxGridSize[3];
    size_t totalConstMem;
    int major;
    int minor;
    int clockRate;
    size_t textureAlignment;
    size_t texturePitchAlignment;
    int deviceOverlap;
    int multiProcessorCount;
    int kernelExecTimeoutEnabled;
    int integrated;
    int canMapHostMemory;
    int computeMode;
    int maxTexture1D;
    int maxTexture1DMipmap;
    int maxTexture1DLinear;
    int maxTexture2D[2];
    int maxTexture2DMipmap[2];
    int maxTexture2DLinear[3];
    int maxTexture2DGather[2];
    int maxTexture3D[3];
    int maxTexture3DAlt[3];
    int maxTextureCubemap;
    int maxTexture1DLayered[2];
    int maxTexture2DLayered[3];
    int maxTextureCubemapLayered[2];
    int maxSurface1D;
    int maxSurface2D[2];
    int maxSurface3D[3];
    int maxSurface1DLayered[2];
    int maxSurface2DLayered[3];
    int maxSurfaceCubemap;
    int maxSurfaceCubemapLayered[2];
    size_t surfaceAlignment;
    int concurrentKernels;
    int ECCEnabled;
    int pciBusID;
    int pciDeviceID;
    int pciDomainID;
    int tccDriver;
    int asyncEngineCount;
    int unifiedAddressing;
    int memoryClockRate;
    int memoryBusWidth;
    int l2CacheSize;
    int persistingL2CacheMaxSize;
    int maxThreadsPerMultiProcessor;
    int streamPrioritiesSupported;
    int globalL1CacheSupported;
    int localL1CacheSupported;
    size_t sharedMemPerMultiprocessor;
    int registersPerMultiprocessor;
    int managedMemory;
    int isMultiGpuBoard;
    int multiGpuBoardGroupID;
    /* Fields below added to match CUDA 12 SDK struct layout */
    int hostNativeAtomicSupported;
    int singleToDoublePrecisionPerfRatio;
    int pageableMemoryAccess;
    int concurrentManagedAccess;
    int computePreemptionSupported;
    int canUseHostPointerForRegisteredMem;
    int cooperativeLaunch;
    int cooperativeMultiDeviceLaunch;
    size_t sharedMemPerBlockOptin;
    int pageableMemoryAccessUsesHostPageTables;
    int directManagedMemAccessFromHost;
    int maxBlocksPerMultiProcessor;
    int accessPolicyMaxWindowSize;
    size_t reservedSharedMemPerBlock;
    int hostRegisterSupported;
    int sparseCudaArraySupported;
    int hostRegisterReadOnlySupported;
    int timelineSemaphoreInteropSupported;
    int memoryPoolsSupported;
    int gpuDirectRDMASupported;
    unsigned int gpuDirectRDMAFlushWritesOptions;
    int gpuDirectRDMAWritesOrdering;
    unsigned int memoryPoolSupportedHandleTypes;
    int deferredMappingCudaArraySupported;
    int ipcEventSupported;
    int clusterLaunch;
    int unifiedFunctionPointers;
    int reserved2[2];
    int reserved[61];
} emu_cudaDeviceProp;

int cudaGetDeviceProperties(void *prop, int device) {
    emu_ensure_init();
    if (!prop) return EMU_CUDA_ERROR_INVALID_VALUE;
    if (device < 0 || device >= g_device_count)
        return EMU_CUDA_ERROR_INVALID_DEVICE;

    emu_cudaDeviceProp *p = (emu_cudaDeviceProp *)prop;
    memset(p, 0, sizeof(*p));

    /* A800-SXM4-80GB specifications */
    strncpy(p->name, "NVIDIA A800-SXM4-80GB", sizeof(p->name) - 1);
    p->totalGlobalMem = 80ULL * 1024ULL * 1024ULL * 1024ULL; /* 80 GB */
    p->sharedMemPerBlock = 49152;       /* 48 KB */
    p->regsPerBlock = 65536;
    p->warpSize = 32;
    p->memPitch = 2147483647U;
    p->maxThreadsPerBlock = 1024;
    p->maxThreadsDim[0] = 1024;
    p->maxThreadsDim[1] = 1024;
    p->maxThreadsDim[2] = 64;
    p->maxGridSize[0] = 2147483647;
    p->maxGridSize[1] = 65535;
    p->maxGridSize[2] = 65535;
    p->totalConstMem = 65536;           /* 64 KB */
    p->major = 8;
    p->minor = 0;
    p->clockRate = 1395000;             /* 1395 MHz -> kHz */
    p->textureAlignment = 512;
    p->texturePitchAlignment = 512;
    p->deviceOverlap = 1;
    p->multiProcessorCount = 108;       /* A800 has 108 SMs (like A100) */
    p->kernelExecTimeoutEnabled = 0;
    p->integrated = 0;
    p->canMapHostMemory = 1;
    p->computeMode = 0;                 /* Default */
    p->maxTexture1D = 32768;
    p->maxTexture1DMipmap = 16384;
    p->maxTexture1DLinear = 134217728;
    p->maxTexture2D[0] = 131072;
    p->maxTexture2D[1] = 65536;
    p->maxTexture2DMipmap[0] = 16384;
    p->maxTexture2DMipmap[1] = 16384;
    p->maxTexture2DLinear[0] = 131072;
    p->maxTexture2DLinear[1] = 65000;
    p->maxTexture2DLinear[2] = 65536;
    p->maxTexture2DGather[0] = 32768;
    p->maxTexture2DGather[1] = 32768;
    p->maxTexture3D[0] = 16384;
    p->maxTexture3D[1] = 16384;
    p->maxTexture3D[2] = 16384;
    p->maxTexture3DAlt[0] = 8192;
    p->maxTexture3DAlt[1] = 8192;
    p->maxTexture3DAlt[2] = 32768;
    p->maxTextureCubemap = 32768;
    p->maxTexture1DLayered[0] = 32768;
    p->maxTexture1DLayered[1] = 2048;
    p->maxTexture2DLayered[0] = 32768;
    p->maxTexture2DLayered[1] = 32768;
    p->maxTexture2DLayered[2] = 2048;
    p->maxTextureCubemapLayered[0] = 32768;
    p->maxTextureCubemapLayered[1] = 2048;
    p->maxSurface1D = 32768;
    p->maxSurface2D[0] = 131072;
    p->maxSurface2D[1] = 65536;
    p->maxSurface3D[0] = 16384;
    p->maxSurface3D[1] = 16384;
    p->maxSurface3D[2] = 16384;
    p->maxSurface1DLayered[0] = 32768;
    p->maxSurface1DLayered[1] = 2048;
    p->maxSurface2DLayered[0] = 32768;
    p->maxSurface2DLayered[1] = 32768;
    p->maxSurface2DLayered[2] = 2048;
    p->maxSurfaceCubemap = 32768;
    p->maxSurfaceCubemapLayered[0] = 32768;
    p->maxSurfaceCubemapLayered[1] = 2048;
    p->surfaceAlignment = 512;
    p->concurrentKernels = 1;
    p->ECCEnabled = 1;
    p->pciBusID = (device < 4) ? device * 2 : (device - 4) * 2 + 1;
    p->pciDeviceID = 0;
    p->pciDomainID = 0;
    p->tccDriver = 0;
    p->asyncEngineCount = 3;
    p->unifiedAddressing = 1;
    p->memoryClockRate = 1593000;       /* 1593 MHz HBM2e -> kHz */
    p->memoryBusWidth = 5120;           /* 5 * 1024-bit HBM2e */
    p->l2CacheSize = 41943040;          /* 40 MB */
    p->maxThreadsPerMultiProcessor = 2048;
    p->streamPrioritiesSupported = 1;
    p->globalL1CacheSupported = 1;
    p->localL1CacheSupported = 1;
    p->sharedMemPerMultiprocessor = 167936; /* 164 KB */
    p->registersPerMultiprocessor = 65536;
    p->managedMemory = 1;
    p->isMultiGpuBoard = 0;
    p->multiGpuBoardGroupID = 0;

    return EMU_CUDA_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* Device attributes — A800-like values                                 */
/* ------------------------------------------------------------------ */

int cudaDeviceGetAttribute(int *value, int attr, int device) {
    emu_ensure_init();
    if (!value) return EMU_CUDA_ERROR_INVALID_VALUE;
    if (device < 0 || device >= g_device_count)
        return EMU_CUDA_ERROR_INVALID_DEVICE;

    switch (attr) {
    case EMU_CUDA_DEV_ATTR_MAX_THREADS_PER_BLOCK:           *value = 1024; break;
    case EMU_CUDA_DEV_ATTR_MAX_BLOCK_DIM_X:                 *value = 1024; break;
    case EMU_CUDA_DEV_ATTR_MAX_BLOCK_DIM_Y:                 *value = 1024; break;
    case EMU_CUDA_DEV_ATTR_MAX_BLOCK_DIM_Z:                 *value = 64;   break;
    case EMU_CUDA_DEV_ATTR_MAX_GRID_DIM_X:                  *value = 2147483647; break;
    case EMU_CUDA_DEV_ATTR_MAX_GRID_DIM_Y:                  *value = 65535; break;
    case EMU_CUDA_DEV_ATTR_MAX_GRID_DIM_Z:                  *value = 65535; break;
    case EMU_CUDA_DEV_ATTR_MAX_SHARED_MEMORY_PER_BLOCK:     *value = 49152; break;
    case EMU_CUDA_DEV_ATTR_TOTAL_CONSTANT_MEMORY:           *value = 65536; break;
    case EMU_CUDA_DEV_ATTR_WARP_SIZE:                       *value = 32;   break;
    case EMU_CUDA_DEV_ATTR_MAX_PITCH:                       *value = 2147483647; break;
    case EMU_CUDA_DEV_ATTR_MAX_REGISTERS_PER_BLOCK:         *value = 65536; break;
    case EMU_CUDA_DEV_ATTR_CLOCK_RATE:                      *value = 1395000; break;
    case EMU_CUDA_DEV_ATTR_TEXTURE_ALIGNMENT:               *value = 512;  break;
    case EMU_CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT:            *value = 108;  break;
    case EMU_CUDA_DEV_ATTR_KERNEL_EXEC_TIMEOUT:             *value = 0;    break;
    case EMU_CUDA_DEV_ATTR_INTEGRATED:                      *value = 0;    break;
    case EMU_CUDA_DEV_ATTR_CAN_MAP_HOST_MEMORY:             *value = 1;    break;
    case EMU_CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR:        *value = 8;    break;
    case EMU_CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MINOR:        *value = 0;    break;
    case EMU_CUDA_DEV_ATTR_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: *value = 167936; break;
    case EMU_CUDA_DEV_ATTR_MAX_REGISTERS_PER_MULTIPROCESSOR:     *value = 65536; break;
    case EMU_CUDA_DEV_ATTR_CONCURRENT_KERNELS:              *value = 1;    break;
    case EMU_CUDA_DEV_ATTR_PCI_BUS_ID:                      *value = (device < 4) ? device * 2 : (device - 4) * 2 + 1; break;
    case EMU_CUDA_DEV_ATTR_PCI_DEVICE_ID:                   *value = 0;    break;
    case EMU_CUDA_DEV_ATTR_MEMORY_CLOCK_RATE:               *value = 1593000; break;
    case EMU_CUDA_DEV_ATTR_GLOBAL_MEMORY_BUS_WIDTH:         *value = 5120; break;
    case EMU_CUDA_DEV_ATTR_L2_CACHE_SIZE:                   *value = 41943040; break;
    case EMU_CUDA_DEV_ATTR_MAX_THREADS_PER_MULTIPROCESSOR:  *value = 2048; break;
    default:
        *value = 0;
        break;
    }
    return EMU_CUDA_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* Peer access (always enabled — NVLink)                               */
/* ------------------------------------------------------------------ */

int cudaDeviceCanAccessPeer(int *canAccessPeer, int device, int peerDevice) {
    emu_ensure_init();
    if (!canAccessPeer) return EMU_CUDA_ERROR_INVALID_VALUE;
    if (device < 0 || device >= g_device_count ||
        peerDevice < 0 || peerDevice >= g_device_count)
        return EMU_CUDA_ERROR_INVALID_DEVICE;
    /* NVLink: all GPUs can access each other */
    *canAccessPeer = 1;
    return EMU_CUDA_SUCCESS;
}

int cudaDeviceEnablePeerAccess(int peerDevice, unsigned int flags) {
    emu_ensure_init();
    if (peerDevice < 0 || peerDevice >= g_device_count)
        return EMU_CUDA_ERROR_INVALID_DEVICE;
    /* No-op: we already treat all memory as accessible */
    return EMU_CUDA_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* Host memory registration                                            */
/* ------------------------------------------------------------------ */

int cudaHostRegister(void *ptr, size_t size, unsigned int flags) {
    /* No-op: host memory is already accessible in emulator */
    return EMU_CUDA_SUCCESS;
}

int cudaHostUnregister(void *ptr) {
    return EMU_CUDA_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* Kernel registration (__cudaRegisterFunction / __cudaRegisterFatBinary) */
/* These are called by torch's CUDA kernels at module load time to      */
/* register host function pointers and their names. By intercepting     */
/* these, we can resolve the void* func in cudaLaunchKernel to the     */
/* real kernel name — matching what nsys/CUPTI captures.               */
/* ------------------------------------------------------------------ */

void **__cudaRegisterFatBinary(const void *fatCubin) {
    (void)fatCubin;
    static intptr_t fatbin_counter = 0xCA000;
    fatbin_counter++;
    EMU_LOG_DEBUG("__cudaRegisterFatBinary -> %p\n", (void *)fatbin_counter);
    return (void **)fatbin_counter;
}

void __cudaRegisterFatBinaryEnd(void **fatCubinHandle) {
    (void)fatCubinHandle;
}

void __cudaRegisterFunction(void **fatCubinHandle,
                            const char *hostFun,
                            char *deviceFun,
                            const char *deviceName,
                            int thread_limit,
                            void *tid, void *bid,
                            void *bDim, void *gDim,
                            int *wSize) {
    (void)fatCubinHandle;
    (void)deviceFun;
    (void)thread_limit;
    (void)tid;
    (void)bid;
    (void)bDim;
    (void)gDim;
    (void)wSize;

    rt_func_table_put(hostFun, deviceName);
    EMU_LOG_DEBUG("__cudaRegisterFunction: %s -> %p\n", deviceName, hostFun);
}

void __cudaRegisterVar(void **fatCubinHandle,
                       void **hostVarPtr,
                       const char *hostVarName,
                       const char *deviceVarName,
                       int ext,
                       size_t size,
                       int constant,
                       int global) {
    (void)fatCubinHandle;
    (void)hostVarPtr;
    (void)hostVarName;
    (void)deviceVarName;
    (void)ext;
    (void)size;
    (void)constant;
    (void)global;
}

/* __cudaPushCallConfiguration / __cudaPopCallConfiguration */
/* Used by the deprecated <<<>>> launch syntax (pre-cudaLaunchKernel). */
/* Some torch ops may still use this path.                             */

static dim3 g_pushed_grid = {1, 1, 1};
static dim3 g_pushed_block = {1, 1, 1};
static size_t g_pushed_sharedMem = 0;
static void *g_pushed_stream = NULL;
static int g_has_pushed_config = 0;

unsigned __cudaPushCallConfiguration(dim3 gridDim, dim3 blockDim,
                                     size_t sharedMem, void *stream) {
    g_pushed_grid = gridDim;
    g_pushed_block = blockDim;
    g_pushed_sharedMem = sharedMem;
    g_pushed_stream = stream;
    g_has_pushed_config = 1;
    return 0;
}

unsigned __cudaPopCallConfiguration(dim3 *gridDim, dim3 *blockDim,
                                    size_t *sharedMem, void **stream) {
    if (g_has_pushed_config) {
        *gridDim = g_pushed_grid;
        *blockDim = g_pushed_block;
        *sharedMem = g_pushed_sharedMem;
        *stream = g_pushed_stream;
        g_has_pushed_config = 0;
    } else {
        *gridDim = (dim3){1, 1, 1};
        *blockDim = (dim3){1, 1, 1};
        *sharedMem = 0;
        *stream = NULL;
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Kernel launch                                                       */
/* ------------------------------------------------------------------ */

/* Forward declaration for __cudaLaunchKernel (defined after cudaLaunchKernel) */
int cudaLaunchKernel(const void *func, dim3 gridDim, dim3 blockDim,
                     void **args, size_t sharedMem, void *stream);

int __cudaLaunchKernel(const void *func, dim3 gridDim, dim3 blockDim,
                       void **args, size_t sharedMem, void *stream);

int cudaLaunchKernel(const void *func, dim3 gridDim, dim3 blockDim,
                     void **args, size_t sharedMem, void *stream) {
    emu_ensure_init();

    int stream_id = 0;
    if (stream) {
        emu_stream_t *s = (emu_stream_t *)stream;
        stream_id = s->id;
    }

    /* Resolve real kernel name from registration table */
    const char *resolved = rt_func_table_get(func);
    const char *kernel_name;
    char synthetic[128];

    if (resolved) {
        kernel_name = resolved;  /* mangled name; demangled in post-processing */
    } else {
        snprintf(synthetic, sizeof(synthetic),
                 "cudaRuntimeKernel_%ux%ux%u", gridDim.x, gridDim.y, gridDim.z);
        kernel_name = synthetic;
    }

    trace_write_kernel(kernel_name, g_current_device, stream_id,
                       (int)gridDim.x, (int)gridDim.y, (int)gridDim.z,
                       (int)blockDim.x, (int)blockDim.y, (int)blockDim.z);

    EMU_LOG_DEBUG("cudaLaunchKernel %s grid=%ux%ux%u block=%ux%ux%u dev=%d stream=%d\n",
                  kernel_name, gridDim.x, gridDim.y, gridDim.z,
                  blockDim.x, blockDim.y, blockDim.z,
                  g_current_device, stream_id);

    return EMU_CUDA_SUCCESS;
}

int __cudaLaunchKernel(const void *func, dim3 gridDim, dim3 blockDim,
                       void **args, size_t sharedMem, void *stream) {
    return cudaLaunchKernel(func, gridDim, blockDim, args, sharedMem, stream);
}

/* Deprecated cudaLaunch API — still used by some torch ops */
int cudaLaunch(const void *func) {
    dim3 grid, block;
    size_t sharedMem = 0;
    void *stream = NULL;
    __cudaPopCallConfiguration(&grid, &block, &sharedMem, &stream);
    return cudaLaunchKernel(func, grid, block, NULL, sharedMem, stream);
}

/* ------------------------------------------------------------------ */
/* Occupancy query                                                     */
/* ------------------------------------------------------------------ */

int cudaOccupancyMaxActiveBlocksPerMultiprocessor(int *numBlocks,
        const void *func, int blockSize, size_t dynamicSMemSize) {
    emu_ensure_init();
    if (!numBlocks) return EMU_CUDA_ERROR_INVALID_VALUE;
    /* A800: 2048 threads/SM, 108 SMs */
    int blocks_per_sm = 2048 / blockSize;
    if (blocks_per_sm > 32) blocks_per_sm = 32; /* max resident blocks/SM */
    *numBlocks = blocks_per_sm;
    return EMU_CUDA_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* Error handling                                                      */
/* ------------------------------------------------------------------ */

static int g_last_error = EMU_CUDA_SUCCESS;

const char *cudaGetErrorString(int error) {
    switch (error) {
    case EMU_CUDA_SUCCESS:                return "no error";
    case EMU_CUDA_ERROR_INVALID_VALUE:    return "invalid argument";
    case EMU_CUDA_ERROR_OUT_OF_MEMORY:    return "out of memory";
    case EMU_CUDA_ERROR_NOT_READY:        return "device not ready";
    case EMU_CUDA_ERROR_INVALID_DEVICE:   return "invalid device ordinal";
    case EMU_CUDA_ERROR_INVALID_RESOURCE_HANDLE: return "invalid resource handle";
    case EMU_CUDA_ERROR_NOT_SUPPORTED:    return "operation not supported";
    default:                              return "unknown error";
    }
}

int cudaGetLastError(void) {
    int err = g_last_error;
    g_last_error = EMU_CUDA_SUCCESS;
    return err;
}

/* ------------------------------------------------------------------ */
/* Version / pointer attributes                                        */
/* ------------------------------------------------------------------ */

int cudaRuntimeGetVersion(int *runtimeVersion) {
    emu_ensure_init();
    if (!runtimeVersion) return EMU_CUDA_ERROR_INVALID_VALUE;
    /* Report CUDA 12.x compatible version (12000 = 12.0) */
    *runtimeVersion = 12000;
    return EMU_CUDA_SUCCESS;
}

/* Minimal cudaPointerAttributes layout */
typedef struct {
    int memoryType;      /* cudaMemoryType enum */
    int device;          /* device ordinal */
    void *devicePointer;
    void *hostPointer;
    int isManaged;
} emu_cudaPointerAttributes;

int cudaPointerGetAttributes(void *attributes, const void *ptr) {
    emu_ensure_init();
    if (!attributes) return EMU_CUDA_ERROR_INVALID_VALUE;

    emu_cudaPointerAttributes *attr = (emu_cudaPointerAttributes *)attributes;
    memset(attr, 0, sizeof(*attr));

    alloc_record_t *rec = memory_manager_lookup((void *)ptr);
    if (rec) {
        attr->memoryType = EMU_CUDA_MEMORY_TYPE_DEVICE;
        attr->device = rec->device_id;
        attr->devicePointer = (void *)ptr;
        attr->hostPointer = (rec->type == ALLOC_REAL) ? (void *)ptr : NULL;
        attr->isManaged = 0;
    } else {
        /* Assume host memory */
        attr->memoryType = EMU_CUDA_MEMORY_TYPE_HOST;
        attr->device = g_current_device;
        attr->devicePointer = NULL;
        attr->hostPointer = (void *)ptr;
        attr->isManaged = 0;
    }
    return EMU_CUDA_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* Additional stubs for completeness                                   */
/* ------------------------------------------------------------------ */

int cudaDeviceGet(int *device, int ordinal) {
    emu_ensure_init();
    if (!device) return EMU_CUDA_ERROR_INVALID_VALUE;
    if (ordinal < 0 || ordinal >= g_device_count)
        return EMU_CUDA_ERROR_INVALID_DEVICE;
    *device = ordinal;
    return EMU_CUDA_SUCCESS;
}

int cudaDeviceGetCacheConfig(int *cacheConfig) {
    if (cacheConfig) *cacheConfig = 0; /* cudaCacheConfigPreferNone */
    return EMU_CUDA_SUCCESS;
}

int cudaDeviceSetCacheConfig(int cacheConfig) {
    return EMU_CUDA_SUCCESS;
}

int cudaDeviceGetSharedMemConfig(int *config) {
    if (config) *config = 0; /* cudaSharedMemBankSizeFourByte */
    return EMU_CUDA_SUCCESS;
}

int cudaDeviceSetSharedMemConfig(int config) {
    return EMU_CUDA_SUCCESS;
}

int cudaDeviceGetLimit(size_t *pValue, int limit) {
    if (pValue) *pValue = 0;
    return EMU_CUDA_SUCCESS;
}

int cudaDeviceSetLimit(int limit, size_t value) {
    return EMU_CUDA_SUCCESS;
}

/* ========================================================================
 * Additional runtime API stubs — symbols torch references that
 * we must intercept via LD_PRELOAD so our emulator controls them.
 * ======================================================================== */

/* _v2 version of device properties (torch uses this) */
int cudaGetDeviceProperties_v2(void *prop, int device) {
    return cudaGetDeviceProperties(prop, device);
}

/* Device stream priority range */
int cudaDeviceGetStreamPriorityRange(int *leastPriority, int *greatestPriority) {
    emu_ensure_init();
    if (leastPriority)   *leastPriority   = 0;
    if (greatestPriority) *greatestPriority = 0;
    return EMU_CUDA_SUCCESS;
}

/* Device PCI bus ID */
int cudaDeviceGetPCIBusId(char *pciBusId, int len, int device) {
    emu_ensure_init();
    if (device < 0 || device >= g_device_count)
        return EMU_CUDA_ERROR_INVALID_DEVICE;
    if (pciBusId && len > 0) {
        snprintf(pciBusId, len, "%02x:%02x.%d",
                 (device < 4) ? device * 2 : (device - 4) * 2 + 1, 0, 0);
    }
    return EMU_CUDA_SUCCESS;
}

/* Driver version query */
int cudaDriverGetVersion(int *driverVersion) {
    emu_ensure_init();
    if (!driverVersion) return EMU_CUDA_ERROR_INVALID_VALUE;
    *driverVersion = 12060; /* CUDA 12.6 */
    return EMU_CUDA_SUCCESS;
}

/* Error name query */
const char *cudaGetErrorName(int error) {
    switch (error) {
    case EMU_CUDA_SUCCESS:                return "cudaSuccess";
    case EMU_CUDA_ERROR_INVALID_VALUE:    return "cudaErrorInvalidValue";
    case EMU_CUDA_ERROR_OUT_OF_MEMORY:    return "cudaErrorOutOfMemory";
    case EMU_CUDA_ERROR_NOT_READY:        return "cudaErrorNotReady";
    case EMU_CUDA_ERROR_INVALID_DEVICE:   return "cudaErrorInvalidDevice";
    case EMU_CUDA_ERROR_INVALID_RESOURCE_HANDLE: return "cudaErrorInvalidResourceHandle";
    case EMU_CUDA_ERROR_NOT_SUPPORTED:    return "cudaErrorNotSupported";
    default:                              return "cudaErrorUnknown";
    }
}

/* Peek at last error (does NOT reset like cudaGetLastError) */
int cudaPeekAtLastError(void) {
    return g_last_error;
}

/* Host allocation */
int cudaHostAlloc(void **ptr, size_t size, unsigned int flags) {
    emu_ensure_init();
    if (!ptr) return EMU_CUDA_ERROR_INVALID_VALUE;
    if (size == 0) {
        *ptr = NULL;
        return EMU_CUDA_SUCCESS;
    }
    void *p = memory_manager_alloc(size, g_current_device, ALLOC_REAL);
    if (!p) return EMU_CUDA_ERROR_OUT_OF_MEMORY;
    *ptr = p;
    return EMU_CUDA_SUCCESS;
}

/* Event query */
int cudaEventQuery(void *event) {
    (void)event;
    return EMU_CUDA_SUCCESS; /* event is "done" */
}

/* Event record with flags */
int cudaEventRecordWithFlags(void *event, void *stream, unsigned int flags) {
    (void)flags;
    return cudaEventRecord(event, stream);
}

/* Stream query */
int cudaStreamQuery(void *stream) {
    (void)stream;
    return EMU_CUDA_SUCCESS; /* stream is idle/complete */
}

/* Stream add callback */
int cudaStreamAddCallback(void *stream, void *callback, void *userData, unsigned int flags) {
    (void)stream;
    (void)callback;
    (void)userData;
    (void)flags;
    /* In emulator, just don't call the callback — no real GPU pipeline */
    return EMU_CUDA_SUCCESS;
}

/* Function attributes */
int cudaFuncGetAttributes(void *attr, const void *func) {
    emu_ensure_init();
    if (!attr) return EMU_CUDA_ERROR_INVALID_VALUE;
    /* Minimal cudaFuncAttributes struct */
    memset(attr, 0, 64); /* sizeof(cudaFuncAttributes) is typically ~56 bytes */
    *(int *)attr = 1024;           /* maxThreadsPerBlock */
    *((int *)attr + 1) = 32;      /* sharedSizeBytes */
    *((int *)attr + 2) = 0;       /* constSizeBytes */
    *((int *)attr + 3) = 0;       /* localSizeBytes */
    *((int *)attr + 4) = 32;      /* numRegs */
    *((int *)attr + 5) = 80;      /* ptxVersion */
    *((int *)attr + 6) = 80;      /* binaryVersion */
    return EMU_CUDA_SUCCESS;
}

int cudaFuncSetAttribute(const void *func, int attribute, int value) {
    (void)func;
    (void)attribute;
    (void)value;
    return EMU_CUDA_SUCCESS;
}

/* Memory info */
int cudaMemGetInfo(size_t *free, size_t *total) {
    emu_ensure_init();
    if (total) *total = (size_t)80ULL * 1024ULL * 1024ULL * 1024ULL;
    if (free)  *free  = (size_t)70ULL * 1024ULL * 1024ULL * 1024ULL;
    return EMU_CUDA_SUCCESS;
}

/* Async alloc/free */
int cudaMallocAsync(void **devPtr, size_t size, void *stream) {
    (void)stream;
    return cudaMalloc(devPtr, size);
}

int cudaFreeAsync(void *devPtr, void *stream) {
    (void)stream;
    return cudaFree(devPtr);
}

/* Default memory pool */
int cudaDeviceGetDefaultMemPool(void *pool_out, int device) {
    emu_ensure_init();
    (void)device;
    static intptr_t default_pool = 0xA00000;
    if (pool_out) *(void **)pool_out = (void *)default_pool;
    return EMU_CUDA_SUCCESS;
}

/* Memory pool operations */
int cudaMemPoolTrimTo(void *pool, size_t minBytesToKeep) {
    (void)pool;
    (void)minBytesToKeep;
    return EMU_CUDA_SUCCESS;
}

int cudaMemPoolSetAttribute(void *pool, int attr, void *value) {
    (void)pool;
    (void)attr;
    (void)value;
    return EMU_CUDA_SUCCESS;
}

int cudaMemPoolGetAttribute(void *pool, int attr, void *value) {
    (void)pool;
    (void)attr;
    if (value) *(int *)value = 0;
    return EMU_CUDA_SUCCESS;
}

int cudaMemPoolSetAccess(void *pool, void *desc, size_t count) {
    (void)pool;
    (void)desc;
    (void)count;
    return EMU_CUDA_SUCCESS;
}

/* Occupancy with flags */
int cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int *numBlocks, const void *func, int blockSize,
    size_t dynamicSMemSize, unsigned int flags) {
    (void)flags;
    return cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        numBlocks, func, blockSize, dynamicSMemSize);
}

/* Launch kernel extended */
int cudaLaunchKernelExC(void *config, const void *func,
                          dim3 gridDim, dim3 blockDim,
                          void **args, size_t sharedMem, void *stream) {
    (void)config;
    return cudaLaunchKernel(func, gridDim, blockDim, args, sharedMem, stream);
}

/* GetDriverEntryPoint — used by torch to find driver symbols */
int cudaGetDriverEntryPoint(const char *symbolName, void **pfn,
                             unsigned int flags, int driverVersion) {
    (void)flags;
    (void)driverVersion;
    if (!symbolName || !pfn) return EMU_CUDA_ERROR_INVALID_VALUE;
    void *fn = dlsym(RTLD_DEFAULT, symbolName);
    if (!fn) {
        *pfn = NULL;
        return EMU_CUDA_ERROR_NOT_SUPPORTED;
    }
    *pfn = fn;
    return EMU_CUDA_SUCCESS;
}

int cudaGetDriverEntryPointByVersion(const char *symbolName, void **pfn,
                                      unsigned int flags, int driverVersion,
                                      int runtimeVersion) {
    (void)runtimeVersion;
    return cudaGetDriverEntryPoint(symbolName, pfn, flags, driverVersion);
}

/* IPC handles */
int cudaIpcGetEventHandle(void *handle, void *event) {
    (void)event;
    if (handle) memset(handle, 0, 64);
    return EMU_CUDA_SUCCESS;
}

int cudaIpcOpenEventHandle(void **event, const void *handle) {
    (void)handle;
    return cudaEventCreate(event);
}

int cudaIpcGetMemHandle(void *handle, void *devPtr) {
    (void)devPtr;
    if (handle) memset(handle, 0, 64);
    return EMU_CUDA_SUCCESS;
}

int cudaIpcOpenMemHandle(void **devPtr, const void *handle, unsigned int flags) {
    (void)handle;
    (void)flags;
    return cudaMalloc(devPtr, 4096);
}

int cudaIpcCloseMemHandle(void *devPtr) {
    return cudaFree(devPtr);
}

/* Graph stubs — all return NOT_SUPPORTED or SUCCESS */
int cudaGraphCreate(void *pGraph, unsigned int flags) {
    (void)pGraph;
    (void)flags;
    return EMU_CUDA_ERROR_NOT_SUPPORTED;
}

int cudaGraphDestroy(void *graph) {
    (void)graph;
    return EMU_CUDA_SUCCESS;
}

int cudaGraphExecDestroy(void *graphExec) {
    (void)graphExec;
    return EMU_CUDA_SUCCESS;
}

int cudaGraphInstantiate(void *pGraphExec, void *pGraph, void *pErrorNode, void *pLogBuffer, size_t logBufferSize) {
    (void)pGraphExec;
    (void)pGraph;
    (void)pErrorNode;
    (void)pLogBuffer;
    (void)logBufferSize;
    return EMU_CUDA_ERROR_NOT_SUPPORTED;
}

int cudaGraphInstantiateWithFlags(void *pGraphExec, void *pGraph, unsigned long long flags) {
    (void)pGraphExec;
    (void)pGraph;
    (void)flags;
    return EMU_CUDA_ERROR_NOT_SUPPORTED;
}

int cudaGraphLaunch(void *pGraphExec, void *stream) {
    (void)pGraphExec;
    (void)stream;
    return EMU_CUDA_ERROR_NOT_SUPPORTED;
}

int cudaGraphGetNodes(void *graph, void *nodes, size_t *numNodes) {
    (void)graph;
    (void)nodes;
    if (numNodes) *numNodes = 0;
    return EMU_CUDA_SUCCESS;
}

int cudaGraphDebugDotPrint(void *graph, const char *path, unsigned int flags) {
    (void)graph;
    (void)path;
    (void)flags;
    return EMU_CUDA_ERROR_NOT_SUPPORTED;
}

int cudaGraphAddEmptyNode(void *pGraphNode, void *pGraph, void *pDependencies, size_t numDependencies) {
    (void)pGraphNode;
    (void)pGraph;
    (void)pDependencies;
    (void)numDependencies;
    return EMU_CUDA_ERROR_NOT_SUPPORTED;
}

int cudaGraphNodeGetDependencies(void *node, void *pDependencies, size_t *pNumDependencies) {
    (void)node;
    (void)pDependencies;
    if (pNumDependencies) *pNumDependencies = 0;
    return EMU_CUDA_SUCCESS;
}

int cudaGraphNodeGetType(void *node, int *pType) {
    (void)node;
    if (pType) *pType = 0;
    return EMU_CUDA_SUCCESS;
}

/* Stream capture stubs */
int cudaStreamBeginCapture(void *stream, int mode) {
    (void)stream;
    (void)mode;
    return EMU_CUDA_ERROR_NOT_SUPPORTED;
}

int cudaStreamEndCapture(void *stream, void *pGraph) {
    (void)stream;
    (void)pGraph;
    return EMU_CUDA_ERROR_NOT_SUPPORTED;
}

int cudaStreamIsCapturing(void *stream, int *pCaptureStatus) {
    (void)stream;
    if (pCaptureStatus) *pCaptureStatus = 0; /* cudaStreamCaptureStatusNone */
    return EMU_CUDA_SUCCESS;
}

int cudaStreamGetCaptureInfo_v2(void *stream, int *captureStatus_out,
                                 unsigned long long *id_out,
                                 int *graph_out, int *dependencies_out,
                                 size_t *numDependencies_out) {
    (void)stream;
    if (captureStatus_out) *captureStatus_out = 0;
    if (id_out) *id_out = 0;
    return EMU_CUDA_SUCCESS;
}

int cudaStreamUpdateCaptureDependencies(void *stream, void *dependencies, size_t numDependencies, unsigned int flags) {
    (void)stream;
    (void)dependencies;
    (void)numDependencies;
    (void)flags;
    return EMU_CUDA_ERROR_NOT_SUPPORTED;
}

int cudaThreadExchangeStreamCaptureMode(int mode) {
    (void)mode;
    return EMU_CUDA_SUCCESS;
}

#pragma GCC visibility pop
