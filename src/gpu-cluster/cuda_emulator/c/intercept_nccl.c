/*
 * NCCL API interceptor for CUDA emulator.
 * Provides fake NCCL functionality and captures collective metadata
 * matching the format that nsys captures from real NCCL kernels.
 */

#pragma GCC visibility push(default)

#include "cuda_emulator_internal.h"

/* ------------------------------------------------------------------ */
/* NCCL type definitions (matching NCCL header enums)                 */
/* ------------------------------------------------------------------ */

typedef enum {
    ncclInt8    = 0,
    ncclUint8   = 1,
    ncclInt32   = 2,
    ncclUint32  = 3,
    ncclInt64   = 4,
    ncclUint64  = 5,
    ncclFloat16 = 6,
    ncclFloat32 = 7,
    ncclFloat64 = 8,
    ncclBfloat16 = 9
} ncclDataType_t;

typedef enum {
    ncclSum  = 0,
    ncclProd = 1,
    ncclMax  = 2,
    ncclMin  = 3
} ncclRedOp_t;

typedef enum {
    ncclSuccess = 0
} ncclResult_t;

/* Opaque comm type used by real NCCL; we use a fake struct */
typedef struct fake_nccl_comm *ncclComm_t;

/* ------------------------------------------------------------------ */
/* Fake communicator structure                                         */
/* ------------------------------------------------------------------ */

typedef struct fake_nccl_comm {
    int rank;
    int nRanks;
    int cudaDev;
    int *fake_comm_data;   /* non-null pointer so struct looks valid */
} fake_nccl_comm_t;

/* ------------------------------------------------------------------ */
/* Helpers                                                             */
/* ------------------------------------------------------------------ */

static const char *datatype_to_str(ncclDataType_t dtype)
{
    switch (dtype) {
        case ncclInt8:     return "int8";
        case ncclUint8:    return "uint8";
        case ncclInt32:    return "int32";
        case ncclUint32:   return "uint32";
        case ncclInt64:    return "int64";
        case ncclUint64:   return "uint64";
        case ncclFloat16:  return "fp16";
        case ncclFloat32:  return "float";
        case ncclFloat64:  return "fp64";
        case ncclBfloat16: return "bf16";
        default:           return "unknown";
    }
}

static const char *redop_to_str(ncclRedOp_t op)
{
    switch (op) {
        case ncclSum:  return "Sum";
        case ncclProd: return "Prod";
        case ncclMax:  return "Max";
        case ncclMin:  return "Min";
        default:       return "Sum";
    }
}

static int datatype_size(ncclDataType_t dtype)
{
    switch (dtype) {
        case ncclInt8:     return 1;
        case ncclUint8:    return 1;
        case ncclInt32:    return 4;
        case ncclUint32:   return 4;
        case ncclInt64:    return 8;
        case ncclUint64:   return 8;
        case ncclFloat16:  return 2;
        case ncclFloat32:  return 4;
        case ncclFloat64:  return 8;
        case ncclBfloat16: return 2;
        default:           return 4;
    }
}

/*
 * Build the canonical kernel_name that nsys shows for real NCCL.
 * Format: ncclDevKernel_<OpType>[_<RedOp>]<_DataType>_RING_LL(ncclDevKernelArgsStorage<(unsigned long)2048>)
 *
 * Note: AllReduce, ReduceScatter, and Reduce take a RedOp parameter;
 *       AllGather and Broadcast do not include a RedOp in the name.
 */
static void build_kernel_name(char *buf, size_t buflen,
                              const char *op_type,
                              ncclRedOp_t redop, int has_redop,
                              ncclDataType_t dtype)
{
    if (has_redop) {
        snprintf(buf, buflen,
                 "ncclDevKernel_%s_%s_%s_RING_LL(ncclDevKernelArgsStorage<(unsigned long)2048>)",
                 op_type, redop_to_str(redop), datatype_to_str(dtype));
    } else {
        snprintf(buf, buflen,
                 "ncclDevKernel_%s_%s_RING_LL(ncclDevKernelArgsStorage<(unsigned long)2048>)",
                 op_type, datatype_to_str(dtype));
    }
}

/* ------------------------------------------------------------------ */
/* Handle management                                                   */
/* ------------------------------------------------------------------ */

ncclResult_t ncclGetUniqueId(void *uniqueId)
{
    if (!uniqueId) return ncclSuccess;
    /* Fill with random bytes, matching NCCL's 128-bit unique ID */
    FILE *f = fopen("/dev/urandom", "rb");
    if (f) {
        fread(uniqueId, 1, 16, f);
        fclose(f);
    } else {
        memset(uniqueId, 0, 16);
    }
    return ncclSuccess;
}

ncclResult_t ncclCommInitRank(ncclComm_t *comm, int nranks,
                               void *cliqueId, int rank)
{
    fake_nccl_comm_t *c = calloc(1, sizeof(fake_nccl_comm_t));
    if (!c) return ncclSuccess;

    c->rank   = rank;
    c->nRanks = nranks;
    /* Default device to rank; real code would query CUDA device */
    c->cudaDev = rank % 8;
    c->fake_comm_data = calloc(1, sizeof(int));  /* non-null */

    *comm = (ncclComm_t)c;

    EMU_LOG_DEBUG("ncclCommInitRank: rank=%d nranks=%d dev=%d\n",
                  rank, nranks, c->cudaDev);
    return ncclSuccess;
}

ncclResult_t ncclCommInitAll(ncclComm_t *comm, int ndev,
                              const int *devlist)
{
    for (int i = 0; i < ndev; i++) {
        fake_nccl_comm_t *c = calloc(1, sizeof(fake_nccl_comm_t));
        if (!c) continue;

        c->rank   = i;
        c->nRanks = ndev;
        c->cudaDev = devlist ? devlist[i] : i;
        c->fake_comm_data = calloc(1, sizeof(int));

        comm[i] = (ncclComm_t)c;
    }

    EMU_LOG_DEBUG("ncclCommInitAll: ndev=%d\n", ndev);
    return ncclSuccess;
}

ncclResult_t ncclCommDestroy(ncclComm_t comm)
{
    if (!comm) return ncclSuccess;
    fake_nccl_comm_t *c = (fake_nccl_comm_t *)comm;
    free(c->fake_comm_data);
    free(c);
    return ncclSuccess;
}

ncclResult_t ncclCommCount(ncclComm_t comm, int *count)
{
    if (!comm || !count) return ncclSuccess;
    *count = ((fake_nccl_comm_t *)comm)->nRanks;
    return ncclSuccess;
}

ncclResult_t ncclCommCuDevice(ncclComm_t comm, int *device)
{
    if (!comm || !device) return ncclSuccess;
    *device = ((fake_nccl_comm_t *)comm)->cudaDev;
    return ncclSuccess;
}

ncclResult_t ncclCommUserRank(ncclComm_t comm, int *rank)
{
    if (!comm || !rank) return ncclSuccess;
    *rank = ((fake_nccl_comm_t *)comm)->rank;
    return ncclSuccess;
}

/* ------------------------------------------------------------------ */
/* Collective operations                                               */
/* ------------------------------------------------------------------ */

ncclResult_t ncclAllReduce(const void *sendbuff, void *recvbuff,
                           size_t count, ncclDataType_t datatype,
                           ncclRedOp_t op, ncclComm_t comm, void *stream)
{
    if (!comm) return ncclSuccess;
    fake_nccl_comm_t *c = (fake_nccl_comm_t *)comm;

    int64_t data_size_bytes = (int64_t)count * datatype_size(datatype);
    int device_id = c->cudaDev;
    /* NCCL typically uses stream=30+rank on real GPU */
    int stream_id = 30 + c->rank;

    char kernel_name[512];
    build_kernel_name(kernel_name, sizeof(kernel_name),
                      "AllReduce", op, 1, datatype);

    trace_write_collective("ALL_REDUCE", kernel_name,
                           data_size_bytes, device_id, stream_id);

    EMU_LOG_DEBUG("ncclAllReduce: rank=%d count=%zu dtype=%d op=%d "
                  "data_size=%lld kernel=%s\n",
                  c->rank, count, (int)datatype, (int)op,
                  (long long)data_size_bytes, kernel_name);
    return ncclSuccess;
}

ncclResult_t ncclAllGather(const void *sendbuff, void *recvbuff,
                           size_t sendcount, ncclDataType_t datatype,
                           ncclComm_t comm, void *stream)
{
    if (!comm) return ncclSuccess;
    fake_nccl_comm_t *c = (fake_nccl_comm_t *)comm;

    int64_t data_size_bytes = (int64_t)sendcount * datatype_size(datatype);
    int device_id = c->cudaDev;
    int stream_id = 30 + c->rank;

    char kernel_name[512];
    build_kernel_name(kernel_name, sizeof(kernel_name),
                      "AllGather", ncclSum, 0, datatype);

    trace_write_collective("ALL_GATHER", kernel_name,
                           data_size_bytes, device_id, stream_id);

    EMU_LOG_DEBUG("ncclAllGather: rank=%d sendcount=%zu dtype=%d "
                  "data_size=%lld kernel=%s\n",
                  c->rank, sendcount, (int)datatype,
                  (long long)data_size_bytes, kernel_name);
    return ncclSuccess;
}

ncclResult_t ncclReduceScatter(const void *sendbuff, void *recvbuff,
                                size_t recvcount, ncclDataType_t datatype,
                                ncclRedOp_t op, ncclComm_t comm,
                                void *stream)
{
    if (!comm) return ncclSuccess;
    fake_nccl_comm_t *c = (fake_nccl_comm_t *)comm;

    int64_t data_size_bytes = (int64_t)recvcount * datatype_size(datatype);
    int device_id = c->cudaDev;
    int stream_id = 30 + c->rank;

    char kernel_name[512];
    build_kernel_name(kernel_name, sizeof(kernel_name),
                      "ReduceScatter", op, 1, datatype);

    trace_write_collective("REDUCE_SCATTER", kernel_name,
                           data_size_bytes, device_id, stream_id);

    EMU_LOG_DEBUG("ncclReduceScatter: rank=%d recvcount=%zu dtype=%d op=%d "
                  "data_size=%lld kernel=%s\n",
                  c->rank, recvcount, (int)datatype, (int)op,
                  (long long)data_size_bytes, kernel_name);
    return ncclSuccess;
}

ncclResult_t ncclAllToAll(const void *sendbuff, void *recvbuff,
                          size_t count, ncclDataType_t datatype,
                          ncclComm_t comm, void *stream)
{
    if (!comm) return ncclSuccess;
    fake_nccl_comm_t *c = (fake_nccl_comm_t *)comm;

    /* count is the per-rank chunk; recvbuff holds count*nRanks elements.
     * Trace the per-rank chunk size (the unit each step transfers), matching
     * how AllGather traces sendcount. The ns-3 alltoall injector expands the
     * full N-rank exchange from this per-rank size and nRanks. */
    int64_t data_size_bytes = (int64_t)count * datatype_size(datatype);
    int device_id = c->cudaDev;
    int stream_id = 30 + c->rank;

    char kernel_name[512];
    build_kernel_name(kernel_name, sizeof(kernel_name),
                      "AllToAll", ncclSum, 0, datatype);

    trace_write_collective("ALL_TO_ALL", kernel_name,
                           data_size_bytes, device_id, stream_id);

    EMU_LOG_DEBUG("ncclAllToAll: rank=%d count=%zu nranks=%d dtype=%d "
                  "data_size=%lld kernel=%s\n",
                  c->rank, count, c->nRanks, (int)datatype,
                  (long long)data_size_bytes, kernel_name);
    return ncclSuccess;
}

ncclResult_t ncclBroadcast(const void *sendbuff, void *recvbuff,
                           size_t count, ncclDataType_t datatype,
                           int root, ncclComm_t comm, void *stream)
{
    if (!comm) return ncclSuccess;
    fake_nccl_comm_t *c = (fake_nccl_comm_t *)comm;

    int64_t data_size_bytes = (int64_t)count * datatype_size(datatype);
    int device_id = c->cudaDev;
    int stream_id = 30 + c->rank;

    char kernel_name[512];
    build_kernel_name(kernel_name, sizeof(kernel_name),
                      "Broadcast", ncclSum, 0, datatype);

    trace_write_collective("BROADCAST", kernel_name,
                           data_size_bytes, device_id, stream_id);

    EMU_LOG_DEBUG("ncclBroadcast: rank=%d count=%zu dtype=%d root=%d "
                  "data_size=%lld kernel=%s\n",
                  c->rank, count, (int)datatype, root,
                  (long long)data_size_bytes, kernel_name);
    return ncclSuccess;
}

ncclResult_t ncclReduce(const void *sendbuff, void *recvbuff,
                        size_t count, ncclDataType_t datatype,
                        ncclRedOp_t op, int root, ncclComm_t comm,
                        void *stream)
{
    if (!comm) return ncclSuccess;
    fake_nccl_comm_t *c = (fake_nccl_comm_t *)comm;

    int64_t data_size_bytes = (int64_t)count * datatype_size(datatype);
    int device_id = c->cudaDev;
    int stream_id = 30 + c->rank;

    char kernel_name[512];
    build_kernel_name(kernel_name, sizeof(kernel_name),
                      "Reduce", op, 1, datatype);

    trace_write_collective("REDUCE", kernel_name,
                           data_size_bytes, device_id, stream_id);

    EMU_LOG_DEBUG("ncclReduce: rank=%d count=%zu dtype=%d op=%d root=%d "
                  "data_size=%lld kernel=%s\n",
                  c->rank, count, (int)datatype, (int)op, root,
                  (long long)data_size_bytes, kernel_name);
    return ncclSuccess;
}

/* ------------------------------------------------------------------ */
/* Helper stubs                                                        */
/* ------------------------------------------------------------------ */

const char *ncclGetErrorString(ncclResult_t result)
{
    (void)result;
    return "ncclSuccess";
}

ncclResult_t ncclGetVersion(int *version)
{
    if (version) *version = 2705;  /* NCCL 2.27.5 */
    return ncclSuccess;
}

/* ------------------------------------------------------------------ */
/* P2P + group + comm-management stubs (broad coverage)                */
/* ------------------------------------------------------------------ */

ncclResult_t ncclSend(const void *sendbuff, size_t count,
                      ncclDataType_t datatype, int peer,
                      ncclComm_t comm, void *stream)
{
    if (!comm) return ncclSuccess;
    fake_nccl_comm_t *c = (fake_nccl_comm_t *)comm;
    int64_t data_size_bytes = (int64_t)count * datatype_size(datatype);
    char kernel_name[512];
    build_kernel_name(kernel_name, sizeof(kernel_name),
                      "Send", ncclSum, 0, datatype);
    trace_write_collective("SEND", kernel_name,
                           data_size_bytes, c->cudaDev, 30 + c->rank);
    return ncclSuccess;
}

ncclResult_t ncclRecv(void *recvbuff, size_t count,
                      ncclDataType_t datatype, int peer,
                      ncclComm_t comm, void *stream)
{
    if (!comm) return ncclSuccess;
    fake_nccl_comm_t *c = (fake_nccl_comm_t *)comm;
    int64_t data_size_bytes = (int64_t)count * datatype_size(datatype);
    char kernel_name[512];
    build_kernel_name(kernel_name, sizeof(kernel_name),
                      "Recv", ncclSum, 0, datatype);
    trace_write_collective("RECV", kernel_name,
                           data_size_bytes, c->cudaDev, 30 + c->rank);
    return ncclSuccess;
}

ncclResult_t ncclBcast(void *buff, size_t count, ncclDataType_t datatype,
                       int root, ncclComm_t comm, void *stream)
{
    if (!comm) return ncclSuccess;
    fake_nccl_comm_t *c = (fake_nccl_comm_t *)comm;
    int64_t data_size_bytes = (int64_t)count * datatype_size(datatype);
    char kernel_name[512];
    build_kernel_name(kernel_name, sizeof(kernel_name),
                      "Bcast", ncclSum, 0, datatype);
    trace_write_collective("BCAST", kernel_name,
                           data_size_bytes, c->cudaDev, 30 + c->rank);
    return ncclSuccess;
}

ncclResult_t ncclGroupStart(void) { return ncclSuccess; }
ncclResult_t ncclGroupEnd(void)   { return ncclSuccess; }

ncclResult_t ncclCommInitRankConfig(ncclComm_t *comm, int nranks,
                                    void *uniqueId, int rank, void *config)
{
    return ncclCommInitRank(comm, nranks, uniqueId, rank);
}

ncclResult_t ncclCommSplit(ncclComm_t comm, int color, int key,
                           ncclComm_t *newcomm, void *config)
{
    if (!newcomm) return ncclSuccess;
    fake_nccl_comm_t *c = (fake_nccl_comm_t *)malloc(sizeof(fake_nccl_comm_t));
    if (c) {
        c->rank = (comm) ? ((fake_nccl_comm_t *)comm)->rank : 0;
        c->nRanks = (comm) ? ((fake_nccl_comm_t *)comm)->nRanks : 1;
        c->cudaDev = (comm) ? ((fake_nccl_comm_t *)comm)->cudaDev : 0;
        c->fake_comm_data = (int *)1;
    }
    *newcomm = (ncclComm_t)c;
    return ncclSuccess;
}

ncclResult_t ncclCommAbort(ncclComm_t comm)      { (void)comm; return ncclSuccess; }
ncclResult_t ncclCommFinalize(ncclComm_t comm)   { (void)comm; return ncclSuccess; }
ncclResult_t ncclCommGetAsyncError(ncclComm_t comm, ncclResult_t *asyncError)
{
    if (asyncError) *asyncError = ncclSuccess;
    (void)comm;
    return ncclSuccess;
}

const char *ncclGetLastError(ncclComm_t comm) { (void)comm; return ""; }

ncclResult_t ncclMemAlloc(void **ptr, size_t size)
{
    if (!ptr) return ncclSuccess;
    *ptr = malloc(size ? size : 1);
    return *ptr ? ncclSuccess : ncclSuccess;  /* never report failure */
}

ncclResult_t ncclMemFree(void *ptr) { free(ptr); return ncclSuccess; }

ncclResult_t ncclRedOpCreatePreMulSum(void *op, void *scalar,
                                       ncclDataType_t datatype,
                                       int residence, ncclComm_t comm)
{
    (void)op; (void)scalar; (void)datatype; (void)residence; (void)comm;
    return ncclSuccess;
}

ncclResult_t ncclRedOpDestroy(int op, ncclComm_t comm)
{
    (void)op; (void)comm;
    return ncclSuccess;
}

ncclResult_t ncclCommRegister(ncclComm_t comm, void *buff, size_t size, void **handle)
{
    (void)comm; (void)buff; (void)size;
    if (handle) *handle = (void *)1;
    return ncclSuccess;
}

ncclResult_t ncclCommDeregister(ncclComm_t comm, void *handle)
{
    (void)comm; (void)handle;
    return ncclSuccess;
}

#pragma GCC visibility pop
