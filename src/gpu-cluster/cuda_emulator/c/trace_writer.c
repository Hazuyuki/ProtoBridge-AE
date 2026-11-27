/*
 * Trace writer for CUDA emulator.
 * Writes kernel/NCCL metadata to JSONL trace file.
 */

#include "trace_writer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/types.h>

static FILE *g_trace_file = NULL;
static char g_trace_path[256];

void trace_writer_init(void) {
    if (g_trace_file) return;

    snprintf(g_trace_path, sizeof(g_trace_path),
             "/tmp/emulator_trace_%d.jsonl", getpid());

    g_trace_file = fopen(g_trace_path, "w");
    if (!g_trace_file) {
        fprintf(stderr, "[EMU] Failed to open trace file %s\n", g_trace_path);
        return;
    }

    /* Write metadata header */
    fprintf(g_trace_file, "{\"source\":\"emulator_ldpreload\",\"pid\":%d}\n", getpid());
    fflush(g_trace_file);
}

void trace_write_kernel(const char *kernel_name, int device_id, int stream_id,
                        int gridX, int gridY, int gridZ,
                        int blockX, int blockY, int blockZ) {
    if (!g_trace_file) trace_writer_init();

    /* Escape kernel_name for JSON (handle special chars) */
    char escaped[1024];
    const char *src = kernel_name;
    char *dst = escaped;
    while (*src && dst < escaped + sizeof(escaped) - 2) {
        if (*src == '"' || *src == '\\') {
            *dst++ = '\\';
            *dst++ = *src++;
        } else if (*src == '\n') {
            *dst++ = '\\';
            *dst++ = 'n';
            src++;
        } else {
            *dst++ = *src++;
        }
    }
    *dst = '\0';

    fprintf(g_trace_file,
        "{\"op_type\":\"GPU_KERNEL\",\"category\":\"compute\","
        "\"kernel_name\":\"%s\",\"data_size_bytes\":0,"
        "\"layer_name\":\"\",\"device_id\":%d,\"stream_id\":%d,"
        "\"grid\":\"%dx%dx%d\",\"block\":\"%dx%dx%d\"}\n",
        escaped, device_id, stream_id,
        gridX, gridY, gridZ, blockX, blockY, blockZ);
    fflush(g_trace_file);
}

void trace_write_collective(const char *op_type, const char *kernel_name,
                            int64_t data_size_bytes, int device_id, int stream_id) {
    if (!g_trace_file) trace_writer_init();

    fprintf(g_trace_file,
        "{\"op_type\":\"%s\",\"category\":\"collective\","
        "\"kernel_name\":\"%s\",\"data_size_bytes\":%lld,"
        "\"layer_name\":\"\",\"device_id\":%d,\"stream_id\":%d,"
        "\"grid\":\"1x1x1\",\"block\":\"512x1x1\"}\n",
        op_type, kernel_name, (long long)data_size_bytes,
        device_id, stream_id);
    fflush(g_trace_file);
}

void trace_write_gemm(const char *gemm_type, int m, int n, int k,
                      int dtype, int device_id, int stream_id) {
    if (!g_trace_file) trace_writer_init();

    /* Compute data size: output = m*n elements, type-dependent */
    int64_t elem_size = 2;  /* bf16 default */
    if (dtype == 0) elem_size = 4;   /* CUDA_R_32F */
    if (dtype == 1) elem_size = 8;   /* CUDA_R_64F */
    if (dtype == 2) elem_size = 2;   /* CUDA_R_16F */
    if (dtype == 3) elem_size = 2;   /* CUDA_R_16BF */
    int64_t data_size = (int64_t)m * (int64_t)n * elem_size;

    /* Generate a canonical kernel_name that describes the GEMM */
    fprintf(g_trace_file,
        "{\"op_type\":\"GPU_KERNEL\",\"category\":\"compute\","
        "\"kernel_name\":\"cublasGemmEx_m%d_n%d_k%d_dtype%d\","
        "\"data_size_bytes\":%lld,"
        "\"layer_name\":\"\",\"device_id\":%d,\"stream_id\":%d,"
        "\"grid\":\"1x1x1\",\"block\":\"1x1x1\"}\n",
        m, n, k, dtype, data_size,
        device_id, stream_id);
    fflush(g_trace_file);
}

void trace_writer_close(void) {
    if (g_trace_file) {
        fclose(g_trace_file);
        g_trace_file = NULL;
    }
}

const char *trace_writer_get_path(void) {
    return g_trace_path;
}