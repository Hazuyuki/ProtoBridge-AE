/*
 * Trace writer for CUDA emulator.
 * Writes kernel/NCCL metadata to JSONL trace file for comparison with nsys.
 * Format: one JSON object per line, canonical metadata format (no time fields).
 */

#ifndef TRACE_WRITER_H
#define TRACE_WRITER_H

#include <stdint.h>

/* Initialize trace writer — creates /tmp/emulator_trace_{pid}.jsonl */
void trace_writer_init(void);

/* Write a compute kernel operation */
void trace_write_kernel(const char *kernel_name, int device_id, int stream_id,
                        int gridX, int gridY, int gridZ,
                        int blockX, int blockY, int blockZ);

/* Write a collective (NCCL) operation */
void trace_write_collective(const char *op_type, const char *kernel_name,
                            int64_t data_size_bytes, int device_id, int stream_id);

/* Write a cuBLAS GEMM operation */
void trace_write_gemm(const char *gemm_type, int m, int n, int k,
                      int dtype, int device_id, int stream_id);

/* Close trace file */
void trace_writer_close(void);

/* Get the trace file path */
const char *trace_writer_get_path(void);

#endif