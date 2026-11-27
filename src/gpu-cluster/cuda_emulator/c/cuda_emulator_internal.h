/*
 * Internal header for CUDA emulator C intercept files.
 */

#ifndef CUDA_EMULATOR_INTERNAL_H
#define CUDA_EMULATOR_INTERNAL_H

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>
#include <dlfcn.h>
#include <sys/types.h>

#include "memory_manager.h"
#include "trace_writer.h"

/* Emulator logging */
#define EMU_LOG_DEBUG(fmt, ...) \
    do { if (getenv("CUDA_EMULATOR_DEBUG")) fprintf(stderr, "[EMU] " fmt, __VA_ARGS__); } while(0)

#define EMU_LOG(fmt, ...) fprintf(stderr, "[EMU] " fmt, __VA_ARGS__)

#endif