/*
 * Memory manager for CUDA emulator.
 * Tracks mmap-based CPU memory allocations used as fake GPU memory.
 */

#include "memory_manager.h"
#include <sys/mman.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#define MAX_ALLOCS 8192

static alloc_record_t g_allocs[MAX_ALLOCS];
static int g_num_allocs = 0;
static int g_initialized = 0;
static int g_accessible_mode = 0;  /* CUDA_EMULATOR_ACCESSIBLE_ALLOC */

void memory_manager_init(void) {
    if (g_initialized) return;
    g_initialized = 1;
    g_num_allocs = 0;
    memset(g_allocs, 0, sizeof(g_allocs));
    g_accessible_mode = getenv("CUDA_EMULATOR_ACCESSIBLE_ALLOC") != NULL;
}

void *memory_manager_alloc(size_t size, int device_id, alloc_type_t type) {
    if (!g_initialized) memory_manager_init();

    /* Override type if accessible mode is enabled */
    if (g_accessible_mode && type == ALLOC_VIRTUAL)
        type = ALLOC_REAL;

    void *ptr = mmap(NULL, size, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) {
        fprintf(stderr, "[EMU] mmap failed for %zu bytes\n", size);
        return NULL;
    }

    /* For virtual allocations, set PROT_NONE after touching pages */
    if (type == ALLOC_VIRTUAL) {
        /* Touch pages first so mmap actually allocates */
        memset(ptr, 0, size);
        mprotect(ptr, size, PROT_NONE);
    }

    if (g_num_allocs >= MAX_ALLOCS) {
        fprintf(stderr, "[EMU] allocation table full (%d)\n", MAX_ALLOCS);
        munmap(ptr, size);
        return NULL;
    }

    alloc_record_t *rec = &g_allocs[g_num_allocs++];
    rec->ptr = ptr;
    rec->size = size;
    rec->type = type;
    rec->device_id = device_id;

    return ptr;
}

void memory_manager_free(void *ptr) {
    if (!ptr) return;
    for (int i = 0; i < g_num_allocs; i++) {
        if (g_allocs[i].ptr == ptr) {
            munmap(ptr, g_allocs[i].size);
            g_allocs[i] = g_allocs[g_num_allocs - 1];
            g_num_allocs--;
            return;
        }
    }
    /* Not in our table — might be host memory, ignore */
}

alloc_record_t *memory_manager_lookup(void *ptr) {
    for (int i = 0; i < g_num_allocs; i++) {
        alloc_record_t *r = &g_allocs[i];
        if (ptr >= r->ptr && ptr < (char*)r->ptr + r->size)
            return r;
    }
    return NULL;
}

int memory_manager_is_virtual(void *ptr) {
    alloc_record_t *r = memory_manager_lookup(ptr);
    return r && r->type == ALLOC_VIRTUAL;
}

int memory_manager_make_accessible(void *ptr) {
    alloc_record_t *r = memory_manager_lookup(ptr);
    if (!r) return -1;
    if (r->type == ALLOC_REAL) return 0;
    mprotect(r->ptr, r->size, PROT_READ | PROT_WRITE);
    r->type = ALLOC_REAL;
    return 0;
}

size_t memory_manager_total_allocated(void) {
    size_t total = 0;
    for (int i = 0; i < g_num_allocs; i++)
        total += g_allocs[i].size;
    return total;
}