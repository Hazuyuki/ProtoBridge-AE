/*
 * Memory manager for CUDA emulator.
 * Tracks mmap-based CPU memory allocations used as fake GPU memory.
 * Supports two modes: ALLOC_VIRTUAL (PROT_NONE, inaccessible) and
 * ALLOC_REAL (PROT_READ|PROT_WRITE, accessible for cuBLAS random fills).
 */

#ifndef MEMORY_MANAGER_H
#define MEMORY_MANAGER_H

#include <stddef.h>
#include <stdint.h>

typedef enum {
    ALLOC_VIRTUAL = 0,  /* PROT_NONE — can't read/write */
    ALLOC_REAL    = 1,  /* PROT_READ|PROT_WRITE — accessible CPU memory */
} alloc_type_t;

typedef struct {
    void *ptr;           /* mmap'd address */
    size_t size;         /* allocation size */
    alloc_type_t type;   /* virtual or real */
    int device_id;       /* fake GPU device */
} alloc_record_t;

/* Initialize the memory manager (call once per process) */
void memory_manager_init(void);

/* Allocate fake GPU memory: mmap returns CPU address */
void *memory_manager_alloc(size_t size, int device_id, alloc_type_t type);

/* Free fake GPU memory: munmap */
void memory_manager_free(void *ptr);

/* Look up an allocation record by address (returns NULL if not found) */
alloc_record_t *memory_manager_lookup(void *ptr);

/* Check if address is in a virtual (PROT_NONE) allocation */
int memory_manager_is_virtual(void *ptr);

/* Make a virtual allocation accessible (mprotect PROT_READ|PROT_WRITE) */
int memory_manager_make_accessible(void *ptr);

/* Get total allocated bytes */
size_t memory_manager_total_allocated(void);

#endif