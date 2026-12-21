/* Private v1. UTF-8 paths, 0-based regions. Caller owns live, aligned,
   nonoverlapping descriptors and active data for the duration of a call.
   Handles survive finish and require exactly one close. Do not race close. */
#pragma once
#include <stdint.h>
#include <stddef.h>

typedef struct cp_hdf5 cp_hdf5;
typedef struct {
    uint64_t shape[5], chunks[5]; /* all zero chunks for contiguous */
    uint32_t rank, dtype; /* 1..10 = u8,i8,u16,i16,u32,i32,u64,i64,f32,f64 */
} cp_hdf5_info;
typedef struct {
    uint64_t start[5], count[5];
    uint32_t rank, dtype;
} cp_hdf5_region;
cp_hdf5 *cp_hdf5_v1_open(const char *, const char *, size_t limit, cp_hdf5_info *);
cp_hdf5 *cp_hdf5_v1_create(const char *, const char *, size_t limit, const cp_hdf5_info *,
                           uint32_t deflate, uint32_t shuffle, uint32_t sync);
int32_t cp_hdf5_v1_read(const cp_hdf5 *, const cp_hdf5_region *, void *, size_t bytes);
int32_t cp_hdf5_v1_write(const cp_hdf5 *, const cp_hdf5_region *, const void *, size_t bytes);
int32_t cp_hdf5_v1_finish(const cp_hdf5 *);
void cp_hdf5_v1_close(cp_hdf5 *);
/* Open/create return NULL on failure. Other errors return -1. Message
   valid on calling thread until next failure or thread exit. */
const char *cp_hdf5_v1_error(void);
