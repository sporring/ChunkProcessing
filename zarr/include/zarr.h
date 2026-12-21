/* Private v1 ABI. Caller owns native-order blocks. No concurrent close.
   Nullable open result. Transfers return zero on success or -1 on failure.
   Non-null aligned index and active buffers must remain live and disjoint
   throughout each call. JSON and dtype borrowed until close. */
#pragma once
#include <stdint.h>
#include <stddef.h>

typedef struct cp_zarr cp_zarr;
typedef struct {
    uint64_t shape[5], chunks[5];
    uint8_t fill[16];
    uint32_t rank, item_bytes, direct;
    size_t chunk_bytes;
    const char *dtype;
    size_t dtype_len;
    const char *json;
    size_t json_len;
} cp_zarr_info;
cp_zarr *cp_zarr_v1_open(const char *utf8, uint32_t access, size_t limit, cp_zarr_info *out);
int32_t cp_zarr_v1_read(const cp_zarr *, const uint64_t *, size_t rank, uint8_t *, size_t bytes);
int32_t cp_zarr_v1_write(const cp_zarr *, const uint64_t *, size_t rank, const uint8_t *, size_t bytes);
/* Dense logical array, native C order. skip_fill must be 0 or 1. */
int32_t cp_zarr_v1_read_volume(const cp_zarr *, uint8_t *, size_t bytes);
int32_t cp_zarr_v1_write_volume(const cp_zarr *, const uint8_t *, size_t bytes, uint32_t skip_fill);
void cp_zarr_v1_close(cp_zarr *);
/* Thread-local, valid until the next failure or thread exit. */
const char *cp_zarr_v1_error(void);
