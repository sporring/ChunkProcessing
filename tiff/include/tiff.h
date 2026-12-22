/* Private v1. Non-null live exclusive handles. UTF-8 paths, NUL terminated.
   No overlapping objects. Caller retains ownership of every buffer.
   finish/abort consume writer even on failure. close consumes reader.
   Last error text is thread-local until next call. */
#pragma once
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct { uint32_t width,height,bits,format,channels; } cp_tiff_layout;
typedef struct { uint32_t xn,xd,yn,yd,unit; } cp_tiff_resolution;
typedef struct { uint32_t variant,byteorder,compression,rows; cp_tiff_resolution resolution; uint32_t deflate_level; } cp_tiff_options;
typedef struct { uint64_t pages,bytes,big; } cp_tiff_finished;
typedef struct {
    cp_tiff_layout layout;
    cp_tiff_resolution resolution;
    uint32_t big,byteorder,compression,photometric,planar,orientation,predictor,
             rows,tile_width,tile_height,flags,status;
    uint64_t bytes,description_bytes,encoded_max,decoded_max;
    double spacing,scale_x,scale_y,scale_z;
} cp_tiff_info;
/* flags bits 0..9: explicit orientation, planar, format, description, subIFDs,
   reduced, direct candidate, resolution unit, compression, photometric.
   Unavailable spacing/scale = NaN. status = read eligibility.
   0 OK, 1 invalid, 2 unsupported, 3 limit, 4 I/O, 5 exists,
   6 format/codec, 7 state, 8 panic. */
const char *cp_tiff_v1_error(void);
int cp_tiff_v1_open(const char*,uint64_t page_limit,uint64_t block_limit,uint32_t tiles,void**,uint64_t *pages);
int cp_tiff_v1_info(void*,uint64_t,cp_tiff_info*);
int cp_tiff_v1_description(void*,uint64_t,uint8_t*,size_t);
int cp_tiff_v1_read(void*,uint64_t,cp_tiff_layout,uint8_t*,size_t);
int cp_tiff_v1_close(void*);
int cp_tiff_v1_create(const char*,cp_tiff_options,void**);
/* Exclusive, immediately visible file in a private directory.
   Caller cleans up partial files, even after abort or failure. */
int cp_tiff_v1_create_direct(const char*,cp_tiff_options,void**);
int cp_tiff_v1_write(void*,cp_tiff_layout,const uint8_t*,size_t,const uint8_t *description,size_t);
int cp_tiff_v1_finish(void*,cp_tiff_finished*);
int cp_tiff_v1_abort(void*);
#ifdef __cplusplus
}
#endif
