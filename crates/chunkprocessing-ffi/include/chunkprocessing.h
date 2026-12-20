#ifndef CHUNKPROCESSING_H
#define CHUNKPROCESSING_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Private v1 prototype, 64-bit C calling convention. All lengths are element
   counts. Caller guarantees live, aligned, native-endian, contiguous arrays
   throughout each call, exclusive output and immutable input. No retention. */
typedef struct {
    const float *data;
    uint64_t len;
    uint64_t z;
} cp_plane_f32;
typedef struct {
    const uint16_t *data;
    uint64_t len;
    uint64_t z;
} cp_plane_u16;

typedef struct {
    const uint8_t *data;
    uint64_t len;
    uint64_t z;
} cp_plane_u8;

enum { CP_OK = 0, CP_INVALID = 1, CP_OVERLAP = 2, CP_PANIC = 3 };
uint32_t cp_v1_abi(void); /* returns 1 */
/* 27 bytes: count then 13 (before,after) pairs. */
int32_t cp_v1_binary_plan(uint32_t radius, uint8_t *plan, uint64_t len);
int32_t cp_v1_binary_line(uint32_t radius, uint32_t index, uint8_t erode,
    uint64_t depth, uint64_t height, uint64_t width, uint64_t z,
    const cp_plane_u8 *planes, uint64_t count, uint8_t *dst, uint64_t len);
int32_t cp_v1_rgb_map(const uint8_t *src, uint64_t len, const uint8_t *table,
    uint64_t entries, uint8_t *dst, uint64_t dst_len);
int32_t cp_v1_rgb_split(const uint8_t *src, uint64_t len, uint8_t *r, uint64_t nr,
    uint8_t *g, uint64_t ng, uint8_t *b, uint64_t nb);
int32_t cp_v1_rgb_join(const uint8_t *r, uint64_t nr, const uint8_t *g, uint64_t ng,
    const uint8_t *b, uint64_t nb, uint8_t *dst, uint64_t len);
int32_t cp_v1_magnitude_f32(const float *x, uint64_t nx, const float *y, uint64_t ny,
    const float *z, uint64_t nz, float *dst, uint64_t len);
/* Equal nonzero pixel counts. Inputs may repeat. All outputs are disjoint.
   Difference is (a != 0 && b == 0). Not tests zero. Both emit 0 or 1. */
enum { CP_AND = 0, CP_OR = 1, CP_XOR = 2, CP_DIFFERENCE = 3 };
int32_t cp_v1_logic_u8(int32_t op, const uint8_t *a, uint64_t na,
    const uint8_t *b, uint64_t nb, uint8_t *dst, uint64_t len);
int32_t cp_v1_not_u8(const uint8_t *src, uint64_t count, uint8_t *dst, uint64_t len);
int32_t cp_v1_squared_magnitude_f32(const float *x, uint64_t nx, const float *y, uint64_t ny,
    const float *z, uint64_t nz, float *dst, uint64_t len);
/* rows contains exactly nine weights in row-major order. */
int32_t cp_v1_project3_f32(const float *x, uint64_t nx, const float *y, uint64_t ny,
    const float *z, uint64_t nz, const float *rows, uint64_t nr, float *a, uint64_t na,
    float *b, uint64_t nb, float *c, uint64_t nc);
/* Radius one in ZYX. Supply exactly z-1 through z+1 clipped at volume ends. */
int32_t cp_v1_maximum_u16(uint64_t depth, uint64_t height, uint64_t width, uint64_t z,
                           const cp_plane_u16 *planes, uint64_t count,
                           uint16_t *dst, uint64_t dst_len);
/* inclusive = 0 for >, 1 for >=. Output bytes are 0 or 1. */
int32_t cp_v1_threshold(const uint16_t *src, uint64_t len, uint16_t level,
                        uint8_t inclusive, uint8_t *dst, uint64_t dst_len);
/* One XY output at global z. Planes in increasing Z, clipped at domain ends.
   Weights in ZYX sampling order, X fastest. Odd kernel sizes, kz <= 11. */
int32_t cp_v1_convolve(uint64_t depth, uint64_t height, uint64_t width, uint64_t z,
                       const cp_plane_f32 *planes, uint64_t count,
                       uint64_t kz, uint64_t ky, uint64_t kx,
                       const float *weights, uint64_t weight_count,
                       float *dst, uint64_t dst_len);
/* Same geometry. Fused Float32 accumulation, nearest-even saturation. */
int32_t cp_v1_convolve_u16(uint64_t depth, uint64_t height, uint64_t width, uint64_t z,
                       const cp_plane_u16 *planes, uint64_t count,
                       uint64_t kz, uint64_t ky, uint64_t kx,
                       const float *weights, uint64_t weight_count,
                       uint16_t *dst, uint64_t dst_len);
/* Dense full volume or a group of full XY outputs starting at z_start.
   Each slab contains len/(height*width) adjacent planes from its global z. */
int32_t cp_v1_maximum_volume_u16(uint64_t depth, uint64_t height, uint64_t width,
                                const uint16_t *src, uint64_t len, uint16_t *dst, uint64_t dst_len);
int32_t cp_v1_maximum_slabs_u16(uint64_t depth, uint64_t height, uint64_t width, uint64_t z_start,
                               const cp_plane_u16 *slabs, uint64_t count,
                               uint16_t *dst, uint64_t dst_len);
#ifdef __cplusplus
}
#endif
#endif
