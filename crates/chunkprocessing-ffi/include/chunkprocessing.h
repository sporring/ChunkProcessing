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

enum { CP_OK = 0, CP_INVALID = 1, CP_OVERLAP = 2, CP_PANIC = 3 };
uint32_t cp_v1_abi(void); /* returns 1 */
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
#ifdef __cplusplus
}
#endif
#endif
