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

typedef struct {
    const int32_t *data;
    uint64_t len;
    uint64_t z;
} cp_plane_i32;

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
/* Resident ZYX volumes. All lengths are element counts. */
int32_t cp_v1_minimum_volume_u16(uint64_t depth, uint64_t height, uint64_t width,
    const uint16_t *src, uint64_t len, uint16_t *dst, uint64_t dst_len);
int32_t cp_v1_resize_volume_f32(uint64_t depth, uint64_t height, uint64_t width,
    const float *src, uint64_t len, uint64_t od, uint64_t oh, uint64_t ow,
    uint8_t linear, float *dst, uint64_t dst_len);
int32_t cp_v1_correlate_volume_f32(uint64_t depth, uint64_t height, uint64_t width,
    const float *src, uint64_t len, uint64_t kd, uint64_t kh, uint64_t kw,
    const float *weights, uint64_t count, float *dst, uint64_t dst_len);
/* reflect = 0 for zero exterior or 1 for half-sample reflection. */
int32_t cp_v1_median_volume_u8(uint64_t depth, uint64_t height, uint64_t width,
    const uint8_t *src, uint64_t len, uint32_t radius, uint8_t reflect,
    uint8_t *dst, uint64_t dst_len, uint8_t *scratch, uint64_t scratch_len);
int32_t cp_v1_median_volume_u16(uint64_t depth, uint64_t height, uint64_t width,
    const uint16_t *src, uint64_t len, uint32_t radius, uint8_t reflect,
    uint16_t *dst, uint64_t dst_len, uint16_t *scratch, uint64_t scratch_len);
int32_t cp_v1_median_volume_i32(uint64_t depth, uint64_t height, uint64_t width,
    const int32_t *src, uint64_t len, uint32_t radius, uint8_t reflect,
    int32_t *dst, uint64_t dst_len, int32_t *scratch, uint64_t scratch_len);
int32_t cp_v1_median_volume_f32(uint64_t depth, uint64_t height, uint64_t width,
    const float *src, uint64_t len, uint32_t radius, uint8_t reflect,
    float *dst, uint64_t dst_len, float *scratch, uint64_t scratch_len);
/* sigma and optional radii in ZYX order. NULL radii select default support. */
int32_t cp_v1_gaussian_volume_u16(uint64_t depth, uint64_t height, uint64_t width,
    const uint16_t *src, uint64_t len, const double sigma[3], const uint64_t radius[3],
    uint16_t *dst, uint64_t dst_len, uint16_t *scratch, uint64_t scratch_len);
int32_t cp_v1_gaussian_volume_f32(uint64_t depth, uint64_t height, uint64_t width,
    const float *src, uint64_t len, const double sigma[3], const uint64_t radius[3],
    float *dst, uint64_t dst_len, float *scratch, uint64_t scratch_len);
int32_t cp_v1_maximum_slabs_u16(uint64_t depth, uint64_t height, uint64_t width, uint64_t z_start,
                               const cp_plane_u16 *slabs, uint64_t count,
                               uint16_t *dst, uint64_t dst_len);
/* StackProcessing Gaussian. Use (0,0) for default or (1,odd length).
   Query with NULL,0 for info = {identity, radius, count}. A second call
   with count floats fills active taps. Identity has no taps. */
int32_t cp_v1_plan_gaussian_axis(double sigma, uint8_t has_window, uint32_t window_size,
                                 float *taps, uint64_t len, uint64_t info[3]);
/* Axis contract in spec/operations/axis-pass.md. This arithmetic is
   distinct from fixed-plane convolution. pair = {first Z, plane count}. */
enum { CP_AXIS_X = 0, CP_AXIS_Y = 1, CP_AXIS_Z = 2, CP_MAX_AXIS_TAPS = 63 };
int32_t cp_v1_axis_range(uint64_t depth, uint64_t z, int32_t axis, uint64_t count, uint64_t pair[2]);
int32_t cp_v1_convolve_axis_f32(uint64_t depth, uint64_t height, uint64_t width, uint64_t z,
    const cp_plane_f32 *planes, uint64_t count, int32_t axis, const float *taps, uint64_t n,
    float *dst, uint64_t len);
int32_t cp_v1_convolve_axis_u16(uint64_t depth, uint64_t height, uint64_t width, uint64_t z,
    const cp_plane_u16 *planes, uint64_t count, int32_t axis, const float *taps, uint64_t n,
    uint16_t *dst, uint64_t len);

/* One full XY plane. triple = {first Z, plane count, scratch elements}.
   Submit the exact clipped interval. Writable spans are mutually disjoint
   and disjoint from descriptors and samples. Float32 uses total order. */
enum { CP_MAX_MEDIAN_RADIUS = 31 };
/* Shape-aware scratch omits singleton axes. Depth-only returns an upper bound. */
int32_t cp_v1_median_requirements_for(uint64_t depth, uint64_t height, uint64_t width,
    uint64_t z, uint32_t radius, uint64_t triple[3]);
int32_t cp_v1_median_requirements(uint64_t depth, uint64_t z, uint32_t radius, uint64_t triple[3]);
int32_t cp_v1_median_u8(uint64_t depth, uint64_t height, uint64_t width, uint64_t z,
    const cp_plane_u8 *planes, uint64_t count, uint32_t radius,
    uint8_t *dst, uint64_t len, uint8_t *scratch, uint64_t scratch_len);
int32_t cp_v1_median_u16(uint64_t depth, uint64_t height, uint64_t width, uint64_t z,
    const cp_plane_u16 *planes, uint64_t count, uint32_t radius,
    uint16_t *dst, uint64_t len, uint16_t *scratch, uint64_t scratch_len);
int32_t cp_v1_median_i32(uint64_t depth, uint64_t height, uint64_t width, uint64_t z,
    const cp_plane_i32 *planes, uint64_t count, uint32_t radius,
    int32_t *dst, uint64_t len, int32_t *scratch, uint64_t scratch_len);
int32_t cp_v1_median_f32(uint64_t depth, uint64_t height, uint64_t width, uint64_t z,
    const cp_plane_f32 *planes, uint64_t count, uint32_t radius,
    float *dst, uint64_t len, float *scratch, uint64_t scratch_len);

/* Pointwise calls use equal active lengths. Minimum and maximum select
   the right operand on ties and unordered pairs. Scalar left is 0 or 1. */
enum { CP_ADD = 0, CP_SUBTRACT = 1, CP_MULTIPLY = 2, CP_DIVIDE_IEEE = 3, CP_MINIMUM = 4, CP_MAXIMUM = 5 };
enum { CP_ABS = 0, CP_SQUARE = 1, CP_SQRT = 2, CP_LOG = 3, CP_SHIFT_SCALE = 4, CP_CLAMP = 5 };
enum { CP_EQ = 0, CP_NE = 1, CP_LT = 2, CP_LE = 3, CP_GT = 4, CP_GE = 5 };
int32_t cp_v1_arithmetic_f32(int32_t op, const float *a, uint64_t na, const float *b,
    uint64_t nb, float *dst, uint64_t len);
int32_t cp_v1_scalar_f32(int32_t op, int32_t left, float value, const float *src, uint64_t n,
    float *dst, uint64_t len);
int32_t cp_v1_unary_f32(int32_t op, const float *src, uint64_t n, float p, float q,
    float *dst, uint64_t len);
int32_t cp_v1_compare_f32(int32_t op, const float *a, uint64_t na, const float *b, uint64_t nb,
    uint8_t *dst, uint64_t len);
int32_t cp_v1_compare_u8(int32_t op, const uint8_t *a, uint64_t na, const uint8_t *b, uint64_t nb,
    uint8_t *dst, uint64_t len);
int32_t cp_v1_compare_u16(int32_t op, const uint16_t *a, uint64_t na, const uint16_t *b, uint64_t nb,
    uint8_t *dst, uint64_t len);
int32_t cp_v1_range_f32(const float *src, uint64_t n, float lo, float hi, uint8_t *dst, uint64_t len);
int32_t cp_v1_threshold_u8(const uint8_t *src, uint64_t n, uint8_t level, uint8_t *dst, uint64_t len);
int32_t cp_v1_cast_f32_u8(const float *src, uint64_t n, uint8_t *dst, uint64_t len);
int32_t cp_v1_cast_f32_u16(const float *src, uint64_t n, uint16_t *dst, uint64_t len);
int32_t cp_v1_cast_u8_f32(const uint8_t *src, uint64_t n, float *dst, uint64_t len);
int32_t cp_v1_cast_u16_f32(const uint16_t *src, uint64_t n, float *dst, uint64_t len);

/* Keep partials private to the worker. Merge in source order. */
typedef struct {
    uint64_t count;
    double minimum, maximum, sum, mean, centered;
} cp_statistics;
typedef struct {
    uint64_t count;
    double x, y, z, xx, xy, xz, yy, yz, zz;
} cp_moments3;
enum { CP_PROJ_IDENTITY = 0, CP_PROJ_ABS = 1, CP_PROJ_SQUARE = 2,
       CP_PROJ_SQRT_ABS = 3, CP_PROJ_LOG_ABS = 4 };
int32_t cp_v1_stats_f32(const float *src, uint64_t n, cp_statistics *dst);
int32_t cp_v1_stats_merge(const cp_statistics *a, const cp_statistics *b, cp_statistics *dst);
int32_t cp_v1_histogram_u8(const uint8_t *src, uint64_t n, uint64_t *bins, uint64_t len);
int32_t cp_v1_histogram_i8(const int8_t *src, uint64_t n, uint64_t *bins, uint64_t len);
int32_t cp_v1_histogram_u16(const uint16_t *src, uint64_t n, uint64_t *bins, uint64_t len);
int32_t cp_v1_histogram_i16(const int16_t *src, uint64_t n, uint64_t *bins, uint64_t len);
int32_t cp_v1_merge_counts(uint64_t *counts, uint64_t len, const uint64_t *partial, uint64_t n);
int32_t cp_v1_projection_f32(const float *src, uint64_t n, int32_t op, float *sum, uint64_t len);
int32_t cp_v1_moments3_update(cp_moments3 *state, const float *x, uint64_t nx, const float *y,
    uint64_t ny, const float *z, uint64_t nz);
int32_t cp_v1_covariance3(const cp_moments3 *state, double *rows, uint64_t len);
#ifdef __cplusplus
}
#endif
#endif
