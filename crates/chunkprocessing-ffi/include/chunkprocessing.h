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

typedef struct {
    const uint64_t *data;
    uint64_t len;
    uint64_t z;
} cp_plane_u64;

typedef struct {
    const int64_t *data;
    uint64_t len;
    uint64_t z;
} cp_plane_i64;

typedef struct {
    const int8_t *data;
    uint64_t len;
    uint64_t z;
} cp_plane_i8;

typedef struct {
    const int16_t *data;
    uint64_t len;
    uint64_t z;
} cp_plane_i16;

enum { CP_OK = 0, CP_INVALID = 1, CP_OVERLAP = 2, CP_PANIC = 3, CP_OVERFLOW = 4 };
uint32_t cp_v1_abi(void); /* require exact generation 3 */
uint32_t cp_v1_api_revision(void); /* cumulative numerical contract, currently 11 */

/* Region calls use byte counts in cp_loan and element counts in the owner
   table. For a volume set count=0 and supply src. Otherwise leave src empty
   and describe full-XY slabs with global Z coordinates, plus 8-byte aligned
   metadata from cp_v1_region_bytes. Planar row operations encode [H,1,W]
   with first Y in z. Ordinary dense single-plane promotion uses [1,H,W].
   For field operations weights and metadata carry optional read-only fields.
   Zero unused fields. See spec/bindings.md. */
typedef struct { void *data; uint64_t bytes; } cp_loan;
enum cp_region_op {
    CP_REGION_RESIZE = 1,
    CP_REGION_MINIMUM = 2,
    CP_REGION_MAXIMUM = 3,
    CP_REGION_MEDIAN = 4,
    CP_REGION_GAUSSIAN = 5,
    CP_REGION_THRESHOLD = 6,
    CP_REGION_LABEL = 7,
    CP_REGION_CROP = 8,
    CP_REGION_AFFINE = 9,
    CP_REGION_CONVOLVE = 10,
    CP_REGION_CORRELATE = 11,
    CP_REGION_DERIVATIVE = 12,
    CP_REGION_SOBEL = 13,
    CP_REGION_GRADIENT = 14,
    CP_REGION_HESSIAN = 15,
    CP_REGION_LAPLACIAN = 16,
    CP_REGION_TENSOR = 17,
    CP_REGION_DISTANCE = 18,
    CP_REGION_EDIT = 19,
    CP_REGION_TENSOR_LENGTH = 20,
    CP_REGION_CONVOLVE_AXIS = 21,
    CP_REGION_ANALYSIS = 22,
    CP_REGION_GAUSSIAN_PARTIAL = 23,
    CP_REGION_MEDIAN_PROPAGATE = 24,
    CP_REGION_SOBEL2 = 25,
    CP_REGION_GRADIENT2 = 26,
    CP_REGION_HESSIAN2 = 27,
    CP_REGION_LAPLACIAN2 = 28,
    CP_REGION_TENSOR2 = 29,
    CP_REGION_TENSOR_LENGTH2 = 30,
    CP_REGION_DISTANCE2 = 31,
    CP_REGION_EDIT2 = 32,
    CP_REGION_STATIONARY2 = 33,
    CP_REGION_HESSIAN_AT2 = 34,
    CP_REGION_FAST2 = 35,
    CP_REGION_SCALE2 = 36,
    CP_REGION_FAST3 = 37,
    CP_REGION_SCALE3 = 38,
    CP_REGION_MAGNITUDE2 = 39,
    CP_REGION_SQUARED2 = 40,
    CP_REGION_DOT2 = 41,
    CP_REGION_PROJECT2 = 42,
    CP_REGION_HARRIS2 = 43,
    CP_REGION_FORSTNER2 = 44,
    CP_REGION_BOX = 45,
    CP_REGION_EDT2 = 46,
    CP_REGION_EDT3 = 47,
    CP_REGION_BOX2 = 48,
    CP_REGION_AFFINE2 = 49,
    CP_REGION_DISK = 50,
    CP_REGION_RECTANGLE2 = 51,
    CP_REGION_NEIGHBORHOOD2 = 52,
    CP_REGION_PARTIAL2 = 53,
    CP_REGION_BOXES2 = 54
};
typedef struct {
    uint64_t shape[3], kind, op; /* u8,i8,u16,i16,u32,i32,f32,f64,u64,i64,mask = 1..11 */
    cp_loan src;
    const cp_plane_u8 *owners;
    uint64_t count;
    cp_loan metadata;
    uint64_t output[3], z;
    cp_loan dst[6], work[3], weights;
    uint64_t arg[3];
    double real[12];
} cp_region;

uint64_t cp_v1_region_bytes(uint64_t count);
int64_t cp_v1_region(const cp_region *call); /* result or negated status */

/* Six XX,XY,XZ,YY,YZ,ZZ inputs. All spans have n active Float32 samples.
   Exclusive outputs in descending value order followed by XYZ vectors. */
int32_t cp_v1_symmetric_eigenvalues3_f32(const float *const a[6], float *const out[3], uint64_t n);
int32_t cp_v1_symmetric_eigenvector3_f32(const float *const a[6], float *const out[3], uint64_t n, int32_t index);
int32_t cp_v1_symmetric_eigensystem3_f32(const float *const a[6], float *const out[12], uint64_t n);

/* FFT plans own tables only. Hold until the last synchronous call returns.
   kind 0 real, 1 complex, 2 complex Z only (h=w=1). All lengths in floats.
   Complex data uses adjacent native float pairs (real, imaginary), X fastest.
   Real spectra store w/2+1 pairs per row. Full spectra store w pairs.
   info[3] = forward, inverse preserving, inverse consuming scratch lengths. */
typedef struct { float *data; uint64_t len, z; } cp_fft_slab;
int32_t cp_v1_fft_plan(uint8_t kind, uint64_t d, uint64_t h, uint64_t w,
                       void **plan, uint64_t info[3]);
int32_t cp_v1_fft_free(void *plan);
/* op 0 forward, 1 inverse, 2 consuming real inverse. Only op 2 mutates src.
   For ops 3/4 (Z) and 5/6 (complex XY or XYZ) use src=NULL, n=0.
   Transform dst in place, odd op forward and even op inverse. */
int32_t cp_v1_fft_execute(const void *plan, uint8_t op, float *src, uint64_t n,
                          float *dst, uint64_t m, float *work, uint64_t len);
/* Consecutive exclusive slabs with local first Z and length in floats.
   columns counts complex samples per plane. */
int32_t cp_v1_fft_z_slabs(const void *plan, uint8_t inverse, cp_fft_slab *table,
                          uint64_t count, uint64_t columns, float *work, uint64_t len);
/* Packed rows have ceil(width/64) native words, low X first and zero tail.
   strict=1 requires 0/1 input, strict=0 interprets any nonzero byte as true.
   Packed lengths count words. Relation and logic codes match byte operations. */
int32_t cp_v1_pack_mask(const uint8_t *src, uint64_t n, uint64_t width, uint8_t strict,
    uint64_t *dst, uint64_t m);
int32_t cp_v1_unpack_mask(const uint64_t *src, uint64_t n, uint64_t width, uint8_t *dst, uint64_t m);
int32_t cp_v1_threshold_packed_u16(const uint16_t *src, uint64_t n, uint16_t level,
    uint8_t inclusive, uint64_t width, uint64_t *dst, uint64_t m);
int32_t cp_v1_compare_packed_u16(int32_t op, const uint16_t *a, uint64_t n,
    const uint16_t *b, uint64_t k, uint64_t width, uint64_t *dst, uint64_t m);
int32_t cp_v1_packed_logic(int32_t op, const uint64_t *a, uint64_t n,
    const uint64_t *b, uint64_t k, uint64_t width, uint64_t *dst, uint64_t m);
int32_t cp_v1_packed_not(const uint64_t *src, uint64_t n, uint64_t width, uint64_t *dst, uint64_t m);
int32_t cp_v1_packed_count(const uint64_t *src, uint64_t n, uint64_t width, uint64_t *result);
/* Filter 0..3 = dilate, erode, open, close. Supply one packed volume
   as scratch for positive radii, zero words for radius zero. */
/* Filters 0..3 select XYZ, 4..7 select XY with depth one. */
int32_t cp_v1_packed_zonohedral(uint64_t depth, uint64_t height, uint64_t width,
    uint8_t filter, uint32_t radius, const uint64_t *src, uint64_t n,
    uint64_t *dst, uint64_t m, uint64_t *scratch, uint64_t k);
int32_t cp_v1_binary_line_packed(uint32_t radius, uint32_t index, uint8_t erode,
    uint64_t depth, uint64_t height, uint64_t width, uint64_t z,
    const cp_plane_u64 *planes, uint64_t count, uint64_t *dst, uint64_t len);
/* 13 bytes: count then opaque XY indices for either binary line call.
   Every such pass needs only the requested global plane. */
int32_t cp_v1_binary_plan_xy(uint32_t radius, uint8_t *plan, uint64_t len);
/* 27 bytes: count then 13 dilation (before,after) pairs. For erosion
   reverse the indices and swap before/after, also reverse XY indices. */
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
/* Symmetric gradient product. Equal nonzero counts, exclusive destinations. */
int32_t cp_v1_outer_product3_f32(const float *gx, uint64_t nx, const float *gy, uint64_t ny,
    const float *gz, uint64_t nz, float *xx, uint64_t nxx, float *xy, uint64_t nxy,
    float *xz, uint64_t nxz, float *yy, uint64_t nyy, float *yz, uint64_t nyz,
    float *zz, uint64_t nzz);
/* spec/operations/keypoints.md. XY axis 0 or 1. Boundary 0 zero or 1 replicate. */
int32_t cp_v1_convolve_xy_f32(uint64_t h, uint64_t w, const float *src, uint64_t n,
    int32_t axis, const float *taps, uint64_t nt, int32_t boundary, float *dst, uint64_t len);
enum { CP_HARRIS = 0, CP_FORSTNER = 1 };
int32_t cp_v1_tensor_response3_f32(const float *xx, uint64_t nxx, const float *xy, uint64_t nxy,
    const float *xz, uint64_t nxz, const float *yy, uint64_t nyy, const float *yz, uint64_t nyz,
    const float *zz, uint64_t nzz, int32_t kind, float k, float *dst, uint64_t len);
enum { CP_HESSIAN_BLOB = 0, CP_HESSIAN_TUBE = 1, CP_HESSIAN_SHEET = 2 };
int32_t cp_v1_hessian_response3_f32(const float *xx, uint64_t nxx, const float *xy, uint64_t nxy,
    const float *xz, uint64_t nxz, const float *yy, uint64_t nyy, const float *yz, uint64_t nyz,
    const float *zz, uint64_t nzz, int32_t kind, double sigma, float *dst, uint64_t len);
/* Triples in increasing scale. Mask bit 0 lower present, bit 1 upper present. */
int32_t cp_v1_strict_scale_extrema_plane_f32(uint64_t h, uint64_t w,
    const cp_plane_f32 *planes, uint64_t n, uint8_t mask, double contrast,
    int32_t *indices, uint64_t capacity, uint64_t *count);
/* Exact area per input. Disjoint indices and count. Only the returned prefix changes. */
/* XYZ doubles. The shape and lengths are in samples. One input may be
   empty for a virtual exterior. progress = {written, next or UINT64_MAX}. */
typedef struct { double x, y, z; } cp_point3;
typedef struct { cp_point3 a, b, c; } cp_triangle;
/* Stationary points. One whole volume descriptor at Z=0 or four consecutive
   full XY descriptors. A non-null point requests six Hessian entries instead.
   Cursor progress stores {written, next or UINT64_MAX}. */
typedef struct { cp_point3 position; double eigenvalues[3]; uint64_t kind; } cp_critical;
/* Float64 XY/XYZ points, segments or XYZ faces. vertices = 0 for critical records.
   origin in XYZ, dimensions in ZYX. Sample width in bytes, length in samples. */
int32_t cp_v1_draw(uint64_t dim, uint64_t vertices, const void *data, uint64_t count,
    uint64_t d, uint64_t h, uint64_t w, uint64_t x, uint64_t y, uint64_t z,
    uint64_t width, const void *value, void *dst, uint64_t length);
/* XYZ input, writable only for sort=1. span = first, exclusive end, sorted flag. */
int32_t cp_v1_z_order(uint64_t vertices, void *data, uint64_t count, uint64_t sort, int64_t *span);

int32_t cp_v1_stationary(uint64_t kind, uint64_t d, uint64_t h, uint64_t w,
    const void *table, uint64_t count, uint64_t first, const cp_point3 *point,
    void *out, uint64_t capacity, uint64_t progress[2]);
/* Consecutive double XY or XYZ coordinates. Modes 1 segment/segment in XY,
   2 segment/triangle in XYZ, 3 triangle/triangle in XYZ. Counts are primitives. */
int32_t cp_v1_intersections(uint64_t mode, const void *a, uint64_t na, const void *b,
    uint64_t nb, uint64_t first, void *out, uint64_t capacity, uint64_t progress[2]);
int32_t cp_v1_transform_points(uint64_t dim, double *points, uint64_t n, const double *rows, uint64_t len);
/* Six upper or nine row-major doubles. Op 1 determinant, 2 trace. */
int32_t cp_v1_matrix3(const double *data, uint64_t n, uint64_t op, double *out);
int32_t cp_v1_marching_tetrahedra_plane(uint64_t kind, uint64_t height, uint64_t width,
    const void *lower, uint64_t nl, const void *upper, uint64_t nu, const cp_point3 origins[2],
    double iso, uint64_t first_cell, cp_triangle *dst, uint64_t capacity, uint64_t progress[2]);
/* Two adjacent planes, one lower XYZ origin. Mode 0 extracts the open surface.
   Modes 1..6 cap min X, max X, min Y, max Y, min Z, max Z respectively. */
int32_t cp_v1_surface_plane(uint64_t kind, uint64_t height, uint64_t width,
    const void *lower, uint64_t nl, const void *upper, uint64_t nu, const cp_point3 *origin,
    double iso, uint64_t mode, uint64_t first_cell, cp_triangle *dst, uint64_t capacity, uint64_t progress[2]);
/* Contiguous Float64 endpoint pairs. dim=2 uses XY, dim=3 uses XYZ. */
int32_t cp_v1_length(uint64_t dim, const void *segments, uint64_t count,
    double x, double y, double z, double *length);
/* packed=0 for bytes, 1 for row-packed UInt64. n counts storage elements. */
int32_t cp_v1_binary_volume(uint64_t packed, const void *data, uint64_t n,
    uint64_t d, uint64_t h, uint64_t w, double x, double y, double z, double *volume);
int32_t cp_v1_surface_area(const cp_triangle *faces, uint64_t count,
    double x_unit, double y_unit, double z_unit, double *area);

int32_t cp_v1_strict_maxima_plane_f32(uint64_t h, uint64_t w, const float *previous, uint64_t np,
    const float *center, uint64_t nc, const float *next, uint64_t nn, double threshold,
    int32_t *indices, uint64_t capacity, uint64_t *count);
/* Radius one in ZYX. Supply exactly z-1 through z+1 clipped at volume ends. */
int32_t cp_v1_maximum_u16(uint64_t depth, uint64_t height, uint64_t width, uint64_t z,
                           const cp_plane_u16 *planes, uint64_t count,
                           uint16_t *dst, uint64_t dst_len);
int32_t cp_v1_maximum_u64(uint64_t depth, uint64_t height, uint64_t width, uint64_t z,
                           const cp_plane_u64 *planes, uint64_t count,
                           uint64_t *dst, uint64_t dst_len);
int32_t cp_v1_minimum_u64(uint64_t depth, uint64_t height, uint64_t width, uint64_t z,
                           const cp_plane_u64 *planes, uint64_t count,
                           uint64_t *dst, uint64_t dst_len);
int32_t cp_v1_maximum_i64(uint64_t depth, uint64_t height, uint64_t width, uint64_t z,
                           const cp_plane_i64 *planes, uint64_t count,
                           int64_t *dst, uint64_t dst_len);
int32_t cp_v1_minimum_i64(uint64_t depth, uint64_t height, uint64_t width, uint64_t z,
                           const cp_plane_i64 *planes, uint64_t count,
                           int64_t *dst, uint64_t dst_len);
/* One XY output at global z. Planes in increasing Z, clipped at domain ends.
   Weights in ZYX sampling order, X fastest. Positive odd kernel sizes. See spec/numerics.md for typed arithmetic. */
int32_t cp_v1_convolve(uint64_t depth, uint64_t height, uint64_t width, uint64_t z,
                       const cp_plane_f32 *planes, uint64_t count,
                       uint64_t kz, uint64_t ky, uint64_t kx,
                       const float *weights, uint64_t weight_count,
                       float *dst, uint64_t dst_len);
/* Integer planes use Float32 taps and nearest-even saturation.
   Accumulate in Float64 for Int32 and Float32 for smaller types. */
int32_t cp_v1_convolve_u16(uint64_t depth, uint64_t height, uint64_t width, uint64_t z,
                       const cp_plane_u16 *planes, uint64_t count,
                       uint64_t kz, uint64_t ky, uint64_t kx,
                       const float *weights, uint64_t weight_count,
                       uint16_t *dst, uint64_t dst_len);
int32_t cp_v1_convolve_u8(uint64_t depth, uint64_t height, uint64_t width, uint64_t z,
                       const cp_plane_u8 *planes, uint64_t count,
                       uint64_t kz, uint64_t ky, uint64_t kx,
                       const float *weights, uint64_t weight_count,
                       uint8_t *dst, uint64_t dst_len);
int32_t cp_v1_convolve_i8(uint64_t depth, uint64_t height, uint64_t width, uint64_t z,
                       const cp_plane_i8 *planes, uint64_t count,
                       uint64_t kz, uint64_t ky, uint64_t kx,
                       const float *weights, uint64_t weight_count,
                       int8_t *dst, uint64_t dst_len);
int32_t cp_v1_convolve_i16(uint64_t depth, uint64_t height, uint64_t width, uint64_t z,
                       const cp_plane_i16 *planes, uint64_t count,
                       uint64_t kz, uint64_t ky, uint64_t kx,
                       const float *weights, uint64_t weight_count,
                       int16_t *dst, uint64_t dst_len);
int32_t cp_v1_convolve_i32(uint64_t depth, uint64_t height, uint64_t width, uint64_t z,
                       const cp_plane_i32 *planes, uint64_t count,
                       uint64_t kz, uint64_t ky, uint64_t kx,
                       const float *weights, uint64_t weight_count,
                       int32_t *dst, uint64_t dst_len);
/* Plane geometry uses explicit XY spacing, mode 0 nearest or 1 linear.
   Euler inverse is 0 or 1. All dimensions below are in storage order. */
typedef struct { float *data; uint64_t len; uint64_t z; } cp_output_f32;
/* Stencils consume the clipped radius-one interval. Output Z equals z.
   Hessian components are xx, xy, xz, yy, yz, zz. */
enum { CP_SOBEL = 0, CP_GRADIENT = 1, CP_HESSIAN = 2, CP_LAPLACIAN = 3, CP_GRADIENT_REPLICATE_XY = 4,
       CP_HESSIAN_REPLICATE_XY = 5, CP_LAPLACIAN_REPLICATE_XY = 6 };
int32_t cp_v1_stencil_f32(uint64_t depth, uint64_t height, uint64_t width, uint64_t z,
    int32_t op, const cp_plane_f32 *src, uint64_t n, const cp_output_f32 *outputs, uint64_t count);
/* Returns field elements, line bytes and alignment in bytes. */
int32_t cp_v1_distance_scratch(uint64_t depth, uint64_t height, uint64_t width,
    uint32_t max_output_depth, uint32_t radius, uint64_t triple[3]);
/* Consecutive global output Z, masks clipped to radius around outputs. */
int32_t cp_v1_signed_distance_slab(uint64_t depth, uint64_t height, uint64_t width,
    uint32_t radius, const cp_plane_u8 *masks, uint64_t n, const cp_output_f32 *outputs,
    uint64_t count, double *field, uint64_t elements, uint8_t *line, uint64_t bytes);
/* Generated by bindings/generate_scalar.py. Dense ZYX arrays. */
/* All lengths in elements. Threshold inclusive flag 0 for > or 1 for >=.
   Median boundary 0..5 = zero, reflect, mirror, nearest, periodic, constant.
   Array boundary 0..5 = reflect, mirror, nearest, periodic, constant, zero.
   Resize linear flag 0 for nearest
   or 1 for linear. Mask reads nonzero as true and permits nearest only.
   Gaussian takes three sigmas and either NULL or three radii.
   Analysis method 0 = centered, 1 = sampled Gaussian, 2 = centered4.
   Hessian accepts method 0 only. */
int32_t cp_v1_neighborhood_volume_u8(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint8_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, uint8_t *dst, uint64_t dstLength, uint8_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_rectangle_volume_u8(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint8_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, uint8_t *dst, uint64_t dstLength, uint8_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_sobel_volume_u8(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint8_t *src,
    uint64_t srcLength, uint8_t rank, uint16_t *dst, uint64_t dstLength);
int32_t cp_v1_gaussian_mode_volume_u8(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint8_t *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, uint8_t boundary,
    double cval, uint8_t *dst, uint64_t dstLength, uint8_t *scratch, uint64_t scratchLength);
int32_t cp_v1_sobel_wide_volume_u8(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint8_t *src,
    uint64_t srcLength, uint8_t rank, uint16_t *dst, uint64_t dstLength);
int32_t cp_v1_extrema_volume_u8_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint8_t *src,
    uint64_t srcLength, uint8_t minimum, float *dst, uint64_t dstLength);
int32_t cp_v1_median_volume_u8_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint8_t *src,
    uint64_t srcLength, uint32_t radius, uint8_t boundary, float *dst, uint64_t dstLength,
    uint8_t *scratch, uint64_t scratchLength);
int32_t cp_v1_rectangle_volume_u8_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint8_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, float *dst, uint64_t dstLength, uint8_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_neighborhood_volume_u8_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint8_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, float *dst, uint64_t dstLength, uint8_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_derivative_volume_u8_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint8_t *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, const uint8_t *orders,
    const uint8_t *axes, const uint8_t *modes, double cval, float *dst, uint64_t dstLength,
    float *scratch, uint64_t scratchLength);
int32_t cp_v1_extrema_volume_u8_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint8_t *src,
    uint64_t srcLength, uint8_t minimum, double *dst, uint64_t dstLength);
int32_t cp_v1_median_volume_u8_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint8_t *src,
    uint64_t srcLength, uint32_t radius, uint8_t boundary, double *dst, uint64_t dstLength,
    uint8_t *scratch, uint64_t scratchLength);
int32_t cp_v1_rectangle_volume_u8_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint8_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, double *dst, uint64_t dstLength, uint8_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_neighborhood_volume_u8_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint8_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, double *dst, uint64_t dstLength, uint8_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_derivative_volume_u8_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint8_t *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, const uint8_t *orders,
    const uint8_t *axes, const uint8_t *modes, double cval, double *dst, uint64_t dstLength,
    double *scratch, uint64_t scratchLength);
int32_t cp_v1_threshold_array_u8(
    const uint8_t *src, uint64_t srcLength, uint8_t level, uint8_t inclusive, uint8_t *dst,
    uint64_t dstLength);
int32_t cp_v1_minimum_volume_u8(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint8_t *src,
    uint64_t srcLength, uint8_t *dst, uint64_t dstLength);
int32_t cp_v1_maximum_volume_u8(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint8_t *src,
    uint64_t srcLength, uint8_t *dst, uint64_t dstLength);
int32_t cp_v1_median_volume_u8(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint8_t *src,
    uint64_t srcLength, uint32_t radius, uint8_t boundary, uint8_t *dst, uint64_t dstLength,
    uint8_t *scratch, uint64_t scratchLength);
int32_t cp_v1_resize_volume_u8(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint8_t *src,
    uint64_t srcLength, uint64_t outputDepth, uint64_t outputHeight, uint64_t outputWidth,
    uint8_t linear, uint8_t *dst, uint64_t dstLength);
int32_t cp_v1_correlate_volume_u8(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint8_t *src,
    uint64_t srcLength, uint64_t kernelDepth, uint64_t kernelHeight, uint64_t kernelWidth,
    const float *weights, uint64_t weightsLength, uint8_t *dst, uint64_t dstLength);
int32_t cp_v1_gaussian_volume_u8(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint8_t *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, uint8_t *dst,
    uint64_t dstLength, uint8_t *scratch, uint64_t scratchLength);
int32_t cp_v1_resample2d_u8(
    uint64_t inputHeight, uint64_t inputWidth, uint64_t outputHeight, uint64_t outputWidth,
    double sx, double sy, int32_t mode, const uint8_t *src, uint64_t srcLength, uint8_t *dst,
    uint64_t dstLength);
int32_t cp_v1_resize_pair_u8(
    uint64_t inputHeight, uint64_t inputWidth, uint64_t outputHeight, uint64_t outputWidth,
    double sx, double sy, double zFraction, int32_t mode, const uint8_t *lower,
    uint64_t lowerLength, const uint8_t *upper, uint64_t upperLength, uint8_t *dst,
    uint64_t dstLength);
int32_t cp_v1_euler2d_u8(
    uint64_t shapeHeight, uint64_t shapeWidth, double cx, double cy, double radians, double dx,
    double dy, uint8_t inverse, int32_t mode, const uint8_t *src, uint64_t srcLength,
    uint8_t *dst, uint64_t dstLength);
int32_t cp_v1_neighborhood_volume_i8(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int8_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, int8_t *dst, uint64_t dstLength, int8_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_rectangle_volume_i8(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int8_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, int8_t *dst, uint64_t dstLength, int8_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_sobel_volume_i8(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int8_t *src,
    uint64_t srcLength, uint8_t rank, uint16_t *dst, uint64_t dstLength);
int32_t cp_v1_gaussian_mode_volume_i8(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int8_t *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, uint8_t boundary,
    double cval, int8_t *dst, uint64_t dstLength, int8_t *scratch, uint64_t scratchLength);
int32_t cp_v1_sobel_wide_volume_i8(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int8_t *src,
    uint64_t srcLength, uint8_t rank, uint16_t *dst, uint64_t dstLength);
int32_t cp_v1_extrema_volume_i8_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int8_t *src,
    uint64_t srcLength, uint8_t minimum, float *dst, uint64_t dstLength);
int32_t cp_v1_median_volume_i8_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int8_t *src,
    uint64_t srcLength, uint32_t radius, uint8_t boundary, float *dst, uint64_t dstLength,
    int8_t *scratch, uint64_t scratchLength);
int32_t cp_v1_rectangle_volume_i8_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int8_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, float *dst, uint64_t dstLength, int8_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_neighborhood_volume_i8_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int8_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, float *dst, uint64_t dstLength, int8_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_derivative_volume_i8_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int8_t *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, const uint8_t *orders,
    const uint8_t *axes, const uint8_t *modes, double cval, float *dst, uint64_t dstLength,
    float *scratch, uint64_t scratchLength);
int32_t cp_v1_gaussian_lines_i8_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int8_t *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, const uint8_t *axes,
    const uint8_t *modes, double cval, float *dst, uint64_t dstLength, float *scratch,
    uint64_t scratchLength);
int32_t cp_v1_extrema_volume_i8_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int8_t *src,
    uint64_t srcLength, uint8_t minimum, double *dst, uint64_t dstLength);
int32_t cp_v1_median_volume_i8_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int8_t *src,
    uint64_t srcLength, uint32_t radius, uint8_t boundary, double *dst, uint64_t dstLength,
    int8_t *scratch, uint64_t scratchLength);
int32_t cp_v1_rectangle_volume_i8_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int8_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, double *dst, uint64_t dstLength, int8_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_neighborhood_volume_i8_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int8_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, double *dst, uint64_t dstLength, int8_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_derivative_volume_i8_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int8_t *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, const uint8_t *orders,
    const uint8_t *axes, const uint8_t *modes, double cval, double *dst, uint64_t dstLength,
    double *scratch, uint64_t scratchLength);
int32_t cp_v1_gaussian_lines_i8_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int8_t *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, const uint8_t *axes,
    const uint8_t *modes, double cval, double *dst, uint64_t dstLength, double *scratch,
    uint64_t scratchLength);
int32_t cp_v1_threshold_array_i8(
    const int8_t *src, uint64_t srcLength, int8_t level, uint8_t inclusive, uint8_t *dst,
    uint64_t dstLength);
int32_t cp_v1_minimum_volume_i8(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int8_t *src,
    uint64_t srcLength, int8_t *dst, uint64_t dstLength);
int32_t cp_v1_maximum_volume_i8(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int8_t *src,
    uint64_t srcLength, int8_t *dst, uint64_t dstLength);
int32_t cp_v1_median_volume_i8(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int8_t *src,
    uint64_t srcLength, uint32_t radius, uint8_t boundary, int8_t *dst, uint64_t dstLength,
    int8_t *scratch, uint64_t scratchLength);
int32_t cp_v1_resize_volume_i8(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int8_t *src,
    uint64_t srcLength, uint64_t outputDepth, uint64_t outputHeight, uint64_t outputWidth,
    uint8_t linear, int8_t *dst, uint64_t dstLength);
int32_t cp_v1_correlate_volume_i8(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int8_t *src,
    uint64_t srcLength, uint64_t kernelDepth, uint64_t kernelHeight, uint64_t kernelWidth,
    const float *weights, uint64_t weightsLength, int8_t *dst, uint64_t dstLength);
int32_t cp_v1_gaussian_volume_i8(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int8_t *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, int8_t *dst,
    uint64_t dstLength, int8_t *scratch, uint64_t scratchLength);
int32_t cp_v1_resample2d_i8(
    uint64_t inputHeight, uint64_t inputWidth, uint64_t outputHeight, uint64_t outputWidth,
    double sx, double sy, int32_t mode, const int8_t *src, uint64_t srcLength, int8_t *dst,
    uint64_t dstLength);
int32_t cp_v1_resize_pair_i8(
    uint64_t inputHeight, uint64_t inputWidth, uint64_t outputHeight, uint64_t outputWidth,
    double sx, double sy, double zFraction, int32_t mode, const int8_t *lower,
    uint64_t lowerLength, const int8_t *upper, uint64_t upperLength, int8_t *dst,
    uint64_t dstLength);
int32_t cp_v1_euler2d_i8(
    uint64_t shapeHeight, uint64_t shapeWidth, double cx, double cy, double radians, double dx,
    double dy, uint8_t inverse, int32_t mode, const int8_t *src, uint64_t srcLength, int8_t *dst,
    uint64_t dstLength);
int32_t cp_v1_neighborhood_volume_u16(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint16_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, uint16_t *dst, uint64_t dstLength, uint16_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_rectangle_volume_u16(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint16_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, uint16_t *dst, uint64_t dstLength, uint16_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_sobel_volume_u16(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint16_t *src,
    uint64_t srcLength, uint8_t rank, float *dst, uint64_t dstLength);
int32_t cp_v1_gaussian_mode_volume_u16(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint16_t *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, uint8_t boundary,
    double cval, uint16_t *dst, uint64_t dstLength, uint16_t *scratch, uint64_t scratchLength);
int32_t cp_v1_sobel_wide_volume_u16(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint16_t *src,
    uint64_t srcLength, uint8_t rank, float *dst, uint64_t dstLength);
int32_t cp_v1_extrema_volume_u16_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint16_t *src,
    uint64_t srcLength, uint8_t minimum, float *dst, uint64_t dstLength);
int32_t cp_v1_median_volume_u16_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint16_t *src,
    uint64_t srcLength, uint32_t radius, uint8_t boundary, float *dst, uint64_t dstLength,
    uint16_t *scratch, uint64_t scratchLength);
int32_t cp_v1_rectangle_volume_u16_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint16_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, float *dst, uint64_t dstLength, uint16_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_neighborhood_volume_u16_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint16_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, float *dst, uint64_t dstLength, uint16_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_derivative_volume_u16_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint16_t *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, const uint8_t *orders,
    const uint8_t *axes, const uint8_t *modes, double cval, float *dst, uint64_t dstLength,
    float *scratch, uint64_t scratchLength);
int32_t cp_v1_extrema_volume_u16_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint16_t *src,
    uint64_t srcLength, uint8_t minimum, double *dst, uint64_t dstLength);
int32_t cp_v1_median_volume_u16_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint16_t *src,
    uint64_t srcLength, uint32_t radius, uint8_t boundary, double *dst, uint64_t dstLength,
    uint16_t *scratch, uint64_t scratchLength);
int32_t cp_v1_rectangle_volume_u16_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint16_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, double *dst, uint64_t dstLength, uint16_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_neighborhood_volume_u16_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint16_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, double *dst, uint64_t dstLength, uint16_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_derivative_volume_u16_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint16_t *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, const uint8_t *orders,
    const uint8_t *axes, const uint8_t *modes, double cval, double *dst, uint64_t dstLength,
    double *scratch, uint64_t scratchLength);
int32_t cp_v1_threshold(
    const uint16_t *input, uint64_t inputLength, uint16_t level, uint8_t inclusive,
    uint8_t *output, uint64_t outputLength);
int32_t cp_v1_minimum_volume_u16(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint16_t *src,
    uint64_t srcLength, uint16_t *dst, uint64_t dstLength);
int32_t cp_v1_maximum_volume_u16(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint16_t *src,
    uint64_t srcLength, uint16_t *dst, uint64_t dstLength);
int32_t cp_v1_median_volume_u16(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint16_t *src,
    uint64_t srcLength, uint32_t radius, uint8_t boundary, uint16_t *dst, uint64_t dstLength,
    uint16_t *scratch, uint64_t scratchLength);
int32_t cp_v1_resize_volume_u16(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint16_t *src,
    uint64_t srcLength, uint64_t outputDepth, uint64_t outputHeight, uint64_t outputWidth,
    uint8_t linear, uint16_t *dst, uint64_t dstLength);
int32_t cp_v1_correlate_volume_u16(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint16_t *src,
    uint64_t srcLength, uint64_t kernelDepth, uint64_t kernelHeight, uint64_t kernelWidth,
    const float *weights, uint64_t weightsLength, uint16_t *dst, uint64_t dstLength);
int32_t cp_v1_gaussian_volume_u16(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint16_t *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, uint16_t *dst,
    uint64_t dstLength, uint16_t *scratch, uint64_t scratchLength);
int32_t cp_v1_resample2d_u16(
    uint64_t inputHeight, uint64_t inputWidth, uint64_t outputHeight, uint64_t outputWidth,
    double sx, double sy, int32_t mode, const uint16_t *src, uint64_t srcLength, uint16_t *dst,
    uint64_t dstLength);
int32_t cp_v1_resize_pair_u16(
    uint64_t inputHeight, uint64_t inputWidth, uint64_t outputHeight, uint64_t outputWidth,
    double sx, double sy, double zFraction, int32_t mode, const uint16_t *lower,
    uint64_t lowerLength, const uint16_t *upper, uint64_t upperLength, uint16_t *dst,
    uint64_t dstLength);
int32_t cp_v1_euler2d_u16(
    uint64_t shapeHeight, uint64_t shapeWidth, double cx, double cy, double radians, double dx,
    double dy, uint8_t inverse, int32_t mode, const uint16_t *src, uint64_t srcLength,
    uint16_t *dst, uint64_t dstLength);
int32_t cp_v1_neighborhood_volume_i16(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int16_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, int16_t *dst, uint64_t dstLength, int16_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_rectangle_volume_i16(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int16_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, int16_t *dst, uint64_t dstLength, int16_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_sobel_volume_i16(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int16_t *src,
    uint64_t srcLength, uint8_t rank, float *dst, uint64_t dstLength);
int32_t cp_v1_gaussian_mode_volume_i16(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int16_t *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, uint8_t boundary,
    double cval, int16_t *dst, uint64_t dstLength, int16_t *scratch, uint64_t scratchLength);
int32_t cp_v1_sobel_wide_volume_i16(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int16_t *src,
    uint64_t srcLength, uint8_t rank, float *dst, uint64_t dstLength);
int32_t cp_v1_extrema_volume_i16_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int16_t *src,
    uint64_t srcLength, uint8_t minimum, float *dst, uint64_t dstLength);
int32_t cp_v1_median_volume_i16_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int16_t *src,
    uint64_t srcLength, uint32_t radius, uint8_t boundary, float *dst, uint64_t dstLength,
    int16_t *scratch, uint64_t scratchLength);
int32_t cp_v1_rectangle_volume_i16_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int16_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, float *dst, uint64_t dstLength, int16_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_neighborhood_volume_i16_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int16_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, float *dst, uint64_t dstLength, int16_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_derivative_volume_i16_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int16_t *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, const uint8_t *orders,
    const uint8_t *axes, const uint8_t *modes, double cval, float *dst, uint64_t dstLength,
    float *scratch, uint64_t scratchLength);
int32_t cp_v1_gaussian_lines_i16_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int16_t *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, const uint8_t *axes,
    const uint8_t *modes, double cval, float *dst, uint64_t dstLength, float *scratch,
    uint64_t scratchLength);
int32_t cp_v1_extrema_volume_i16_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int16_t *src,
    uint64_t srcLength, uint8_t minimum, double *dst, uint64_t dstLength);
int32_t cp_v1_median_volume_i16_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int16_t *src,
    uint64_t srcLength, uint32_t radius, uint8_t boundary, double *dst, uint64_t dstLength,
    int16_t *scratch, uint64_t scratchLength);
int32_t cp_v1_rectangle_volume_i16_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int16_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, double *dst, uint64_t dstLength, int16_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_neighborhood_volume_i16_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int16_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, double *dst, uint64_t dstLength, int16_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_derivative_volume_i16_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int16_t *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, const uint8_t *orders,
    const uint8_t *axes, const uint8_t *modes, double cval, double *dst, uint64_t dstLength,
    double *scratch, uint64_t scratchLength);
int32_t cp_v1_gaussian_lines_i16_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int16_t *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, const uint8_t *axes,
    const uint8_t *modes, double cval, double *dst, uint64_t dstLength, double *scratch,
    uint64_t scratchLength);
int32_t cp_v1_threshold_array_i16(
    const int16_t *src, uint64_t srcLength, int16_t level, uint8_t inclusive, uint8_t *dst,
    uint64_t dstLength);
int32_t cp_v1_minimum_volume_i16(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int16_t *src,
    uint64_t srcLength, int16_t *dst, uint64_t dstLength);
int32_t cp_v1_maximum_volume_i16(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int16_t *src,
    uint64_t srcLength, int16_t *dst, uint64_t dstLength);
int32_t cp_v1_median_volume_i16(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int16_t *src,
    uint64_t srcLength, uint32_t radius, uint8_t boundary, int16_t *dst, uint64_t dstLength,
    int16_t *scratch, uint64_t scratchLength);
int32_t cp_v1_resize_volume_i16(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int16_t *src,
    uint64_t srcLength, uint64_t outputDepth, uint64_t outputHeight, uint64_t outputWidth,
    uint8_t linear, int16_t *dst, uint64_t dstLength);
int32_t cp_v1_correlate_volume_i16(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int16_t *src,
    uint64_t srcLength, uint64_t kernelDepth, uint64_t kernelHeight, uint64_t kernelWidth,
    const float *weights, uint64_t weightsLength, int16_t *dst, uint64_t dstLength);
int32_t cp_v1_gaussian_volume_i16(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int16_t *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, int16_t *dst,
    uint64_t dstLength, int16_t *scratch, uint64_t scratchLength);
int32_t cp_v1_resample2d_i16(
    uint64_t inputHeight, uint64_t inputWidth, uint64_t outputHeight, uint64_t outputWidth,
    double sx, double sy, int32_t mode, const int16_t *src, uint64_t srcLength, int16_t *dst,
    uint64_t dstLength);
int32_t cp_v1_resize_pair_i16(
    uint64_t inputHeight, uint64_t inputWidth, uint64_t outputHeight, uint64_t outputWidth,
    double sx, double sy, double zFraction, int32_t mode, const int16_t *lower,
    uint64_t lowerLength, const int16_t *upper, uint64_t upperLength, int16_t *dst,
    uint64_t dstLength);
int32_t cp_v1_euler2d_i16(
    uint64_t shapeHeight, uint64_t shapeWidth, double cx, double cy, double radians, double dx,
    double dy, uint8_t inverse, int32_t mode, const int16_t *src, uint64_t srcLength,
    int16_t *dst, uint64_t dstLength);
int32_t cp_v1_neighborhood_volume_u32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint32_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, uint32_t *dst, uint64_t dstLength, uint32_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_rectangle_volume_u32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint32_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, uint32_t *dst, uint64_t dstLength, uint32_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_sobel_volume_u32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint32_t *src,
    uint64_t srcLength, uint8_t rank, double *dst, uint64_t dstLength);
int32_t cp_v1_gaussian_mode_volume_u32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint32_t *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, uint8_t boundary,
    double cval, uint32_t *dst, uint64_t dstLength, uint32_t *scratch, uint64_t scratchLength);
int32_t cp_v1_sobel_wide_volume_u32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint32_t *src,
    uint64_t srcLength, uint8_t rank, double *dst, uint64_t dstLength);
int32_t cp_v1_extrema_volume_u32_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint32_t *src,
    uint64_t srcLength, uint8_t minimum, float *dst, uint64_t dstLength);
int32_t cp_v1_median_volume_u32_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint32_t *src,
    uint64_t srcLength, uint32_t radius, uint8_t boundary, float *dst, uint64_t dstLength,
    uint32_t *scratch, uint64_t scratchLength);
int32_t cp_v1_rectangle_volume_u32_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint32_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, float *dst, uint64_t dstLength, uint32_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_neighborhood_volume_u32_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint32_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, float *dst, uint64_t dstLength, uint32_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_derivative_volume_u32_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint32_t *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, const uint8_t *orders,
    const uint8_t *axes, const uint8_t *modes, double cval, float *dst, uint64_t dstLength,
    float *scratch, uint64_t scratchLength);
int32_t cp_v1_gaussian_lines_u32_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint32_t *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, const uint8_t *axes,
    const uint8_t *modes, double cval, float *dst, uint64_t dstLength, float *scratch,
    uint64_t scratchLength);
int32_t cp_v1_extrema_volume_u32_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint32_t *src,
    uint64_t srcLength, uint8_t minimum, double *dst, uint64_t dstLength);
int32_t cp_v1_median_volume_u32_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint32_t *src,
    uint64_t srcLength, uint32_t radius, uint8_t boundary, double *dst, uint64_t dstLength,
    uint32_t *scratch, uint64_t scratchLength);
int32_t cp_v1_rectangle_volume_u32_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint32_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, double *dst, uint64_t dstLength, uint32_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_neighborhood_volume_u32_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint32_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, double *dst, uint64_t dstLength, uint32_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_derivative_volume_u32_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint32_t *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, const uint8_t *orders,
    const uint8_t *axes, const uint8_t *modes, double cval, double *dst, uint64_t dstLength,
    double *scratch, uint64_t scratchLength);
int32_t cp_v1_gaussian_lines_u32_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint32_t *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, const uint8_t *axes,
    const uint8_t *modes, double cval, double *dst, uint64_t dstLength, double *scratch,
    uint64_t scratchLength);
int32_t cp_v1_threshold_array_u32(
    const uint32_t *src, uint64_t srcLength, uint32_t level, uint8_t inclusive, uint8_t *dst,
    uint64_t dstLength);
int32_t cp_v1_minimum_volume_u32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint32_t *src,
    uint64_t srcLength, uint32_t *dst, uint64_t dstLength);
int32_t cp_v1_maximum_volume_u32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint32_t *src,
    uint64_t srcLength, uint32_t *dst, uint64_t dstLength);
int32_t cp_v1_median_volume_u32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint32_t *src,
    uint64_t srcLength, uint32_t radius, uint8_t boundary, uint32_t *dst, uint64_t dstLength,
    uint32_t *scratch, uint64_t scratchLength);
int32_t cp_v1_resize_volume_u32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint32_t *src,
    uint64_t srcLength, uint64_t outputDepth, uint64_t outputHeight, uint64_t outputWidth,
    uint8_t linear, uint32_t *dst, uint64_t dstLength);
int32_t cp_v1_correlate_volume_u32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint32_t *src,
    uint64_t srcLength, uint64_t kernelDepth, uint64_t kernelHeight, uint64_t kernelWidth,
    const float *weights, uint64_t weightsLength, uint32_t *dst, uint64_t dstLength);
int32_t cp_v1_gaussian_volume_u32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint32_t *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, uint32_t *dst,
    uint64_t dstLength, uint32_t *scratch, uint64_t scratchLength);
int32_t cp_v1_resample2d_u32(
    uint64_t inputHeight, uint64_t inputWidth, uint64_t outputHeight, uint64_t outputWidth,
    double sx, double sy, int32_t mode, const uint32_t *src, uint64_t srcLength, uint32_t *dst,
    uint64_t dstLength);
int32_t cp_v1_resize_pair_u32(
    uint64_t inputHeight, uint64_t inputWidth, uint64_t outputHeight, uint64_t outputWidth,
    double sx, double sy, double zFraction, int32_t mode, const uint32_t *lower,
    uint64_t lowerLength, const uint32_t *upper, uint64_t upperLength, uint32_t *dst,
    uint64_t dstLength);
int32_t cp_v1_euler2d_u32(
    uint64_t shapeHeight, uint64_t shapeWidth, double cx, double cy, double radians, double dx,
    double dy, uint8_t inverse, int32_t mode, const uint32_t *src, uint64_t srcLength,
    uint32_t *dst, uint64_t dstLength);
int32_t cp_v1_neighborhood_volume_i32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int32_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, int32_t *dst, uint64_t dstLength, int32_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_rectangle_volume_i32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int32_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, int32_t *dst, uint64_t dstLength, int32_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_sobel_volume_i32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int32_t *src,
    uint64_t srcLength, uint8_t rank, double *dst, uint64_t dstLength);
int32_t cp_v1_gaussian_mode_volume_i32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int32_t *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, uint8_t boundary,
    double cval, int32_t *dst, uint64_t dstLength, int32_t *scratch, uint64_t scratchLength);
int32_t cp_v1_sobel_wide_volume_i32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int32_t *src,
    uint64_t srcLength, uint8_t rank, double *dst, uint64_t dstLength);
int32_t cp_v1_extrema_volume_i32_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int32_t *src,
    uint64_t srcLength, uint8_t minimum, float *dst, uint64_t dstLength);
int32_t cp_v1_median_volume_i32_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int32_t *src,
    uint64_t srcLength, uint32_t radius, uint8_t boundary, float *dst, uint64_t dstLength,
    int32_t *scratch, uint64_t scratchLength);
int32_t cp_v1_rectangle_volume_i32_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int32_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, float *dst, uint64_t dstLength, int32_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_neighborhood_volume_i32_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int32_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, float *dst, uint64_t dstLength, int32_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_derivative_volume_i32_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int32_t *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, const uint8_t *orders,
    const uint8_t *axes, const uint8_t *modes, double cval, float *dst, uint64_t dstLength,
    float *scratch, uint64_t scratchLength);
int32_t cp_v1_gaussian_lines_i32_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int32_t *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, const uint8_t *axes,
    const uint8_t *modes, double cval, float *dst, uint64_t dstLength, float *scratch,
    uint64_t scratchLength);
int32_t cp_v1_extrema_volume_i32_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int32_t *src,
    uint64_t srcLength, uint8_t minimum, double *dst, uint64_t dstLength);
int32_t cp_v1_median_volume_i32_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int32_t *src,
    uint64_t srcLength, uint32_t radius, uint8_t boundary, double *dst, uint64_t dstLength,
    int32_t *scratch, uint64_t scratchLength);
int32_t cp_v1_rectangle_volume_i32_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int32_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, double *dst, uint64_t dstLength, int32_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_neighborhood_volume_i32_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int32_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, double *dst, uint64_t dstLength, int32_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_derivative_volume_i32_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int32_t *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, const uint8_t *orders,
    const uint8_t *axes, const uint8_t *modes, double cval, double *dst, uint64_t dstLength,
    double *scratch, uint64_t scratchLength);
int32_t cp_v1_gaussian_lines_i32_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int32_t *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, const uint8_t *axes,
    const uint8_t *modes, double cval, double *dst, uint64_t dstLength, double *scratch,
    uint64_t scratchLength);
int32_t cp_v1_threshold_array_i32(
    const int32_t *src, uint64_t srcLength, int32_t level, uint8_t inclusive, uint8_t *dst,
    uint64_t dstLength);
int32_t cp_v1_minimum_volume_i32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int32_t *src,
    uint64_t srcLength, int32_t *dst, uint64_t dstLength);
int32_t cp_v1_maximum_volume_i32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int32_t *src,
    uint64_t srcLength, int32_t *dst, uint64_t dstLength);
int32_t cp_v1_median_volume_i32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int32_t *src,
    uint64_t srcLength, uint32_t radius, uint8_t boundary, int32_t *dst, uint64_t dstLength,
    int32_t *scratch, uint64_t scratchLength);
int32_t cp_v1_resize_volume_i32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int32_t *src,
    uint64_t srcLength, uint64_t outputDepth, uint64_t outputHeight, uint64_t outputWidth,
    uint8_t linear, int32_t *dst, uint64_t dstLength);
int32_t cp_v1_correlate_volume_i32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int32_t *src,
    uint64_t srcLength, uint64_t kernelDepth, uint64_t kernelHeight, uint64_t kernelWidth,
    const float *weights, uint64_t weightsLength, int32_t *dst, uint64_t dstLength);
int32_t cp_v1_gaussian_volume_i32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int32_t *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, int32_t *dst,
    uint64_t dstLength, int32_t *scratch, uint64_t scratchLength);
int32_t cp_v1_resample2d_i32(
    uint64_t inputHeight, uint64_t inputWidth, uint64_t outputHeight, uint64_t outputWidth,
    double sx, double sy, int32_t mode, const int32_t *src, uint64_t srcLength, int32_t *dst,
    uint64_t dstLength);
int32_t cp_v1_resize_pair_i32(
    uint64_t inputHeight, uint64_t inputWidth, uint64_t outputHeight, uint64_t outputWidth,
    double sx, double sy, double zFraction, int32_t mode, const int32_t *lower,
    uint64_t lowerLength, const int32_t *upper, uint64_t upperLength, int32_t *dst,
    uint64_t dstLength);
int32_t cp_v1_euler2d_i32(
    uint64_t shapeHeight, uint64_t shapeWidth, double cx, double cy, double radians, double dx,
    double dy, uint8_t inverse, int32_t mode, const int32_t *src, uint64_t srcLength,
    int32_t *dst, uint64_t dstLength);
int32_t cp_v1_neighborhood_volume_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const float *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, float *dst, uint64_t dstLength, float *scratch,
    uint64_t scratchLength);
int32_t cp_v1_rectangle_volume_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const float *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, float *dst, uint64_t dstLength, float *scratch,
    uint64_t scratchLength);
int32_t cp_v1_sobel_volume_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const float *src,
    uint64_t srcLength, uint8_t rank, float *dst, uint64_t dstLength);
int32_t cp_v1_gaussian_mode_volume_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const float *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, uint8_t boundary,
    double cval, float *dst, uint64_t dstLength, float *scratch, uint64_t scratchLength);
int32_t cp_v1_analysis_volume_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const float *src,
    uint64_t srcLength, uint8_t kind, uint8_t method, double sigma, double rho,
    float *const *components, uint64_t count, uint64_t componentLength, float *scratch,
    uint64_t scratchLength);
int32_t cp_v1_threshold_array_f32(
    const float *src, uint64_t srcLength, float level, uint8_t inclusive, uint8_t *dst,
    uint64_t dstLength);
int32_t cp_v1_minimum_volume_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const float *src,
    uint64_t srcLength, float *dst, uint64_t dstLength);
int32_t cp_v1_maximum_volume_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const float *src,
    uint64_t srcLength, float *dst, uint64_t dstLength);
int32_t cp_v1_median_volume_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const float *src,
    uint64_t srcLength, uint32_t radius, uint8_t boundary, float *dst, uint64_t dstLength,
    float *scratch, uint64_t scratchLength);
int32_t cp_v1_resize_volume_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const float *src,
    uint64_t srcLength, uint64_t outputDepth, uint64_t outputHeight, uint64_t outputWidth,
    uint8_t linear, float *dst, uint64_t dstLength);
int32_t cp_v1_correlate_volume_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const float *src,
    uint64_t srcLength, uint64_t kernelDepth, uint64_t kernelHeight, uint64_t kernelWidth,
    const float *weights, uint64_t weightsLength, float *dst, uint64_t dstLength);
int32_t cp_v1_gaussian_volume_f32(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const float *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, float *dst,
    uint64_t dstLength, float *scratch, uint64_t scratchLength);
int32_t cp_v1_resample2d_f32(
    uint64_t inputHeight, uint64_t inputWidth, uint64_t outputHeight, uint64_t outputWidth,
    double sx, double sy, int32_t mode, const float *src, uint64_t srcLength, float *dst,
    uint64_t dstLength);
int32_t cp_v1_resize_pair_f32(
    uint64_t inputHeight, uint64_t inputWidth, uint64_t outputHeight, uint64_t outputWidth,
    double sx, double sy, double zFraction, int32_t mode, const float *lower,
    uint64_t lowerLength, const float *upper, uint64_t upperLength, float *dst,
    uint64_t dstLength);
int32_t cp_v1_euler2d_f32(
    uint64_t shapeHeight, uint64_t shapeWidth, double cx, double cy, double radians, double dx,
    double dy, uint8_t inverse, int32_t mode, const float *src, uint64_t srcLength, float *dst,
    uint64_t dstLength);
int32_t cp_v1_neighborhood_volume_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const double *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, double *dst, uint64_t dstLength, double *scratch,
    uint64_t scratchLength);
int32_t cp_v1_rectangle_volume_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const double *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, double *dst, uint64_t dstLength, double *scratch,
    uint64_t scratchLength);
int32_t cp_v1_sobel_volume_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const double *src,
    uint64_t srcLength, uint8_t rank, double *dst, uint64_t dstLength);
int32_t cp_v1_gaussian_mode_volume_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const double *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, uint8_t boundary,
    double cval, double *dst, uint64_t dstLength, double *scratch, uint64_t scratchLength);
int32_t cp_v1_analysis_volume_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const double *src,
    uint64_t srcLength, uint8_t kind, uint8_t method, double sigma, double rho,
    double *const *components, uint64_t count, uint64_t componentLength, double *scratch,
    uint64_t scratchLength);
int32_t cp_v1_threshold_array_f64(
    const double *src, uint64_t srcLength, double level, uint8_t inclusive, uint8_t *dst,
    uint64_t dstLength);
int32_t cp_v1_minimum_volume_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const double *src,
    uint64_t srcLength, double *dst, uint64_t dstLength);
int32_t cp_v1_maximum_volume_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const double *src,
    uint64_t srcLength, double *dst, uint64_t dstLength);
int32_t cp_v1_median_volume_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const double *src,
    uint64_t srcLength, uint32_t radius, uint8_t boundary, double *dst, uint64_t dstLength,
    double *scratch, uint64_t scratchLength);
int32_t cp_v1_resize_volume_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const double *src,
    uint64_t srcLength, uint64_t outputDepth, uint64_t outputHeight, uint64_t outputWidth,
    uint8_t linear, double *dst, uint64_t dstLength);
int32_t cp_v1_correlate_volume_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const double *src,
    uint64_t srcLength, uint64_t kernelDepth, uint64_t kernelHeight, uint64_t kernelWidth,
    const double *weights, uint64_t weightsLength, double *dst, uint64_t dstLength);
int32_t cp_v1_gaussian_volume_f64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const double *src,
    uint64_t srcLength, const double *sigma, const uint64_t *radius, double *dst,
    uint64_t dstLength, double *scratch, uint64_t scratchLength);
int32_t cp_v1_resample2d_f64(
    uint64_t inputHeight, uint64_t inputWidth, uint64_t outputHeight, uint64_t outputWidth,
    double sx, double sy, int32_t mode, const double *src, uint64_t srcLength, double *dst,
    uint64_t dstLength);
int32_t cp_v1_resize_pair_f64(
    uint64_t inputHeight, uint64_t inputWidth, uint64_t outputHeight, uint64_t outputWidth,
    double sx, double sy, double zFraction, int32_t mode, const double *lower,
    uint64_t lowerLength, const double *upper, uint64_t upperLength, double *dst,
    uint64_t dstLength);
int32_t cp_v1_euler2d_f64(
    uint64_t shapeHeight, uint64_t shapeWidth, double cx, double cy, double radians, double dx,
    double dy, uint8_t inverse, int32_t mode, const double *src, uint64_t srcLength, double *dst,
    uint64_t dstLength);
int32_t cp_v1_neighborhood_volume_mask(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint8_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, uint8_t *dst, uint64_t dstLength, uint8_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_rectangle_volume_mask(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint8_t *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, uint8_t *dst, uint64_t dstLength, uint8_t *scratch,
    uint64_t scratchLength);
int32_t cp_v1_minimum_volume_mask(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint8_t *src,
    uint64_t srcLength, uint8_t *dst, uint64_t dstLength);
int32_t cp_v1_maximum_volume_mask(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint8_t *src,
    uint64_t srcLength, uint8_t *dst, uint64_t dstLength);
int32_t cp_v1_median_volume_mask(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint8_t *src,
    uint64_t srcLength, uint32_t radius, uint8_t boundary, uint8_t *dst, uint64_t dstLength,
    uint8_t *scratch, uint64_t scratchLength);
int32_t cp_v1_resize_volume_mask(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint8_t *src,
    uint64_t srcLength, uint64_t outputDepth, uint64_t outputHeight, uint64_t outputWidth,
    uint8_t linear, uint8_t *dst, uint64_t dstLength);
int32_t cp_v1_threshold_array_u64(
    const uint64_t *src, uint64_t srcLength, uint64_t level, uint8_t inclusive, uint8_t *dst,
    uint64_t dstLength);
int32_t cp_v1_minimum_volume_u64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint64_t *src,
    uint64_t srcLength, uint64_t *dst, uint64_t dstLength);
int32_t cp_v1_maximum_volume_u64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint64_t *src,
    uint64_t srcLength, uint64_t *dst, uint64_t dstLength);
int32_t cp_v1_median_volume_u64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const uint64_t *src,
    uint64_t srcLength, uint32_t radius, uint8_t boundary, uint64_t *dst, uint64_t dstLength,
    uint64_t *scratch, uint64_t scratchLength);
int32_t cp_v1_compare_u64(
    int32_t op, const uint64_t *a, uint64_t aLength, const uint64_t *b, uint64_t bLength,
    uint8_t *dst, uint64_t dstLength);
int32_t cp_v1_threshold_array_i64(
    const int64_t *src, uint64_t srcLength, int64_t level, uint8_t inclusive, uint8_t *dst,
    uint64_t dstLength);
int32_t cp_v1_minimum_volume_i64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int64_t *src,
    uint64_t srcLength, int64_t *dst, uint64_t dstLength);
int32_t cp_v1_maximum_volume_i64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int64_t *src,
    uint64_t srcLength, int64_t *dst, uint64_t dstLength);
int32_t cp_v1_median_volume_i64(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const int64_t *src,
    uint64_t srcLength, uint32_t radius, uint8_t boundary, int64_t *dst, uint64_t dstLength,
    int64_t *scratch, uint64_t scratchLength);
int32_t cp_v1_compare_i64(
    int32_t op, const int64_t *a, uint64_t aLength, const int64_t *b, uint64_t bLength,
    uint8_t *dst, uint64_t dstLength);
/* End generated dense declarations. */
/* Each slab contains len/(height*width) adjacent planes from its global z. */
int32_t cp_v1_maximum_slabs_u16(uint64_t depth, uint64_t height, uint64_t width, uint64_t z_start,
                               const cp_plane_u16 *slabs, uint64_t count,
                               uint16_t *dst, uint64_t dst_len);
/* StackProcessing Gaussian. Use (0,0) for default or (1,odd length).
   Query with NULL,0 for info = {identity, radius, count}. A second call
   with count floats fills active taps. Identity has no taps. */
int32_t cp_v1_plan_gaussian_axis(double sigma, uint8_t has_window, uint32_t window_size,
                                 float *taps, uint64_t len, uint64_t info[3]);
/* Axis contract in spec/operations/axis-pass.md. Use the same arithmetic as
   fixed-plane convolution. pair = {first Z, plane count}. */
enum { CP_AXIS_X = 0, CP_AXIS_Y = 1, CP_AXIS_Z = 2 };
#define CP_MAX_AXIS_TAPS (INT64_MAX / 4)
int32_t cp_v1_axis_range(uint64_t depth, uint64_t z, int32_t axis, uint64_t count, uint64_t pair[2]);
int32_t cp_v1_convolve_axis_f32(uint64_t depth, uint64_t height, uint64_t width, uint64_t z,
    const cp_plane_f32 *planes, uint64_t count, int32_t axis, const float *taps, uint64_t n,
    float *dst, uint64_t len);
int32_t cp_v1_convolve_axis_u16(uint64_t depth, uint64_t height, uint64_t width, uint64_t z,
    const cp_plane_u16 *planes, uint64_t count, int32_t axis, const float *taps, uint64_t n,
    uint16_t *dst, uint64_t len);
int32_t cp_v1_convolve_axis_u8(uint64_t depth, uint64_t height, uint64_t width, uint64_t z,
    const cp_plane_u8 *planes, uint64_t count, int32_t axis, const float *taps, uint64_t n,
    uint8_t *dst, uint64_t len);
int32_t cp_v1_convolve_axis_i8(uint64_t depth, uint64_t height, uint64_t width, uint64_t z,
    const cp_plane_i8 *planes, uint64_t count, int32_t axis, const float *taps, uint64_t n,
    int8_t *dst, uint64_t len);
int32_t cp_v1_convolve_axis_i16(uint64_t depth, uint64_t height, uint64_t width, uint64_t z,
    const cp_plane_i16 *planes, uint64_t count, int32_t axis, const float *taps, uint64_t n,
    int16_t *dst, uint64_t len);
int32_t cp_v1_convolve_axis_i32(uint64_t depth, uint64_t height, uint64_t width, uint64_t z,
    const cp_plane_i32 *planes, uint64_t count, int32_t axis, const float *taps, uint64_t n,
    int32_t *dst, uint64_t len);

/* One full XY plane. triple = {first Z, plane count, scratch elements}.
   Submit the exact clipped interval. Writable spans are mutually disjoint
   and disjoint from descriptors and samples. Float32 uses total order. */
#define CP_MAX_MEDIAN_RADIUS UINT32_MAX
/* Typed scratch in elements. kind 0 general, 1 UInt8, 2 UInt16.
   Plane and volume calls may use this prefix if supplied, else the minimum. */
int32_t cp_v1_median_preferred_scratch_len(uint64_t depth, uint64_t height, uint64_t width,
    uint32_t radius, uint8_t kind, uint64_t *elements);
/* Shape-aware minimum omits singleton axes. Depth-only bounds the minimum. */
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
int32_t cp_v1_median_u64(uint64_t depth, uint64_t height, uint64_t width, uint64_t z,
    const cp_plane_u64 *planes, uint64_t count, uint32_t radius,
    uint64_t *dst, uint64_t len, uint64_t *scratch, uint64_t scratch_len);
int32_t cp_v1_median_i64(uint64_t depth, uint64_t height, uint64_t width, uint64_t z,
    const cp_plane_i64 *planes, uint64_t count, uint32_t radius,
    int64_t *dst, uint64_t len, int64_t *scratch, uint64_t scratch_len);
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
/* Extended bounds, including NaNs and infinities. Equal empty spans succeed. */
int32_t cp_v1_clamp_extended_f32(const float *src, uint64_t n, float lo, float hi,
    float *dst, uint64_t len);
int32_t cp_v1_range_f32(const float *src, uint64_t n, float lo, float hi, uint8_t *dst, uint64_t len);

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
int32_t cp_v1_stats_merge(const cp_statistics *a, const cp_statistics *b, cp_statistics *dst);
int32_t cp_v1_merge_counts(uint64_t *counts, uint64_t len, const uint64_t *partial, uint64_t n);
/* Only CP_BINS_EXPLICIT uses keys. Other kinds require nkeys == 0.
   The scalar result must be disjoint from both input spans. */
enum { CP_BINS_INTEGER = 0, CP_BINS_UNIFORM = 1, CP_BINS_EXPLICIT = 2 };
enum { CP_ESTIMATE_OTSU = 0, CP_ESTIMATE_MOMENTS = 1, CP_ESTIMATE_QUANTILE = 2 };
int32_t cp_v1_histogram_estimate(uint32_t kind, int64_t origin, double first, double step,
    const double *keys, uint64_t nkeys, const uint64_t *counts, uint64_t len,
    uint32_t estimator, double q, double *dst);
int32_t cp_v1_moments3_update(cp_moments3 *state, const float *x, uint64_t nx, const float *y,
    uint64_t ny, const float *z, uint64_t nz);
int32_t cp_v1_covariance3(const cp_moments3 *state, double *rows, uint64_t len);
/* Generated typed spans. */
/* Increment seeded bins. Discard partial counts on overflow. */
int32_t cp_v1_histogram_u8(
    const uint8_t *src, uint64_t srcLength, uint64_t *bins, uint64_t binsLength);
int32_t cp_v1_accumulate_histogram_u8(
    const uint8_t *src, uint64_t srcLength, uint64_t *bins, uint64_t binsLength);
int32_t cp_v1_stats_u8(
    const uint8_t *src, uint64_t srcLength, cp_statistics *dst);
int32_t cp_v1_projection_u8(
    const uint8_t *plane, uint64_t planeLength, int32_t op, float *sum, uint64_t sumLength);
int32_t cp_v1_accumulate_binned_u8(
    const uint8_t *src, uint64_t srcLength, const double *leftEdges, uint64_t leftEdgesLength,
    uint64_t *counts, uint64_t countsLength);
int32_t cp_v1_stretch_u8(
    const uint8_t *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    uint8_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_u8_i8(
    const uint8_t *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    int8_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_u8_i8(
    const uint8_t *src, uint64_t srcLength, int8_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_u8_u16(
    const uint8_t *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    uint16_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_u8_u16(
    const uint8_t *src, uint64_t srcLength, uint16_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_u8_i16(
    const uint8_t *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    int16_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_u8_i16(
    const uint8_t *src, uint64_t srcLength, int16_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_u8_u32(
    const uint8_t *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    uint32_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_u8_u32(
    const uint8_t *src, uint64_t srcLength, uint32_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_u8_i32(
    const uint8_t *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    int32_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_u8_i32(
    const uint8_t *src, uint64_t srcLength, int32_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_u8_f32(
    const uint8_t *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    float *dst, uint64_t dstLength);
int32_t cp_v1_cast_u8_f32(
    const uint8_t *src, uint64_t srcLength, float *dst, uint64_t dstLength);
int32_t cp_v1_stretch_u8_f64(
    const uint8_t *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    double *dst, uint64_t dstLength);
int32_t cp_v1_cast_u8_f64(
    const uint8_t *src, uint64_t srcLength, double *dst, uint64_t dstLength);
int32_t cp_v1_histogram_i8(
    const int8_t *src, uint64_t srcLength, uint64_t *bins, uint64_t binsLength);
int32_t cp_v1_accumulate_histogram_i8(
    const int8_t *src, uint64_t srcLength, uint64_t *bins, uint64_t binsLength);
int32_t cp_v1_stats_i8(
    const int8_t *src, uint64_t srcLength, cp_statistics *dst);
int32_t cp_v1_projection_i8(
    const int8_t *plane, uint64_t planeLength, int32_t op, float *sum, uint64_t sumLength);
int32_t cp_v1_accumulate_binned_i8(
    const int8_t *src, uint64_t srcLength, const double *leftEdges, uint64_t leftEdgesLength,
    uint64_t *counts, uint64_t countsLength);
int32_t cp_v1_stretch_i8_u8(
    const int8_t *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    uint8_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_i8_u8(
    const int8_t *src, uint64_t srcLength, uint8_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_i8(
    const int8_t *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    int8_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_i8_u16(
    const int8_t *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    uint16_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_i8_u16(
    const int8_t *src, uint64_t srcLength, uint16_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_i8_i16(
    const int8_t *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    int16_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_i8_i16(
    const int8_t *src, uint64_t srcLength, int16_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_i8_u32(
    const int8_t *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    uint32_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_i8_u32(
    const int8_t *src, uint64_t srcLength, uint32_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_i8_i32(
    const int8_t *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    int32_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_i8_i32(
    const int8_t *src, uint64_t srcLength, int32_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_i8_f32(
    const int8_t *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    float *dst, uint64_t dstLength);
int32_t cp_v1_cast_i8_f32(
    const int8_t *src, uint64_t srcLength, float *dst, uint64_t dstLength);
int32_t cp_v1_stretch_i8_f64(
    const int8_t *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    double *dst, uint64_t dstLength);
int32_t cp_v1_cast_i8_f64(
    const int8_t *src, uint64_t srcLength, double *dst, uint64_t dstLength);
int32_t cp_v1_histogram_u16(
    const uint16_t *src, uint64_t srcLength, uint64_t *bins, uint64_t binsLength);
int32_t cp_v1_accumulate_histogram_u16(
    const uint16_t *src, uint64_t srcLength, uint64_t *bins, uint64_t binsLength);
int32_t cp_v1_stats_u16(
    const uint16_t *src, uint64_t srcLength, cp_statistics *dst);
int32_t cp_v1_projection_u16(
    const uint16_t *plane, uint64_t planeLength, int32_t op, float *sum, uint64_t sumLength);
int32_t cp_v1_accumulate_binned_u16(
    const uint16_t *src, uint64_t srcLength, const double *leftEdges, uint64_t leftEdgesLength,
    uint64_t *counts, uint64_t countsLength);
int32_t cp_v1_stretch_u16_u8(
    const uint16_t *src, uint64_t srcLength, double inLo, double inHi, double outLo,
    double outHi, uint8_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_u16_u8(
    const uint16_t *src, uint64_t srcLength, uint8_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_u16_i8(
    const uint16_t *src, uint64_t srcLength, double inLo, double inHi, double outLo,
    double outHi, int8_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_u16_i8(
    const uint16_t *src, uint64_t srcLength, int8_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_u16(
    const uint16_t *src, uint64_t srcLength, double inLo, double inHi, double outLo,
    double outHi, uint16_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_u16_i16(
    const uint16_t *src, uint64_t srcLength, double inLo, double inHi, double outLo,
    double outHi, int16_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_u16_i16(
    const uint16_t *src, uint64_t srcLength, int16_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_u16_u32(
    const uint16_t *src, uint64_t srcLength, double inLo, double inHi, double outLo,
    double outHi, uint32_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_u16_u32(
    const uint16_t *src, uint64_t srcLength, uint32_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_u16_i32(
    const uint16_t *src, uint64_t srcLength, double inLo, double inHi, double outLo,
    double outHi, int32_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_u16_i32(
    const uint16_t *src, uint64_t srcLength, int32_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_u16_f32(
    const uint16_t *src, uint64_t srcLength, double inLo, double inHi, double outLo,
    double outHi, float *dst, uint64_t dstLength);
int32_t cp_v1_cast_u16_f32(
    const uint16_t *src, uint64_t srcLength, float *dst, uint64_t dstLength);
int32_t cp_v1_stretch_u16_f64(
    const uint16_t *src, uint64_t srcLength, double inLo, double inHi, double outLo,
    double outHi, double *dst, uint64_t dstLength);
int32_t cp_v1_cast_u16_f64(
    const uint16_t *src, uint64_t srcLength, double *dst, uint64_t dstLength);
int32_t cp_v1_histogram_i16(
    const int16_t *src, uint64_t srcLength, uint64_t *bins, uint64_t binsLength);
int32_t cp_v1_accumulate_histogram_i16(
    const int16_t *src, uint64_t srcLength, uint64_t *bins, uint64_t binsLength);
int32_t cp_v1_stats_i16(
    const int16_t *src, uint64_t srcLength, cp_statistics *dst);
int32_t cp_v1_projection_i16(
    const int16_t *plane, uint64_t planeLength, int32_t op, float *sum, uint64_t sumLength);
int32_t cp_v1_accumulate_binned_i16(
    const int16_t *src, uint64_t srcLength, const double *leftEdges, uint64_t leftEdgesLength,
    uint64_t *counts, uint64_t countsLength);
int32_t cp_v1_stretch_i16_u8(
    const int16_t *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    uint8_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_i16_u8(
    const int16_t *src, uint64_t srcLength, uint8_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_i16_i8(
    const int16_t *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    int8_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_i16_i8(
    const int16_t *src, uint64_t srcLength, int8_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_i16_u16(
    const int16_t *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    uint16_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_i16_u16(
    const int16_t *src, uint64_t srcLength, uint16_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_i16(
    const int16_t *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    int16_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_i16_u32(
    const int16_t *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    uint32_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_i16_u32(
    const int16_t *src, uint64_t srcLength, uint32_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_i16_i32(
    const int16_t *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    int32_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_i16_i32(
    const int16_t *src, uint64_t srcLength, int32_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_i16_f32(
    const int16_t *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    float *dst, uint64_t dstLength);
int32_t cp_v1_cast_i16_f32(
    const int16_t *src, uint64_t srcLength, float *dst, uint64_t dstLength);
int32_t cp_v1_stretch_i16_f64(
    const int16_t *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    double *dst, uint64_t dstLength);
int32_t cp_v1_cast_i16_f64(
    const int16_t *src, uint64_t srcLength, double *dst, uint64_t dstLength);
int32_t cp_v1_stats_u32(
    const uint32_t *src, uint64_t srcLength, cp_statistics *dst);
int32_t cp_v1_projection_u32(
    const uint32_t *plane, uint64_t planeLength, int32_t op, float *sum, uint64_t sumLength);
int32_t cp_v1_accumulate_binned_u32(
    const uint32_t *src, uint64_t srcLength, const double *leftEdges, uint64_t leftEdgesLength,
    uint64_t *counts, uint64_t countsLength);
int32_t cp_v1_stretch_u32_u8(
    const uint32_t *src, uint64_t srcLength, double inLo, double inHi, double outLo,
    double outHi, uint8_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_u32_u8(
    const uint32_t *src, uint64_t srcLength, uint8_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_u32_i8(
    const uint32_t *src, uint64_t srcLength, double inLo, double inHi, double outLo,
    double outHi, int8_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_u32_i8(
    const uint32_t *src, uint64_t srcLength, int8_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_u32_u16(
    const uint32_t *src, uint64_t srcLength, double inLo, double inHi, double outLo,
    double outHi, uint16_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_u32_u16(
    const uint32_t *src, uint64_t srcLength, uint16_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_u32_i16(
    const uint32_t *src, uint64_t srcLength, double inLo, double inHi, double outLo,
    double outHi, int16_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_u32_i16(
    const uint32_t *src, uint64_t srcLength, int16_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_u32(
    const uint32_t *src, uint64_t srcLength, double inLo, double inHi, double outLo,
    double outHi, uint32_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_u32_i32(
    const uint32_t *src, uint64_t srcLength, double inLo, double inHi, double outLo,
    double outHi, int32_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_u32_i32(
    const uint32_t *src, uint64_t srcLength, int32_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_u32_f32(
    const uint32_t *src, uint64_t srcLength, double inLo, double inHi, double outLo,
    double outHi, float *dst, uint64_t dstLength);
int32_t cp_v1_cast_u32_f32(
    const uint32_t *src, uint64_t srcLength, float *dst, uint64_t dstLength);
int32_t cp_v1_stretch_u32_f64(
    const uint32_t *src, uint64_t srcLength, double inLo, double inHi, double outLo,
    double outHi, double *dst, uint64_t dstLength);
int32_t cp_v1_cast_u32_f64(
    const uint32_t *src, uint64_t srcLength, double *dst, uint64_t dstLength);
int32_t cp_v1_stats_i32(
    const int32_t *src, uint64_t srcLength, cp_statistics *dst);
int32_t cp_v1_projection_i32(
    const int32_t *plane, uint64_t planeLength, int32_t op, float *sum, uint64_t sumLength);
int32_t cp_v1_accumulate_binned_i32(
    const int32_t *src, uint64_t srcLength, const double *leftEdges, uint64_t leftEdgesLength,
    uint64_t *counts, uint64_t countsLength);
int32_t cp_v1_stretch_i32_u8(
    const int32_t *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    uint8_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_i32_u8(
    const int32_t *src, uint64_t srcLength, uint8_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_i32_i8(
    const int32_t *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    int8_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_i32_i8(
    const int32_t *src, uint64_t srcLength, int8_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_i32_u16(
    const int32_t *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    uint16_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_i32_u16(
    const int32_t *src, uint64_t srcLength, uint16_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_i32_i16(
    const int32_t *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    int16_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_i32_i16(
    const int32_t *src, uint64_t srcLength, int16_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_i32_u32(
    const int32_t *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    uint32_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_i32_u32(
    const int32_t *src, uint64_t srcLength, uint32_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_i32(
    const int32_t *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    int32_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_i32_f32(
    const int32_t *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    float *dst, uint64_t dstLength);
int32_t cp_v1_cast_i32_f32(
    const int32_t *src, uint64_t srcLength, float *dst, uint64_t dstLength);
int32_t cp_v1_stretch_i32_f64(
    const int32_t *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    double *dst, uint64_t dstLength);
int32_t cp_v1_cast_i32_f64(
    const int32_t *src, uint64_t srcLength, double *dst, uint64_t dstLength);
int32_t cp_v1_stats_f32(
    const float *src, uint64_t srcLength, cp_statistics *dst);
int32_t cp_v1_projection_f32(
    const float *plane, uint64_t planeLength, int32_t op, float *sum, uint64_t sumLength);
int32_t cp_v1_accumulate_binned_f32(
    const float *src, uint64_t srcLength, const double *leftEdges, uint64_t leftEdgesLength,
    uint64_t *counts, uint64_t countsLength);
int32_t cp_v1_cross3_f32(
    const float *ax, uint64_t axLength, const float *ay, uint64_t ayLength, const float *az,
    uint64_t azLength, const float *bx, uint64_t bxLength, const float *by, uint64_t byLength,
    const float *bz, uint64_t bzLength, float *cx, uint64_t cxLength, float *cy,
    uint64_t cyLength, float *cz, uint64_t czLength);
int32_t cp_v1_stretch_f32_u8(
    const float *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    uint8_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_f32_u8(
    const float *src, uint64_t srcLength, uint8_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_f32_i8(
    const float *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    int8_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_f32_i8(
    const float *src, uint64_t srcLength, int8_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_f32_u16(
    const float *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    uint16_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_f32_u16(
    const float *src, uint64_t srcLength, uint16_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_f32_i16(
    const float *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    int16_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_f32_i16(
    const float *src, uint64_t srcLength, int16_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_f32_u32(
    const float *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    uint32_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_f32_u32(
    const float *src, uint64_t srcLength, uint32_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_f32_i32(
    const float *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    int32_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_f32_i32(
    const float *src, uint64_t srcLength, int32_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_f32(
    const float *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    float *dst, uint64_t dstLength);
int32_t cp_v1_stretch_f32_f64(
    const float *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    double *dst, uint64_t dstLength);
int32_t cp_v1_cast_f32_f64(
    const float *src, uint64_t srcLength, double *dst, uint64_t dstLength);
int32_t cp_v1_stats_f64(
    const double *src, uint64_t srcLength, cp_statistics *dst);
int32_t cp_v1_projection_f64(
    const double *plane, uint64_t planeLength, int32_t op, float *sum, uint64_t sumLength);
int32_t cp_v1_accumulate_binned_f64(
    const double *src, uint64_t srcLength, const double *leftEdges, uint64_t leftEdgesLength,
    uint64_t *counts, uint64_t countsLength);
int32_t cp_v1_cross3_f64(
    const double *ax, uint64_t axLength, const double *ay, uint64_t ayLength, const double *az,
    uint64_t azLength, const double *bx, uint64_t bxLength, const double *by, uint64_t byLength,
    const double *bz, uint64_t bzLength, double *cx, uint64_t cxLength, double *cy,
    uint64_t cyLength, double *cz, uint64_t czLength);
int32_t cp_v1_stretch_f64_u8(
    const double *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    uint8_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_f64_u8(
    const double *src, uint64_t srcLength, uint8_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_f64_i8(
    const double *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    int8_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_f64_i8(
    const double *src, uint64_t srcLength, int8_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_f64_u16(
    const double *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    uint16_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_f64_u16(
    const double *src, uint64_t srcLength, uint16_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_f64_i16(
    const double *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    int16_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_f64_i16(
    const double *src, uint64_t srcLength, int16_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_f64_u32(
    const double *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    uint32_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_f64_u32(
    const double *src, uint64_t srcLength, uint32_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_f64_i32(
    const double *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    int32_t *dst, uint64_t dstLength);
int32_t cp_v1_cast_f64_i32(
    const double *src, uint64_t srcLength, int32_t *dst, uint64_t dstLength);
int32_t cp_v1_stretch_f64_f32(
    const double *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    float *dst, uint64_t dstLength);
int32_t cp_v1_cast_f64_f32(
    const double *src, uint64_t srcLength, float *dst, uint64_t dstLength);
int32_t cp_v1_stretch_f64(
    const double *src, uint64_t srcLength, double inLo, double inHi, double outLo, double outHi,
    double *dst, uint64_t dstLength);
/* Ordered replay. B counts, B+1 cumulative prefixes, B exclusive ranks. */
int32_t cp_v1_prepare_equalization(
    const uint64_t *counts, uint64_t countsLength, uint64_t *prefix, uint64_t prefixLength,
    uint64_t *rank, uint64_t rankLength);
int32_t cp_v1_equalize_prepared_dense_u8(
    const uint8_t *src, uint64_t srcLength, const uint64_t *prefix, uint64_t prefixLength,
    uint64_t *rank, uint64_t rankLength, uint8_t *dst, uint64_t dstLength);
int32_t cp_v1_equalize_dense_u8(
    const uint8_t *src, uint64_t srcLength, const uint64_t *counts, uint64_t countsLength,
    const uint64_t *prefix, uint64_t prefixLength, uint64_t *rank, uint64_t rankLength,
    uint8_t *dst, uint64_t dstLength);
int32_t cp_v1_equalize_keys_u8(
    const uint8_t *src, uint64_t srcLength, const uint8_t *keys, uint64_t keysLength,
    const uint64_t *counts, uint64_t countsLength, const uint64_t *prefix, uint64_t prefixLength,
    uint64_t *rank, uint64_t rankLength, uint8_t *dst, uint64_t dstLength);
int32_t cp_v1_equalize_bins_u8(
    const uint8_t *src, uint64_t srcLength, const double *leftEdges, uint64_t leftEdgesLength,
    const uint64_t *counts, uint64_t countsLength, const uint64_t *prefix, uint64_t prefixLength,
    uint64_t *rank, uint64_t rankLength, uint8_t *dst, uint64_t dstLength);
int32_t cp_v1_add_normal_u8(
    const uint8_t *src, uint64_t srcLength, double mean, double stddev, uint64_t seed,
    uint64_t firstSample, uint8_t *dst, uint64_t dstLength);
int32_t cp_v1_add_poisson_u8(
    const uint8_t *src, uint64_t srcLength, double lambda, uint64_t seed, uint64_t firstSample,
    uint8_t *dst, uint64_t dstLength);
int32_t cp_v1_salt_and_pepper_u8(
    const uint8_t *src, uint64_t srcLength, double probability, double pepper, double salt,
    uint64_t seed, uint64_t firstSample, uint8_t *dst, uint64_t dstLength);
int32_t cp_v1_equalize_prepared_dense_i8(
    const int8_t *src, uint64_t srcLength, const uint64_t *prefix, uint64_t prefixLength,
    uint64_t *rank, uint64_t rankLength, int8_t *dst, uint64_t dstLength);
int32_t cp_v1_equalize_dense_i8(
    const int8_t *src, uint64_t srcLength, const uint64_t *counts, uint64_t countsLength,
    const uint64_t *prefix, uint64_t prefixLength, uint64_t *rank, uint64_t rankLength,
    int8_t *dst, uint64_t dstLength);
int32_t cp_v1_equalize_keys_i8(
    const int8_t *src, uint64_t srcLength, const int8_t *keys, uint64_t keysLength,
    const uint64_t *counts, uint64_t countsLength, const uint64_t *prefix, uint64_t prefixLength,
    uint64_t *rank, uint64_t rankLength, int8_t *dst, uint64_t dstLength);
int32_t cp_v1_equalize_bins_i8(
    const int8_t *src, uint64_t srcLength, const double *leftEdges, uint64_t leftEdgesLength,
    const uint64_t *counts, uint64_t countsLength, const uint64_t *prefix, uint64_t prefixLength,
    uint64_t *rank, uint64_t rankLength, int8_t *dst, uint64_t dstLength);
int32_t cp_v1_add_normal_i8(
    const int8_t *src, uint64_t srcLength, double mean, double stddev, uint64_t seed,
    uint64_t firstSample, int8_t *dst, uint64_t dstLength);
int32_t cp_v1_add_poisson_i8(
    const int8_t *src, uint64_t srcLength, double lambda, uint64_t seed, uint64_t firstSample,
    int8_t *dst, uint64_t dstLength);
int32_t cp_v1_salt_and_pepper_i8(
    const int8_t *src, uint64_t srcLength, double probability, double pepper, double salt,
    uint64_t seed, uint64_t firstSample, int8_t *dst, uint64_t dstLength);
int32_t cp_v1_equalize_prepared_dense_u16(
    const uint16_t *src, uint64_t srcLength, const uint64_t *prefix, uint64_t prefixLength,
    uint64_t *rank, uint64_t rankLength, uint16_t *dst, uint64_t dstLength);
int32_t cp_v1_equalize_dense_u16(
    const uint16_t *src, uint64_t srcLength, const uint64_t *counts, uint64_t countsLength,
    const uint64_t *prefix, uint64_t prefixLength, uint64_t *rank, uint64_t rankLength,
    uint16_t *dst, uint64_t dstLength);
int32_t cp_v1_equalize_keys_u16(
    const uint16_t *src, uint64_t srcLength, const uint16_t *keys, uint64_t keysLength,
    const uint64_t *counts, uint64_t countsLength, const uint64_t *prefix, uint64_t prefixLength,
    uint64_t *rank, uint64_t rankLength, uint16_t *dst, uint64_t dstLength);
int32_t cp_v1_equalize_bins_u16(
    const uint16_t *src, uint64_t srcLength, const double *leftEdges, uint64_t leftEdgesLength,
    const uint64_t *counts, uint64_t countsLength, const uint64_t *prefix, uint64_t prefixLength,
    uint64_t *rank, uint64_t rankLength, uint16_t *dst, uint64_t dstLength);
int32_t cp_v1_add_normal_u16(
    const uint16_t *src, uint64_t srcLength, double mean, double stddev, uint64_t seed,
    uint64_t firstSample, uint16_t *dst, uint64_t dstLength);
int32_t cp_v1_add_poisson_u16(
    const uint16_t *src, uint64_t srcLength, double lambda, uint64_t seed, uint64_t firstSample,
    uint16_t *dst, uint64_t dstLength);
int32_t cp_v1_salt_and_pepper_u16(
    const uint16_t *src, uint64_t srcLength, double probability, double pepper, double salt,
    uint64_t seed, uint64_t firstSample, uint16_t *dst, uint64_t dstLength);
int32_t cp_v1_equalize_prepared_dense_i16(
    const int16_t *src, uint64_t srcLength, const uint64_t *prefix, uint64_t prefixLength,
    uint64_t *rank, uint64_t rankLength, int16_t *dst, uint64_t dstLength);
int32_t cp_v1_equalize_dense_i16(
    const int16_t *src, uint64_t srcLength, const uint64_t *counts, uint64_t countsLength,
    const uint64_t *prefix, uint64_t prefixLength, uint64_t *rank, uint64_t rankLength,
    int16_t *dst, uint64_t dstLength);
int32_t cp_v1_equalize_keys_i16(
    const int16_t *src, uint64_t srcLength, const int16_t *keys, uint64_t keysLength,
    const uint64_t *counts, uint64_t countsLength, const uint64_t *prefix, uint64_t prefixLength,
    uint64_t *rank, uint64_t rankLength, int16_t *dst, uint64_t dstLength);
int32_t cp_v1_equalize_bins_i16(
    const int16_t *src, uint64_t srcLength, const double *leftEdges, uint64_t leftEdgesLength,
    const uint64_t *counts, uint64_t countsLength, const uint64_t *prefix, uint64_t prefixLength,
    uint64_t *rank, uint64_t rankLength, int16_t *dst, uint64_t dstLength);
int32_t cp_v1_add_normal_i16(
    const int16_t *src, uint64_t srcLength, double mean, double stddev, uint64_t seed,
    uint64_t firstSample, int16_t *dst, uint64_t dstLength);
int32_t cp_v1_add_poisson_i16(
    const int16_t *src, uint64_t srcLength, double lambda, uint64_t seed, uint64_t firstSample,
    int16_t *dst, uint64_t dstLength);
int32_t cp_v1_salt_and_pepper_i16(
    const int16_t *src, uint64_t srcLength, double probability, double pepper, double salt,
    uint64_t seed, uint64_t firstSample, int16_t *dst, uint64_t dstLength);
int32_t cp_v1_equalize_keys_u32(
    const uint32_t *src, uint64_t srcLength, const uint32_t *keys, uint64_t keysLength,
    const uint64_t *counts, uint64_t countsLength, const uint64_t *prefix, uint64_t prefixLength,
    uint64_t *rank, uint64_t rankLength, uint32_t *dst, uint64_t dstLength);
int32_t cp_v1_equalize_bins_u32(
    const uint32_t *src, uint64_t srcLength, const double *leftEdges, uint64_t leftEdgesLength,
    const uint64_t *counts, uint64_t countsLength, const uint64_t *prefix, uint64_t prefixLength,
    uint64_t *rank, uint64_t rankLength, uint32_t *dst, uint64_t dstLength);
int32_t cp_v1_add_normal_u32(
    const uint32_t *src, uint64_t srcLength, double mean, double stddev, uint64_t seed,
    uint64_t firstSample, uint32_t *dst, uint64_t dstLength);
int32_t cp_v1_add_poisson_u32(
    const uint32_t *src, uint64_t srcLength, double lambda, uint64_t seed, uint64_t firstSample,
    uint32_t *dst, uint64_t dstLength);
int32_t cp_v1_salt_and_pepper_u32(
    const uint32_t *src, uint64_t srcLength, double probability, double pepper, double salt,
    uint64_t seed, uint64_t firstSample, uint32_t *dst, uint64_t dstLength);
int32_t cp_v1_equalize_keys_i32(
    const int32_t *src, uint64_t srcLength, const int32_t *keys, uint64_t keysLength,
    const uint64_t *counts, uint64_t countsLength, const uint64_t *prefix, uint64_t prefixLength,
    uint64_t *rank, uint64_t rankLength, int32_t *dst, uint64_t dstLength);
int32_t cp_v1_equalize_bins_i32(
    const int32_t *src, uint64_t srcLength, const double *leftEdges, uint64_t leftEdgesLength,
    const uint64_t *counts, uint64_t countsLength, const uint64_t *prefix, uint64_t prefixLength,
    uint64_t *rank, uint64_t rankLength, int32_t *dst, uint64_t dstLength);
int32_t cp_v1_add_normal_i32(
    const int32_t *src, uint64_t srcLength, double mean, double stddev, uint64_t seed,
    uint64_t firstSample, int32_t *dst, uint64_t dstLength);
int32_t cp_v1_add_poisson_i32(
    const int32_t *src, uint64_t srcLength, double lambda, uint64_t seed, uint64_t firstSample,
    int32_t *dst, uint64_t dstLength);
int32_t cp_v1_salt_and_pepper_i32(
    const int32_t *src, uint64_t srcLength, double probability, double pepper, double salt,
    uint64_t seed, uint64_t firstSample, int32_t *dst, uint64_t dstLength);
int32_t cp_v1_equalize_keys_f32(
    const float *src, uint64_t srcLength, const float *keys, uint64_t keysLength,
    const uint64_t *counts, uint64_t countsLength, const uint64_t *prefix, uint64_t prefixLength,
    uint64_t *rank, uint64_t rankLength, float *dst, uint64_t dstLength);
int32_t cp_v1_equalize_bins_f32(
    const float *src, uint64_t srcLength, const double *leftEdges, uint64_t leftEdgesLength,
    const uint64_t *counts, uint64_t countsLength, const uint64_t *prefix, uint64_t prefixLength,
    uint64_t *rank, uint64_t rankLength, float *dst, uint64_t dstLength);
int32_t cp_v1_add_normal_f32(
    const float *src, uint64_t srcLength, double mean, double stddev, uint64_t seed,
    uint64_t firstSample, float *dst, uint64_t dstLength);
int32_t cp_v1_add_poisson_f32(
    const float *src, uint64_t srcLength, double lambda, uint64_t seed, uint64_t firstSample,
    float *dst, uint64_t dstLength);
int32_t cp_v1_salt_and_pepper_f32(
    const float *src, uint64_t srcLength, double probability, double pepper, double salt,
    uint64_t seed, uint64_t firstSample, float *dst, uint64_t dstLength);
int32_t cp_v1_equalize_keys_f64(
    const double *src, uint64_t srcLength, const double *keys, uint64_t keysLength,
    const uint64_t *counts, uint64_t countsLength, const uint64_t *prefix, uint64_t prefixLength,
    uint64_t *rank, uint64_t rankLength, double *dst, uint64_t dstLength);
int32_t cp_v1_equalize_bins_f64(
    const double *src, uint64_t srcLength, const double *leftEdges, uint64_t leftEdgesLength,
    const uint64_t *counts, uint64_t countsLength, const uint64_t *prefix, uint64_t prefixLength,
    uint64_t *rank, uint64_t rankLength, double *dst, uint64_t dstLength);
int32_t cp_v1_add_normal_f64(
    const double *src, uint64_t srcLength, double mean, double stddev, uint64_t seed,
    uint64_t firstSample, double *dst, uint64_t dstLength);
int32_t cp_v1_add_poisson_f64(
    const double *src, uint64_t srcLength, double lambda, uint64_t seed, uint64_t firstSample,
    double *dst, uint64_t dstLength);
int32_t cp_v1_salt_and_pepper_f64(
    const double *src, uint64_t srcLength, double probability, double pepper, double salt,
    uint64_t seed, uint64_t firstSample, double *dst, uint64_t dstLength);
int32_t cp_v1_equalize_keys_u64(
    const uint64_t *src, uint64_t srcLength, const uint64_t *keys, uint64_t keysLength,
    const uint64_t *counts, uint64_t countsLength, const uint64_t *prefix, uint64_t prefixLength,
    uint64_t *rank, uint64_t rankLength, uint64_t *dst, uint64_t dstLength);
int32_t cp_v1_equalize_keys_i64(
    const int64_t *src, uint64_t srcLength, const int64_t *keys, uint64_t keysLength,
    const uint64_t *counts, uint64_t countsLength, const uint64_t *prefix, uint64_t prefixLength,
    uint64_t *rank, uint64_t rankLength, int64_t *dst, uint64_t dstLength);
/* End typed spans. */
/* Dense segmentation and resampling. See spec/operations/dense-spatial.md.
   Label bits select 32/64-bit IDs and parents. Box tables contain rows*3
   Intp entries. Sampling op 0/1 zoom, 2 affine (12 doubles), 3 points
   (m doubles per axis, null Z for YX), 4 shear amplitudes converted to affine
   (9 doubles, matching shapes, nearest exterior). Exterior 0 constant, 1 nearest,
   2 grid-constant. All counts in elements. */
int32_t cp_v1_boxes_i32(uint64_t d, uint64_t h, uint64_t w, const int32_t *src, uint64_t n,
                         uint64_t rows, intptr_t *lo, intptr_t *hi, uint8_t *present);
int32_t cp_v1_boxes_intp(uint64_t d, uint64_t h, uint64_t w, const intptr_t *src, uint64_t n,
                          uint64_t rows, intptr_t *lo, intptr_t *hi, uint8_t *present);
/* YX uses (height,width,1), writing lower/upper pairs instead of triples. */
int32_t cp_v1_boxes_yx_i32(uint64_t d, uint64_t h, uint64_t w, const int32_t *src, uint64_t n,
                         uint64_t rows, intptr_t *lo, intptr_t *hi, uint8_t *present);
int32_t cp_v1_boxes_yx_intp(uint64_t d, uint64_t h, uint64_t w, const intptr_t *src, uint64_t n,
                          uint64_t rows, intptr_t *lo, intptr_t *hi, uint8_t *present);
/* Six-connected plane scans. On success count excludes zero. If count >=
   len, retry with count + 1 parent entries. No spans changed in that case. */
int32_t cp_v1_slab_parent_len(uint64_t d, uint64_t h, uint64_t w, uint64_t *count);
int32_t cp_v1_label_plane_u32(uint64_t h, uint64_t w, const uint8_t *mask, uint64_t n,
    const uint32_t *previous, uint64_t m, uint64_t used, uint32_t *parents, uint64_t len,
    uint32_t *labels, uint64_t out_len, uint64_t *count);
int32_t cp_v1_merge_label_faces_u32(const uint32_t *left, uint64_t n, uint64_t a,
    const uint32_t *right, uint64_t m, uint64_t b, uint32_t *parents, uint64_t len);
int32_t cp_v1_compact_labels_u32(uint32_t *parents, uint64_t len, uint64_t *count);
int32_t cp_v1_remap_labels_u32(uint32_t *labels, uint64_t n, const uint32_t *map, uint64_t len, uint64_t offset);
int32_t cp_v1_label_plane_u64(uint64_t h, uint64_t w, const uint8_t *mask, uint64_t n,
    const uint64_t *previous, uint64_t m, uint64_t used, uint64_t *parents, uint64_t len,
    uint64_t *labels, uint64_t out_len, uint64_t *count);
int32_t cp_v1_merge_label_faces_u64(const uint64_t *left, uint64_t n, uint64_t a,
    const uint64_t *right, uint64_t m, uint64_t b, uint64_t *parents, uint64_t len);
int32_t cp_v1_compact_labels_u64(uint64_t *parents, uint64_t len, uint64_t *count);
int32_t cp_v1_remap_labels_u64(uint64_t *labels, uint64_t n, const uint64_t *map, uint64_t len, uint64_t offset);

int32_t cp_v1_label_u8(uint64_t d, uint64_t h, uint64_t w, const uint8_t *src, uint64_t n,
    uint8_t connectivity, uint8_t bits, void *labels, uint64_t m, void *parents, uint64_t len, uint64_t *count);
int32_t cp_v1_edt_u8(uint64_t d, uint64_t h, uint64_t w, const uint8_t *src, uint64_t n,
    double *distances, uint64_t m, double *line, uint64_t len);
int32_t cp_v1_sample_u8(uint64_t d, uint64_t h, uint64_t w, const uint8_t *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, uint8_t *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c);
int32_t cp_v1_label_i8(uint64_t d, uint64_t h, uint64_t w, const int8_t *src, uint64_t n,
    uint8_t connectivity, uint8_t bits, void *labels, uint64_t m, void *parents, uint64_t len, uint64_t *count);
int32_t cp_v1_edt_i8(uint64_t d, uint64_t h, uint64_t w, const int8_t *src, uint64_t n,
    double *distances, uint64_t m, double *line, uint64_t len);
int32_t cp_v1_sample_i8(uint64_t d, uint64_t h, uint64_t w, const int8_t *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, int8_t *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c);
int32_t cp_v1_label_u16(uint64_t d, uint64_t h, uint64_t w, const uint16_t *src, uint64_t n,
    uint8_t connectivity, uint8_t bits, void *labels, uint64_t m, void *parents, uint64_t len, uint64_t *count);
int32_t cp_v1_edt_u16(uint64_t d, uint64_t h, uint64_t w, const uint16_t *src, uint64_t n,
    double *distances, uint64_t m, double *line, uint64_t len);
int32_t cp_v1_sample_u16(uint64_t d, uint64_t h, uint64_t w, const uint16_t *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, uint16_t *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c);
int32_t cp_v1_label_i16(uint64_t d, uint64_t h, uint64_t w, const int16_t *src, uint64_t n,
    uint8_t connectivity, uint8_t bits, void *labels, uint64_t m, void *parents, uint64_t len, uint64_t *count);
int32_t cp_v1_edt_i16(uint64_t d, uint64_t h, uint64_t w, const int16_t *src, uint64_t n,
    double *distances, uint64_t m, double *line, uint64_t len);
int32_t cp_v1_sample_i16(uint64_t d, uint64_t h, uint64_t w, const int16_t *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, int16_t *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c);
int32_t cp_v1_label_u32(uint64_t d, uint64_t h, uint64_t w, const uint32_t *src, uint64_t n,
    uint8_t connectivity, uint8_t bits, void *labels, uint64_t m, void *parents, uint64_t len, uint64_t *count);
int32_t cp_v1_edt_u32(uint64_t d, uint64_t h, uint64_t w, const uint32_t *src, uint64_t n,
    double *distances, uint64_t m, double *line, uint64_t len);
int32_t cp_v1_sample_u32(uint64_t d, uint64_t h, uint64_t w, const uint32_t *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, uint32_t *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c);
int32_t cp_v1_label_i32(uint64_t d, uint64_t h, uint64_t w, const int32_t *src, uint64_t n,
    uint8_t connectivity, uint8_t bits, void *labels, uint64_t m, void *parents, uint64_t len, uint64_t *count);
int32_t cp_v1_edt_i32(uint64_t d, uint64_t h, uint64_t w, const int32_t *src, uint64_t n,
    double *distances, uint64_t m, double *line, uint64_t len);
int32_t cp_v1_sample_i32(uint64_t d, uint64_t h, uint64_t w, const int32_t *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, int32_t *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c);
int32_t cp_v1_label_u64(uint64_t d, uint64_t h, uint64_t w, const uint64_t *src, uint64_t n,
    uint8_t connectivity, uint8_t bits, void *labels, uint64_t m, void *parents, uint64_t len, uint64_t *count);
int32_t cp_v1_edt_u64(uint64_t d, uint64_t h, uint64_t w, const uint64_t *src, uint64_t n,
    double *distances, uint64_t m, double *line, uint64_t len);
int32_t cp_v1_sample_u64(uint64_t d, uint64_t h, uint64_t w, const uint64_t *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, uint64_t *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c);
int32_t cp_v1_label_i64(uint64_t d, uint64_t h, uint64_t w, const int64_t *src, uint64_t n,
    uint8_t connectivity, uint8_t bits, void *labels, uint64_t m, void *parents, uint64_t len, uint64_t *count);
int32_t cp_v1_edt_i64(uint64_t d, uint64_t h, uint64_t w, const int64_t *src, uint64_t n,
    double *distances, uint64_t m, double *line, uint64_t len);
int32_t cp_v1_sample_i64(uint64_t d, uint64_t h, uint64_t w, const int64_t *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, int64_t *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c);
int32_t cp_v1_label_f32(uint64_t d, uint64_t h, uint64_t w, const float *src, uint64_t n,
    uint8_t connectivity, uint8_t bits, void *labels, uint64_t m, void *parents, uint64_t len, uint64_t *count);
int32_t cp_v1_edt_f32(uint64_t d, uint64_t h, uint64_t w, const float *src, uint64_t n,
    double *distances, uint64_t m, double *line, uint64_t len);
int32_t cp_v1_sample_f32(uint64_t d, uint64_t h, uint64_t w, const float *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, float *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c);
int32_t cp_v1_label_f64(uint64_t d, uint64_t h, uint64_t w, const double *src, uint64_t n,
    uint8_t connectivity, uint8_t bits, void *labels, uint64_t m, void *parents, uint64_t len, uint64_t *count);
int32_t cp_v1_edt_f64(uint64_t d, uint64_t h, uint64_t w, const double *src, uint64_t n,
    double *distances, uint64_t m, double *line, uint64_t len);
int32_t cp_v1_sample_f64(uint64_t d, uint64_t h, uint64_t w, const double *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, double *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c);
/* Prefiltered orders 2-5. Same mapping as sample operations 0-3. Rank 2 or 3. */
int32_t cp_v1_spline_u8(uint64_t d, uint64_t h, uint64_t w, const uint8_t *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, uint8_t *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c,
    uint8_t rank, double *work, uint64_t len);
int32_t cp_v1_spline_i8(uint64_t d, uint64_t h, uint64_t w, const int8_t *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, int8_t *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c,
    uint8_t rank, double *work, uint64_t len);
int32_t cp_v1_spline_u16(uint64_t d, uint64_t h, uint64_t w, const uint16_t *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, uint16_t *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c,
    uint8_t rank, double *work, uint64_t len);
int32_t cp_v1_spline_i16(uint64_t d, uint64_t h, uint64_t w, const int16_t *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, int16_t *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c,
    uint8_t rank, double *work, uint64_t len);
int32_t cp_v1_spline_u32(uint64_t d, uint64_t h, uint64_t w, const uint32_t *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, uint32_t *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c,
    uint8_t rank, double *work, uint64_t len);
int32_t cp_v1_spline_i32(uint64_t d, uint64_t h, uint64_t w, const int32_t *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, int32_t *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c,
    uint8_t rank, double *work, uint64_t len);
int32_t cp_v1_spline_f32(uint64_t d, uint64_t h, uint64_t w, const float *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, float *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c,
    uint8_t rank, double *work, uint64_t len);
int32_t cp_v1_spline_f64(uint64_t d, uint64_t h, uint64_t w, const double *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, double *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c,
    uint8_t rank, double *work, uint64_t len);
int32_t cp_v1_sample_mask(uint64_t d, uint64_t h, uint64_t w, const uint8_t *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, uint8_t *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c);

/* Ordered Gaussian. ZYX sigma and optional radii, pass-ordered axis and mode triples. */
int32_t cp_v1_gaussian_lines_u8_u8(uint64_t d, uint64_t h, uint64_t w, const uint8_t *src, uint64_t n,
    const double *sigma, const uint64_t *radius, const uint8_t *axes, const uint8_t *modes, double fill,
    uint8_t *dst, uint64_t m, uint8_t *line, uint64_t len);
int32_t cp_v1_gaussian_lines_u8_f32(uint64_t d, uint64_t h, uint64_t w, const uint8_t *src, uint64_t n,
    const double *sigma, const uint64_t *radius, const uint8_t *axes, const uint8_t *modes, double fill,
    float *dst, uint64_t m, float *line, uint64_t len);
int32_t cp_v1_gaussian_lines_u8_f64(uint64_t d, uint64_t h, uint64_t w, const uint8_t *src, uint64_t n,
    const double *sigma, const uint64_t *radius, const uint8_t *axes, const uint8_t *modes, double fill,
    double *dst, uint64_t m, double *line, uint64_t len);
int32_t cp_v1_gaussian_lines_i8_i8(uint64_t d, uint64_t h, uint64_t w, const int8_t *src, uint64_t n,
    const double *sigma, const uint64_t *radius, const uint8_t *axes, const uint8_t *modes, double fill,
    int8_t *dst, uint64_t m, int8_t *line, uint64_t len);
int32_t cp_v1_gaussian_lines_u16_u16(uint64_t d, uint64_t h, uint64_t w, const uint16_t *src, uint64_t n,
    const double *sigma, const uint64_t *radius, const uint8_t *axes, const uint8_t *modes, double fill,
    uint16_t *dst, uint64_t m, uint16_t *line, uint64_t len);
int32_t cp_v1_gaussian_lines_u16_f32(uint64_t d, uint64_t h, uint64_t w, const uint16_t *src, uint64_t n,
    const double *sigma, const uint64_t *radius, const uint8_t *axes, const uint8_t *modes, double fill,
    float *dst, uint64_t m, float *line, uint64_t len);
int32_t cp_v1_gaussian_lines_u16_f64(uint64_t d, uint64_t h, uint64_t w, const uint16_t *src, uint64_t n,
    const double *sigma, const uint64_t *radius, const uint8_t *axes, const uint8_t *modes, double fill,
    double *dst, uint64_t m, double *line, uint64_t len);
int32_t cp_v1_gaussian_lines_i16_i16(uint64_t d, uint64_t h, uint64_t w, const int16_t *src, uint64_t n,
    const double *sigma, const uint64_t *radius, const uint8_t *axes, const uint8_t *modes, double fill,
    int16_t *dst, uint64_t m, int16_t *line, uint64_t len);
int32_t cp_v1_gaussian_lines_u32_u32(uint64_t d, uint64_t h, uint64_t w, const uint32_t *src, uint64_t n,
    const double *sigma, const uint64_t *radius, const uint8_t *axes, const uint8_t *modes, double fill,
    uint32_t *dst, uint64_t m, uint32_t *line, uint64_t len);
int32_t cp_v1_gaussian_lines_i32_i32(uint64_t d, uint64_t h, uint64_t w, const int32_t *src, uint64_t n,
    const double *sigma, const uint64_t *radius, const uint8_t *axes, const uint8_t *modes, double fill,
    int32_t *dst, uint64_t m, int32_t *line, uint64_t len);
int32_t cp_v1_gaussian_lines_f32_f32(uint64_t d, uint64_t h, uint64_t w, const float *src, uint64_t n,
    const double *sigma, const uint64_t *radius, const uint8_t *axes, const uint8_t *modes, double fill,
    float *dst, uint64_t m, float *line, uint64_t len);
int32_t cp_v1_gaussian_lines_f64_f64(uint64_t d, uint64_t h, uint64_t w, const double *src, uint64_t n,
    const double *sigma, const uint64_t *radius, const uint8_t *axes, const uint8_t *modes, double fill,
    double *dst, uint64_t m, double *line, uint64_t len);

int32_t cp_v1_gaussian_partial_f32(uint64_t d, uint64_t h, uint64_t w, const float *src, uint64_t n,
    const double *sigma, const uint64_t *radius, uint8_t axis, uint8_t mode,
    float *dst, uint64_t m, float *work, uint64_t len);
int32_t cp_v1_gaussian_partial_f64(uint64_t d, uint64_t h, uint64_t w, const double *src, uint64_t n,
    const double *sigma, const uint64_t *radius, uint8_t axis, uint8_t mode,
    double *dst, uint64_t m, double *work, uint64_t len);

/* Result: finite min, max, has nonfinite, has negative zero. */
int32_t cp_v1_float_bounds_f32(const float *src, uint64_t n, double result[4]);
int32_t cp_v1_float_bounds_f64(const double *src, uint64_t n, double result[4]);
/* Non-flat morphology: count offset elements, len=count/3 heights. */
int32_t cp_v1_structured_volume_u8(uint64_t d, uint64_t h, uint64_t w, const uint8_t *src, uint64_t n,
    uint8_t op, const int32_t *offsets, uint64_t count, const double *heights, uint64_t len, uint8_t mode,
    double cval, uint8_t *dst, uint64_t m, uint8_t *work, uint64_t s);
int32_t cp_v1_structured_volume_i8(uint64_t d, uint64_t h, uint64_t w, const int8_t *src, uint64_t n,
    uint8_t op, const int32_t *offsets, uint64_t count, const double *heights, uint64_t len, uint8_t mode,
    double cval, int8_t *dst, uint64_t m, int8_t *work, uint64_t s);
int32_t cp_v1_structured_volume_u16(uint64_t d, uint64_t h, uint64_t w, const uint16_t *src, uint64_t n,
    uint8_t op, const int32_t *offsets, uint64_t count, const double *heights, uint64_t len, uint8_t mode,
    double cval, uint16_t *dst, uint64_t m, uint16_t *work, uint64_t s);
int32_t cp_v1_structured_volume_i16(uint64_t d, uint64_t h, uint64_t w, const int16_t *src, uint64_t n,
    uint8_t op, const int32_t *offsets, uint64_t count, const double *heights, uint64_t len, uint8_t mode,
    double cval, int16_t *dst, uint64_t m, int16_t *work, uint64_t s);
int32_t cp_v1_structured_volume_u32(uint64_t d, uint64_t h, uint64_t w, const uint32_t *src, uint64_t n,
    uint8_t op, const int32_t *offsets, uint64_t count, const double *heights, uint64_t len, uint8_t mode,
    double cval, uint32_t *dst, uint64_t m, uint32_t *work, uint64_t s);
int32_t cp_v1_structured_volume_i32(uint64_t d, uint64_t h, uint64_t w, const int32_t *src, uint64_t n,
    uint8_t op, const int32_t *offsets, uint64_t count, const double *heights, uint64_t len, uint8_t mode,
    double cval, int32_t *dst, uint64_t m, int32_t *work, uint64_t s);
/* Wide integer morphology. Counts are elements, including the Int64 row cache. */
int32_t cp_v1_structured_wide_volume_u8(uint64_t d, uint64_t h, uint64_t w, const uint8_t *src, uint64_t n,
    uint8_t op, const int32_t *offsets, uint64_t count, const int64_t *heights, uint64_t len, uint8_t mode,
    double cval, uint8_t *dst, uint64_t m, int64_t *work, uint64_t s);
int32_t cp_v1_structured_wide_volume_i8(uint64_t d, uint64_t h, uint64_t w, const int8_t *src, uint64_t n,
    uint8_t op, const int32_t *offsets, uint64_t count, const int64_t *heights, uint64_t len, uint8_t mode,
    double cval, int8_t *dst, uint64_t m, int64_t *work, uint64_t s);
int32_t cp_v1_structured_wide_volume_u16(uint64_t d, uint64_t h, uint64_t w, const uint16_t *src, uint64_t n,
    uint8_t op, const int32_t *offsets, uint64_t count, const int64_t *heights, uint64_t len, uint8_t mode,
    double cval, uint16_t *dst, uint64_t m, int64_t *work, uint64_t s);
int32_t cp_v1_structured_wide_volume_i16(uint64_t d, uint64_t h, uint64_t w, const int16_t *src, uint64_t n,
    uint8_t op, const int32_t *offsets, uint64_t count, const int64_t *heights, uint64_t len, uint8_t mode,
    double cval, int16_t *dst, uint64_t m, int64_t *work, uint64_t s);
int32_t cp_v1_structured_wide_volume_u32(uint64_t d, uint64_t h, uint64_t w, const uint32_t *src, uint64_t n,
    uint8_t op, const int32_t *offsets, uint64_t count, const int64_t *heights, uint64_t len, uint8_t mode,
    double cval, uint32_t *dst, uint64_t m, int64_t *work, uint64_t s);
int32_t cp_v1_structured_wide_volume_i32(uint64_t d, uint64_t h, uint64_t w, const int32_t *src, uint64_t n,
    uint8_t op, const int32_t *offsets, uint64_t count, const int64_t *heights, uint64_t len, uint8_t mode,
    double cval, int32_t *dst, uint64_t m, int64_t *work, uint64_t s);
int32_t cp_v1_structured_volume_f32(uint64_t d, uint64_t h, uint64_t w, const float *src, uint64_t n,
    uint8_t op, const int32_t *offsets, uint64_t count, const double *heights, uint64_t len, uint8_t mode,
    double cval, float *dst, uint64_t m, float *work, uint64_t s);
int32_t cp_v1_derivative_volume_f32(uint64_t d, uint64_t h, uint64_t w, const float *src, uint64_t n,
    const double *sigma, const uint64_t *radius, const uint8_t *orders, const uint8_t *axes, const uint8_t *modes,
    double cval, float *dst, uint64_t m, float *work, uint64_t s);
int32_t cp_v1_structured_volume_f64(uint64_t d, uint64_t h, uint64_t w, const double *src, uint64_t n,
    uint8_t op, const int32_t *offsets, uint64_t count, const double *heights, uint64_t len, uint8_t mode,
    double cval, double *dst, uint64_t m, double *work, uint64_t s);
int32_t cp_v1_derivative_volume_f64(uint64_t d, uint64_t h, uint64_t w, const double *src, uint64_t n,
    const double *sigma, const uint64_t *radius, const uint8_t *orders, const uint8_t *axes, const uint8_t *modes,
    double cval, double *dst, uint64_t m, double *work, uint64_t s);
/* Optional Python whole-array operations. Derivative workspace is reported
   in bytes. Integer application receives a double buffer counted in elements. */
int32_t cp_v1_derivative_workspace_bytes(uint64_t d, uint64_t h, uint64_t w,
    const double *sigma, const uint64_t *radius, const uint8_t *orders,
    const uint8_t *axes, const uint8_t *modes, uint64_t *bytes);
int32_t cp_v1_derivative_volume_u8(uint64_t d, uint64_t h, uint64_t w, const uint8_t *src, uint64_t n,
    const double *sigma, const uint64_t *radius, const uint8_t *orders, const uint8_t *axes, const uint8_t *modes,
    double cval, uint8_t *dst, uint64_t m, double *work, uint64_t s);
int32_t cp_v1_derivative_volume_i8(uint64_t d, uint64_t h, uint64_t w, const int8_t *src, uint64_t n,
    const double *sigma, const uint64_t *radius, const uint8_t *orders, const uint8_t *axes, const uint8_t *modes,
    double cval, int8_t *dst, uint64_t m, double *work, uint64_t s);
int32_t cp_v1_derivative_volume_u16(uint64_t d, uint64_t h, uint64_t w, const uint16_t *src, uint64_t n,
    const double *sigma, const uint64_t *radius, const uint8_t *orders, const uint8_t *axes, const uint8_t *modes,
    double cval, uint16_t *dst, uint64_t m, double *work, uint64_t s);
int32_t cp_v1_derivative_volume_i16(uint64_t d, uint64_t h, uint64_t w, const int16_t *src, uint64_t n,
    const double *sigma, const uint64_t *radius, const uint8_t *orders, const uint8_t *axes, const uint8_t *modes,
    double cval, int16_t *dst, uint64_t m, double *work, uint64_t s);
int32_t cp_v1_derivative_volume_u32(uint64_t d, uint64_t h, uint64_t w, const uint32_t *src, uint64_t n,
    const double *sigma, const uint64_t *radius, const uint8_t *orders, const uint8_t *axes, const uint8_t *modes,
    double cval, uint32_t *dst, uint64_t m, double *work, uint64_t s);
int32_t cp_v1_derivative_volume_i32(uint64_t d, uint64_t h, uint64_t w, const int32_t *src, uint64_t n,
    const double *sigma, const uint64_t *radius, const uint8_t *orders, const uint8_t *axes, const uint8_t *modes,
    double cval, int32_t *dst, uint64_t m, double *work, uint64_t s);
int32_t cp_v1_gaussian_propagate_f32(uint64_t d, uint64_t h, uint64_t w, const float *src, uint64_t n,
    const double *sigma, const uint64_t *radius, const uint8_t *orders, const uint8_t *axes, const uint8_t *modes,
    double cval, float *dst, uint64_t m, float *work, uint64_t s);
int32_t cp_v1_maximum_volume_f32_propagate(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const float *src,
    uint64_t srcLength, float *dst, uint64_t dstLength);
int32_t cp_v1_minimum_volume_f32_propagate(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const float *src,
    uint64_t srcLength, float *dst, uint64_t dstLength);
int32_t cp_v1_median_volume_f32_propagate(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const float *src,
    uint64_t srcLength, uint32_t radius, uint8_t reflect, float *dst, uint64_t dstLength,
    float *scratch, uint64_t scratchLength);
int32_t cp_v1_rectangle_volume_f32_propagate(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const float *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, float *dst, uint64_t dstLength, float *scratch,
    uint64_t scratchLength);
int32_t cp_v1_neighborhood_volume_f32_propagate(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const float *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, float *dst, uint64_t dstLength, float *scratch,
    uint64_t scratchLength);
int32_t cp_v1_gaussian_propagate_f64(uint64_t d, uint64_t h, uint64_t w, const double *src, uint64_t n,
    const double *sigma, const uint64_t *radius, const uint8_t *orders, const uint8_t *axes, const uint8_t *modes,
    double cval, double *dst, uint64_t m, double *work, uint64_t s);
int32_t cp_v1_maximum_volume_f64_propagate(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const double *src,
    uint64_t srcLength, double *dst, uint64_t dstLength);
int32_t cp_v1_minimum_volume_f64_propagate(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const double *src,
    uint64_t srcLength, double *dst, uint64_t dstLength);
int32_t cp_v1_median_volume_f64_propagate(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const double *src,
    uint64_t srcLength, uint32_t radius, uint8_t reflect, double *dst, uint64_t dstLength,
    double *scratch, uint64_t scratchLength);
int32_t cp_v1_rectangle_volume_f64_propagate(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const double *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, double *dst, uint64_t dstLength, double *scratch,
    uint64_t scratchLength);
int32_t cp_v1_neighborhood_volume_f64_propagate(
    uint64_t shapeDepth, uint64_t shapeHeight, uint64_t shapeWidth, const double *src,
    uint64_t srcLength, uint8_t operation, const int32_t *offsets, uint64_t offsetsLength,
    uint8_t boundary, double cval, double *dst, uint64_t dstLength, double *scratch,
    uint64_t scratchLength);
/* Positive ZYX element strides. n covers the reachable source span including
   gaps. The complete span must remain initialized, live and immutable. */
int32_t cp_v1_sample_strided_u8(uint64_t d, uint64_t h, uint64_t w, const uint8_t *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, uint8_t *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c,
    const uint64_t *steps);
int32_t cp_v1_spline_strided_u8(uint64_t d, uint64_t h, uint64_t w, const uint8_t *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, uint8_t *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c,
    uint8_t rank, double *work, uint64_t len,
    const uint64_t *steps);
int32_t cp_v1_sample_strided_i8(uint64_t d, uint64_t h, uint64_t w, const int8_t *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, int8_t *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c,
    const uint64_t *steps);
int32_t cp_v1_spline_strided_i8(uint64_t d, uint64_t h, uint64_t w, const int8_t *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, int8_t *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c,
    uint8_t rank, double *work, uint64_t len,
    const uint64_t *steps);
int32_t cp_v1_sample_strided_u16(uint64_t d, uint64_t h, uint64_t w, const uint16_t *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, uint16_t *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c,
    const uint64_t *steps);
int32_t cp_v1_spline_strided_u16(uint64_t d, uint64_t h, uint64_t w, const uint16_t *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, uint16_t *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c,
    uint8_t rank, double *work, uint64_t len,
    const uint64_t *steps);
int32_t cp_v1_sample_strided_i16(uint64_t d, uint64_t h, uint64_t w, const int16_t *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, int16_t *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c,
    const uint64_t *steps);
int32_t cp_v1_spline_strided_i16(uint64_t d, uint64_t h, uint64_t w, const int16_t *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, int16_t *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c,
    uint8_t rank, double *work, uint64_t len,
    const uint64_t *steps);
int32_t cp_v1_sample_strided_u32(uint64_t d, uint64_t h, uint64_t w, const uint32_t *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, uint32_t *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c,
    const uint64_t *steps);
int32_t cp_v1_spline_strided_u32(uint64_t d, uint64_t h, uint64_t w, const uint32_t *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, uint32_t *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c,
    uint8_t rank, double *work, uint64_t len,
    const uint64_t *steps);
int32_t cp_v1_sample_strided_i32(uint64_t d, uint64_t h, uint64_t w, const int32_t *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, int32_t *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c,
    const uint64_t *steps);
int32_t cp_v1_spline_strided_i32(uint64_t d, uint64_t h, uint64_t w, const int32_t *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, int32_t *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c,
    uint8_t rank, double *work, uint64_t len,
    const uint64_t *steps);
int32_t cp_v1_sample_strided_f32(uint64_t d, uint64_t h, uint64_t w, const float *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, float *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c,
    const uint64_t *steps);
int32_t cp_v1_spline_strided_f32(uint64_t d, uint64_t h, uint64_t w, const float *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, float *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c,
    uint8_t rank, double *work, uint64_t len,
    const uint64_t *steps);
int32_t cp_v1_sample_strided_f64(uint64_t d, uint64_t h, uint64_t w, const double *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, double *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c,
    const uint64_t *steps);
int32_t cp_v1_spline_strided_f64(uint64_t d, uint64_t h, uint64_t w, const double *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, double *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c,
    uint8_t rank, double *work, uint64_t len,
    const uint64_t *steps);
int32_t cp_v1_sample_strided_u64(uint64_t d, uint64_t h, uint64_t w, const uint64_t *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, uint64_t *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c,
    const uint64_t *steps);
int32_t cp_v1_sample_strided_i64(uint64_t d, uint64_t h, uint64_t w, const int64_t *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, int64_t *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c,
    const uint64_t *steps);
int32_t cp_v1_sample_strided_mask(uint64_t d, uint64_t h, uint64_t w, const uint8_t *src, uint64_t n,
    uint64_t od, uint64_t oh, uint64_t ow, uint8_t *dst, uint64_t m, uint8_t operation, uint8_t order,
    uint8_t mode, double fill, const double *a, const double *b, const double *c,
    const uint64_t *steps);
#ifdef __cplusplus
}
#endif
#endif
