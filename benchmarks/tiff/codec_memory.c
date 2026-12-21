/* Link against the same libdeflate archive as libdeflate-sys. Independent
   process, no change to the allocator in the production TIFF library. */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <libdeflate.h>

static size_t requested, calls;
static void *counted(size_t n) {
    requested += n;
    ++calls;
    return malloc(n);
}

int main(void) {
    struct libdeflate_options opts = {0};
    opts.sizeof_options = sizeof(opts);
    opts.malloc_func = counted;
    opts.free_func = free;
    struct libdeflate_decompressor *d = libdeflate_alloc_decompressor_ex(&opts);
    assert(d);
    printf("decoder,%zu,%zu\n", calls, requested);
    libdeflate_free_decompressor(d);
    for (int level = 1; level <= 9; ++level) {
        requested = calls = 0;
        struct libdeflate_compressor *c = libdeflate_alloc_compressor_ex(level, &opts);
        assert(c);
        printf("level%d,%zu,%zu\n", level, calls, requested);
        libdeflate_free_compressor(c);
    }
}
