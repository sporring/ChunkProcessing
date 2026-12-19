/* Benchmark only. Full native-endian, single-strip UInt16 grayscale pages. */
#include <tiffio.h>
#include <stdint.h>
#ifdef _WIN32
#include <windows.h>
#endif

int cp_page(const char *path, uint16_t *buf, int h, int w, int compressed, int write) {
    if (!buf || h <= 0 || w <= 0 || (int64_t)h*w > INT32_MAX/2) return 1;
    const tmsize_t bytes = (tmsize_t)h*w*2;
    const char *mode = write ? "w" : "rc";
#ifdef _WIN32
    wchar_t file[32768];
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, file, 32768)) return 1;
    TIFF *t = TIFFOpenW(file, mode);
#else
    TIFF *t = TIFFOpen(path, mode);
#endif
    if (!t) return 1;
    int ok;
    if (write) {
        ok = TIFFSetField(t, TIFFTAG_IMAGEWIDTH, w)
          && TIFFSetField(t, TIFFTAG_IMAGELENGTH, h)
          && TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, 16)
          && TIFFSetField(t, TIFFTAG_SAMPLESPERPIXEL, 1)
          && TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, h)
          && TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK)
          && TIFFSetField(t, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG)
          && TIFFSetField(t, TIFFTAG_COMPRESSION, compressed ? COMPRESSION_ADOBE_DEFLATE : COMPRESSION_NONE)
          && (!compressed || TIFFSetField(t, TIFFTAG_ZIPQUALITY, 6))
          && TIFFWriteEncodedStrip(t, 0, buf, bytes) == bytes
          && TIFFWriteDirectory(t);
    } else {
        ok = TIFFNumberOfStrips(t) == 1 && TIFFReadEncodedStrip(t, 0, buf, bytes) == bytes;
    }
    TIFFClose(t);
    return !ok;
}
