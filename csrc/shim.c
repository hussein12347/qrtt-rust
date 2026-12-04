/* Same translation unit as the pyminiaudio 1.71 wheel (build_ffi_module.py): same defines, same include order. */
#include <stdint.h>
#include <stdlib.h>
#define DR_FLAC_NO_OGG
#define STB_VORBIS_HEADER_ONLY
#include "stb_vorbis.c"
#define MINIAUDIO_IMPLEMENTATION
#include "miniaudio.h"

int qrtt_decode_file(const char *path, unsigned long long *out_frames, void **out_ptr) {
    ma_decoder_config cfg = ma_decoder_config_init(ma_format_f32, 1, 16000);
    cfg.ditherMode = ma_dither_mode_none;
    ma_uint64 frames = 0;
    void *mem = NULL;
    ma_result r = ma_decode_file(path, &cfg, &frames, &mem);
    if (r != MA_SUCCESS) { *out_frames = 0; *out_ptr = NULL; return (int)r; }
    *out_frames = (unsigned long long)frames;
    *out_ptr = mem;
    return 0;
}

int qrtt_decode_memory(const void *data, unsigned long long len, unsigned long long *out_frames, void **out_ptr) {
    ma_decoder_config cfg = ma_decoder_config_init(ma_format_f32, 1, 16000);
    cfg.ditherMode = ma_dither_mode_none;
    ma_uint64 frames = 0;
    void *mem = NULL;
    ma_result r = ma_decode_memory(data, (size_t)len, &cfg, &frames, &mem);
    if (r != MA_SUCCESS) { *out_frames = 0; *out_ptr = NULL; return (int)r; }
    *out_frames = (unsigned long long)frames;
    *out_ptr = mem;
    return 0;
}

void qrtt_free(void *p) { if (p) { ma_free(p, NULL); } }
