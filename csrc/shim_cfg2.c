#define MINIAUDIO_IMPLEMENTATION
#include "miniaudio.h"
#include <stdlib.h>

int qrtt_decode_cfg(const char *path, int rate, int channels, unsigned long long *out_frames, void **out_ptr) {
    ma_decoder_config cfg = ma_decoder_config_init(ma_format_f32, (ma_uint32)channels, (ma_uint32)rate);
    cfg.ditherMode = ma_dither_mode_none;
    ma_uint64 frames = 0;
    void *mem = NULL;
    ma_result r = ma_decode_file(path, &cfg, &frames, &mem);
    if (r != MA_SUCCESS) { *out_frames = 0; *out_ptr = NULL; return (int)r; }
    *out_frames = (unsigned long long)frames;
    *out_ptr = mem;
    return 0;
}

void qrtt_free(void *p) { if (p) { ma_free(p, NULL); } }
