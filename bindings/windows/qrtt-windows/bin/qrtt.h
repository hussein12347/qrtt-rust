/* qrtt.h - C ABI of the Quran Recite To Text - Rust engine.
 *
 * Link libqrtt_vad.a / libqrtt_vad.so / qrtt_vad.dll, or load it at runtime.
 * Every function that returns char* gives you a heap JSON string that you must
 * release with qrtt_string_free. Results look like:
 *
 *   {"ok":true,"artifacts":{"output.json":{...},"ctc_aligned_phonemes.json":{...},...}}
 *   {"ok":false,"error":"..."}
 *
 * Audio: qrtt_run_file decodes the file inside Rust (miniaudio), so mp3/wav/flac/ogg
 * work on every native platform. qrtt_run_pcm takes mono f32 at 16 kHz; that is the
 * path for browsers and for hosts that already decoded audio themselves.
 *
 * The models load on the first run and stay loaded, so reuse the handle.
 * A handle is not thread safe. Use one handle per thread or serialise calls.
 */
#ifndef QRTT_H
#define QRTT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QRTT_ABI_VERSION 1

typedef struct QrttEngine QrttEngine;

/* data_dir holds onnx/ (models, tokens) and the reference JSON. qiraat is "hafs"
 * unless you need a variant. blank_penalty <= 0 means the default (4.0).
 * threads <= 0 leaves the ONNX thread count at its default. */
QrttEngine *qrtt_engine_new(const char *data_dir, const char *qiraat, float blank_penalty, int32_t threads);

void qrtt_engine_free(QrttEngine *engine);

/* Keys: "model", "zip_model", "tokens", "qiraat", "letters" ("0"/"1"), "blank_penalty",
 * "threads". Returns 0 on success, -1 on a bad key or value. */
int32_t qrtt_engine_set(QrttEngine *engine, const char *key, const char *value);

/* Decodes and transcribes an audio file. */
char *qrtt_run_file(QrttEngine *engine, const char *audio_path);

/* Transcribes mono f32 samples. sample_rate must be 16000. */
char *qrtt_run_pcm(QrttEngine *engine, const float *samples, size_t n, uint32_t sample_rate);

void qrtt_string_free(char *s);

uint32_t qrtt_abi_version(void);

/* Static storage, do not free. */
const char *qrtt_version(void);

#ifdef __cplusplus
}
#endif

#endif /* QRTT_H */
