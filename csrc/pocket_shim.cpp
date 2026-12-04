// Thin C ABI around the exact pocketfft header numpy uses (mreineck/pocketfft @ 33ae5dc9).
#include "pocketfft_hdronly.h"
#include <complex>
#include <vector>

extern "C" int qrtt_rfft_f32(const float *in, unsigned long long n, float *out_re, float *out_im) {
    try {
        pocketfft::shape_t shape{static_cast<size_t>(n)};
        pocketfft::stride_t stride_in{sizeof(float)};
        pocketfft::stride_t stride_out{sizeof(std::complex<float>)};
        pocketfft::shape_t axes{0};
        std::vector<std::complex<float>> out(static_cast<size_t>(n) / 2 + 1);
        pocketfft::r2c(shape, stride_in, stride_out, axes, true, in, out.data(), 1.0f, 1);
        for (size_t i = 0; i < out.size(); ++i) {
            out_re[i] = out[i].real();
            out_im[i] = out[i].imag();
        }
        return 0;
    } catch (...) {
        return 1;
    }
}

// numpy's np.fft.rfft on float32 input computes in double precision and only
// then rounds the complex result to complex64. This entry point mirrors that.
extern "C" int qrtt_rfft_f64(const double *in, unsigned long long n, double *out_re, double *out_im) {
    try {
        pocketfft::shape_t shape{static_cast<size_t>(n)};
        pocketfft::stride_t stride_in{sizeof(double)};
        pocketfft::stride_t stride_out{sizeof(std::complex<double>)};
        pocketfft::shape_t axes{0};
        std::vector<std::complex<double>> out(static_cast<size_t>(n) / 2 + 1);
        pocketfft::r2c(shape, stride_in, stride_out, axes, true, in, out.data(), 1.0, 1);
        for (size_t i = 0; i < out.size(); ++i) {
            out_re[i] = out[i].real();
            out_im[i] = out[i].imag();
        }
        return 0;
    } catch (...) {
        return 1;
    }
}
