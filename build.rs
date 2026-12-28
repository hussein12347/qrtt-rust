use std::env;

fn main() {
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();

    // The wasm build has no C audio decoder (the host decodes and calls qrtt_run_pcm).
    if arch == "wasm32" {
        println!("cargo:rustc-cfg=qrtt_no_decoder");
        return;
    }

    // The pypi miniaudio wheel the Python app decodes with is built with fast-math
    // codegen (FTZ/DAZ + reassociation). -Ofast on the shim reproduces that PCM to
    // within a few 1e-5 samples in near-silence, versus 58% of samples differing at -O2.
    // The user accepted this residual decoder difference (decision 2026-12-03): the shared
    // build stays on the Rust side and the Python reference is not modified. Keep -Ofast,
    // it is the closest match to the wheel.
    // Bit-exact PCM vs the pyminiaudio 1.71 manylinux wheel: it is built with GCC 14.2, flags
    // "-g1 -O3 -ffast-math" + python's "-fPIC -fwrapv", macros below. Verified 0 differing samples with
    // GCC 14.2.0 (conda-forge) and -march=x86-64 -mtune=generic. Another GCC version changes float
    // rounding (GCC 11.4: 92k of 4.1M samples differ). Set QRTT_CC to a GCC 14.2 binary.
    //
    // Bit-exactness is only claimed for x86_64 with GCC 14.2 and these flags. Other
    // architectures and compilers build fine but decode with different float rounding,
    // so their PCM can differ in the last bits from the Python reference.
    let mut ma = cc::Build::new();
    if let Ok(cc) = env::var("QRTT_CC") {
        ma.compiler(cc);
    }
    let is_msvc = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default() == "msvc";
    ma.no_default_flags(true)
        .file("csrc/shim.c")
        .file("csrc/stb_vorbis_impl.c")
        .include("csrc")
        .define("MA_NO_GENERATION", "1")
        .define("MA_NO_ENCODING", "1")
        .define("MA_NO_RESOURCE_MANAGER", "1")
        .define("MA_NO_NODE_GRAPH", "1")
        .define("MA_NO_ENGINE", "1");
    if is_msvc {
        ma.flag("/O2").flag("/fp:fast");
    } else {
        ma.flag("-g1")
            .flag("-O3")
            .flag("-ffast-math")
            .flag("-fPIC")
            .flag("-fwrapv");
        // These two flags are part of the Linux GCC 14.2 match with the Python wheel.
        // Other targets use their own defaults; clang and MSVC reject -mtune=generic.
        if arch == "x86_64" && os == "linux" {
            ma.flag("-march=x86-64").flag("-mtune=generic");
        }
    }
    ma.compile("qrtt_miniaudio");

    cc::Build::new()
        .cpp(true)
        .file("csrc/pocket_shim.cpp")
        .include("csrc")
        .flag_if_supported("-O2")
        .compile("qrtt_pocketfft");

    // miniaudio needs the platform audio/thread libraries.
    if os != "windows" {
        println!("cargo:rustc-link-lib=m");
    }
    match os.as_str() {
        "linux" | "freebsd" => {
            println!("cargo:rustc-link-lib=pthread");
            println!("cargo:rustc-link-lib=dl");
        }
        // Android has no separate libpthread: pthread lives in libc.
        "android" => {
            println!("cargo:rustc-link-lib=dl");
        }
        "macos" | "ios" => {
            println!("cargo:rustc-link-lib=framework=CoreFoundation");
            println!("cargo:rustc-link-lib=framework=AudioToolbox");
            println!("cargo:rustc-link-lib=c++");
        }
        _ => {}
    }
    println!("cargo:rerun-if-changed=csrc/shim.c");
    println!("cargo:rerun-if-env-changed=QRTT_CC");
}
