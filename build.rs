use std::env;

fn main() {
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();

    // The wasm build has no C audio decoder (the host decodes and calls qrtt_run_pcm).
    if arch == "wasm32" {
        println!("cargo:rustc-cfg=qrtt_no_decoder");
        return;
    }

    // The decoded samples must equal those of Python's miniaudio wheel. The wheel is built with MSVC
    // /O2 on Windows, and with GCC 14.2 and the flags below on Linux, where another GCC rounds
    // differently: set QRTT_CC to GCC 14.2 there.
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
        ma.flag("/O2");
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
