use std::env::var;

fn main() {
    let target = |name: &str| var(format!("CARGO_CFG_TARGET_{name}")).unwrap_or_default();
    let (arch, os) = (target("ARCH"), target("OS"));
    // A browser decodes the audio itself, so the wasm build has no C code.
    if arch == "wasm32" {
        return;
    }

    // The decoded samples must equal those of Python's miniaudio wheel. The wheel is built with MSVC
    // /O2 on Windows, and with GCC 14.2 and the flags below on Linux, where another GCC rounds
    // differently: set QRTT_CC to GCC 14.2 there.
    let mut audio = cc::Build::new();
    if let Ok(cc) = var("QRTT_CC") {
        audio.compiler(cc);
    }
    audio.no_default_flags(true).files(["csrc/shim.c", "csrc/stb_vorbis_impl.c"]).include("csrc");
    for part in ["GENERATION", "ENCODING", "RESOURCE_MANAGER", "NODE_GRAPH", "ENGINE"] {
        audio.define(&format!("MA_NO_{part}"), "1");
    }
    if target("ENV") == "msvc" {
        audio.flag("/O2");
    } else {
        audio.flags(["-g1", "-O3", "-ffast-math", "-fPIC", "-fwrapv"]);
        if arch == "x86_64" && os == "linux" {
            audio.flags(["-march=x86-64", "-mtune=generic"]);
        }
    }
    audio.compile("qrtt_miniaudio");
    let mut fft = cc::Build::new();
    fft.cpp(true).file("csrc/pocket_shim.cpp").include("csrc").flag_if_supported("-O2").compile("qrtt_pocketfft");

    // The system libraries miniaudio needs.
    let libraries: &[&str] = match os.as_str() {
        "windows" => &[],
        "linux" | "freebsd" => &["m", "pthread", "dl"],
        "android" => &["m", "dl"],
        "macos" | "ios" => &["m", "framework=CoreFoundation", "framework=AudioToolbox", "c++"],
        _ => &["m"],
    };
    libraries.iter().for_each(|library| println!("cargo:rustc-link-lib={library}"));
    println!("cargo:rerun-if-changed=csrc");
    println!("cargo:rerun-if-env-changed=QRTT_CC");
}
