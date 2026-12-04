// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "QrttEngine",
    platforms: [.macOS(.v12), .iOS(.v15)],
    products: [
        .library(name: "QrttEngine", targets: ["QrttEngine"]),
        .executable(name: "qrtt-example", targets: ["QrttExample"]),
    ],
    targets: [
        // Header for the Rust engine's C ABI. The compiled library is linked below.
        .target(name: "CQrtt", path: "Sources/CQrtt"),
        .target(
            name: "QrttEngine",
            dependencies: ["CQrtt"],
            path: "Sources/QrttEngine",
            linkerSettings: [
                // Drop libqrtt_vad.a (iOS/macOS build) into ../lib, relative to this package.
                .unsafeFlags(["-L", "../lib"]),
                .linkedLibrary("qrtt_vad"),
                .linkedFramework("CoreFoundation"),
                .linkedFramework("AudioToolbox"),
                .linkedLibrary("c++"),
            ]
        ),
        .executableTarget(
            name: "QrttExample",
            dependencies: ["QrttEngine"],
            path: "Sources/QrttExample"
        ),
    ]
)
