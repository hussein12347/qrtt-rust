plugins {
    id("com.android.library")
    kotlin("android")
}

group = "dev.qrtt"

android {
    namespace = "dev.qrtt"
    compileSdk = 34
    defaultConfig {
        minSdk = 24
        // Ship one folder per ABI under src/main/jniLibs/<abi>/libqrtt_vad.so
        ndk { abiFilters += listOf("arm64-v8a", "armeabi-v7a", "x86_64") }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
}

dependencies {
    // JNA is the whole binding layer: it calls the C ABI in libqrtt_vad.so directly.
    api("net.java.dev.jna:jna:5.14.0@aar")
    // ONNX Runtime, the version the engine is built against. Gradle puts
    // libonnxruntime.so into the APK for every ABI.
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.23.2")
}
