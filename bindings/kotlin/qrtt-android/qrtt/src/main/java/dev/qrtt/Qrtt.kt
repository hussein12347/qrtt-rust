package dev.qrtt

import com.sun.jna.Library
import com.sun.jna.Native
import com.sun.jna.NativeLong
import com.sun.jna.Pointer
import org.json.JSONObject

/**
 * Thin JNA binding over the Rust engine's C ABI. No timing logic lives here: Kotlin
 * passes audio in and gets JSON back.
 */
private interface QrttLibrary : Library {
    fun qrtt_engine_new(dataDir: String, qiraat: String, blankPenalty: Float, threads: Int): Pointer?
    fun qrtt_engine_free(engine: Pointer?)
    fun qrtt_engine_set(engine: Pointer?, key: String, value: String): Int
    fun qrtt_run_file(engine: Pointer?, audioPath: String): Pointer?
    fun qrtt_run_pcm(engine: Pointer?, samples: FloatArray, n: NativeLong, sampleRate: Int): Pointer?
    fun qrtt_string_free(s: Pointer?)
    fun qrtt_abi_version(): Int
}

class QrttException(message: String) : Exception(message)

/** The artifact documents, keyed by file name. */
class QrttResult(private val artifacts: Map<String, JSONObject>) {
    operator fun get(name: String): JSONObject? = artifacts[name]
    val output: JSONObject get() = artifacts.getValue("output.json")
    val phonemes: JSONObject get() = artifacts.getValue("ctc_aligned_phonemes.json")
    val raw: JSONObject get() = artifacts.getValue("raw_transcription.json")
    val recovery: JSONObject get() = artifacts.getValue("recovered_speech.json")
}

class QrttEngine private constructor(private val handle: Pointer) : java.io.Closeable {

    companion object {
        private val lib: QrttLibrary by lazy { Native.load("qrtt_vad", QrttLibrary::class.java) }

        /**
         * @param dataDir directory holding `onnx/` and the reference files. Use
         *   [QrttData.install] to get one: it copies what this library ships.
         * @param modelPath the CTC model, `zipformer_p_arabic_v3.int8.onnx`. This is the
         *   only file the app supplies; the download link is in the README. Null leaves
         *   the engine's default, `<dataDir>/onnx/zipformer_p_arabic_v3.int8.onnx`.
         * @param threads 0 is the engine's default; the model's output depends slightly on it.
         */
        fun create(
            dataDir: String,
            modelPath: String? = null,
            qiraat: String = "hafs",
            blankPenalty: Float = 4.0f,
            threads: Int = 0,
        ): QrttEngine {
            val abi = lib.qrtt_abi_version()
            if (abi != 1) throw QrttException("qrtt ABI mismatch: library $abi, binding 1")
            val h = lib.qrtt_engine_new(dataDir, qiraat, blankPenalty, threads)
                ?: throw QrttException("qrtt_engine_new returned null")
            if (modelPath != null) {
                if (!java.io.File(modelPath).isFile) {
                    lib.qrtt_engine_free(h)
                    throw QrttException("model file not found: $modelPath")
                }
                if (lib.qrtt_engine_set(h, "zip_model", modelPath) != 0) {
                    lib.qrtt_engine_free(h)
                    throw QrttException("the engine rejected the model path")
                }
            }
            return QrttEngine(h)
        }
    }

    /** Transcribes an audio file; Rust decodes mp3/wav/flac/ogg. */
    fun transcribeFile(path: String): QrttResult = parse(lib.qrtt_run_file(handle, path))

    /** Transcribes mono f32 PCM at 16 kHz. */
    fun transcribePcm(samples: FloatArray, sampleRate: Int = 16000): QrttResult {
        require(sampleRate == 16000) { "sampleRate must be 16000" }
        return parse(lib.qrtt_run_pcm(handle, samples, NativeLong(samples.size.toLong()), sampleRate))
    }

    private fun parse(ptr: Pointer?): QrttResult {
        if (ptr == null) throw QrttException("engine returned null")
        val text = try { ptr.getString(0, "UTF-8") } finally { lib.qrtt_string_free(ptr) }
        val root = JSONObject(text)
        if (!root.optBoolean("ok")) throw QrttException(root.optString("error", "unknown error"))
        val arts = root.getJSONObject("artifacts")
        val map = arts.keys().asSequence().associateWith { arts.getJSONObject(it) }
        return QrttResult(map)
    }

    override fun close() {
        lib.qrtt_engine_free(handle)
    }
}
