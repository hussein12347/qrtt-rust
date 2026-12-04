package dev.qrtt

import android.content.Context
import java.io.File

/**
 * The data this library ships: the reference tables, `tokens.txt`, the Silero VAD model
 * and the qiraat mappings, about 16 MB, inside the AAR's assets.
 *
 * Call [install] once before creating an engine. It copies them into the app's files dir
 * and returns that directory, which is what [QrttEngine.create] takes as `dataDir`. On
 * later launches the files are already there and nothing is copied.
 */
object QrttData {
    private const val ROOT = "qrtt-data"

    fun install(context: Context, into: File = File(context.filesDir, "qrtt/data")): File {
        if (File(into, "onnx/silero_vad_half.onnx").isFile) return into
        copyDir(context, ROOT, into)
        return into
    }

    private fun copyDir(context: Context, assetPath: String, target: File) {
        val children = context.assets.list(assetPath) ?: emptyArray()
        if (children.isEmpty()) {
            target.parentFile?.mkdirs()
            context.assets.open(assetPath).use { input ->
                target.outputStream().use { output -> input.copyTo(output, 64 * 1024) }
            }
            return
        }
        target.mkdirs()
        for (child in children) {
            copyDir(context, "$assetPath/$child", File(target, child))
        }
    }
}
