package dev.qrtt.example

import android.os.Bundle
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import dev.qrtt.QrttEngine
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.GlobalScope
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

class MainActivity : AppCompatActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val status = TextView(this)
        val button = Button(this).apply { text = "Transcribe sample.mp3" }
        setContentView(LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(button)
            addView(status)
        })

        // Copy data/ out of assets on first launch, then point the engine at it.
        val dataDir = File(filesDir, "data")
        if (!dataDir.exists()) dataDir.mkdirs()

        button.setOnClickListener {
            status.text = "Transcribing..."
            GlobalScope.launch {
                val text = withContext(Dispatchers.IO) {
                    try {
                        QrttEngine.create(dataDir.absolutePath).use { engine ->
                            val audio = File(getExternalFilesDir(null), "sample.mp3")
                            val out = engine.transcribeFile(audio.absolutePath)
                            val surahs = out.output.getJSONArray("surahs")
                            buildString {
                                for (i in 0 until surahs.length()) {
                                    val ayahs = surahs.getJSONObject(i).optJSONArray("ayahs") ?: continue
                                    for (j in 0 until ayahs.length()) {
                                        val segments = ayahs.getJSONObject(j).optJSONArray("segments") ?: continue
                                        for (k in 0 until segments.length()) {
                                            val words = segments.getJSONObject(k).optJSONArray("words") ?: continue
                                            for (m in 0 until words.length()) {
                                                val w = words.getJSONObject(m)
                                                append(w.optString("word")).append("  ")
                                                    .append(w.optDouble("start")).append("s - ")
                                                    .append(w.optDouble("end")).append("s\n")
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    } catch (e: Exception) {
                        "Failed: ${e.message}"
                    }
                }
                status.text = text
            }
        }
    }
}
