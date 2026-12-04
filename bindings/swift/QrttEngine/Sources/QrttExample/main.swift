import Foundation
import QrttEngine

// Usage: qrtt-example <data dir> <audio file>
let args = CommandLine.arguments
guard args.count >= 3 else {
    print("usage: qrtt-example <data-dir> <audio-file>")
    exit(2)
}
do {
    let engine = try QrttEngine(dataDir: args[1])
    let result = try engine.transcribe(file: args[2])
    let surahs = result.output["surahs"] as? [[String: Any]] ?? []
    for surah in surahs {
        for ayah in surah["ayahs"] as? [[String: Any]] ?? [] {
            for seg in ayah["segments"] as? [[String: Any]] ?? [] {
                for w in seg["words"] as? [[String: Any]] ?? [] {
                    let word = w["word"] as? String ?? ""
                    let start = w["start"] as? Double ?? 0
                    let end = w["end"] as? Double ?? 0
                    print("\(word)  \(start)s - \(end)s")
                }
            }
        }
    }
} catch {
    print("error: \(error)")
    exit(1)
}
