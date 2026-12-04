import CQrtt
import Foundation

public struct QrttError: Error, CustomStringConvertible {
    public let message: String
    public var description: String { "QrttError: \(message)" }
}

/// The five artifact documents, keyed by file name.
public struct QrttResult {
    public let artifacts: [String: Any]
    public var output: [String: Any] { artifacts["output.json"] as? [String: Any] ?? [:] }
    public var phonemes: [String: Any] { artifacts["ctc_aligned_phonemes.json"] as? [String: Any] ?? [:] }
    public var raw: [String: Any] { artifacts["raw_transcription.json"] as? [String: Any] ?? [:] }
    public var recovery: [String: Any] { artifacts["recovered_speech.json"] as? [String: Any] ?? [:] }
    public var qurancaption: [String: Any] { artifacts["qurancaption_segments.json"] as? [String: Any] ?? [:] }
}

/// Swift wrapper over the Rust engine. No timing logic here: audio in, JSON out.
public final class QrttEngine {
    private let handle: OpaquePointer

    /// - Parameter dataDir: directory holding `onnx/` and the reference files (the
    ///   release bundle's `data/`, copied into Application Support on first launch).
    public init(dataDir: String, qiraat: String = "hafs", blankPenalty: Float = 4.0, threads: Int32 = 1) throws {
        guard qrtt_abi_version() == 1 else {
            throw QrttError(message: "qrtt ABI mismatch: library \(qrtt_abi_version()), binding 1")
        }
        guard let h = dataDir.withCString({ d in
            qiraat.withCString { q in qrtt_engine_new(d, q, blankPenalty, threads) }
        }) else {
            throw QrttError(message: "qrtt_engine_new returned null")
        }
        handle = OpaquePointer(h)
    }

    deinit { qrtt_engine_free(UnsafeMutableRawPointer(handle)) }

    /// Transcribes an audio file. Rust decodes mp3/wav/flac/ogg.
    public func transcribe(file path: String) throws -> QrttResult {
        let raw = path.withCString { qrtt_run_file(UnsafeRawPointer(handle), $0) }
        return try parse(raw)
    }

    /// Transcribes mono f32 PCM at 16 kHz (AVAudioConverter can produce it).
    public func transcribe(pcm: [Float], sampleRate: UInt32 = 16000) throws -> QrttResult {
        guard sampleRate == 16000 else { throw QrttError(message: "sampleRate must be 16000") }
        let raw = pcm.withUnsafeBufferPointer { buf in
            qrtt_run_pcm(UnsafeRawPointer(handle), buf.baseAddress, buf.count, sampleRate)
        }
        return try parse(raw)
    }

    private func parse(_ ptr: UnsafeMutablePointer<CChar>?) throws -> QrttResult {
        guard let ptr else { throw QrttError(message: "engine returned null") }
        defer { qrtt_string_free(ptr) }
        let text = String(cString: ptr)
        guard let data = text.data(using: .utf8),
              let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw QrttError(message: "bad JSON from engine")
        }
        guard root["ok"] as? Bool == true else {
            throw QrttError(message: root["error"] as? String ?? "unknown error")
        }
        let arts = root["artifacts"] as? [String: Any] ?? [:]
        return QrttResult(artifacts: arts)
    }
}
