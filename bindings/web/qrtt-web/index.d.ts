import type * as Ort from 'onnxruntime-web';

type OrtModule = Pick<typeof Ort, 'InferenceSession' | 'Tensor'>;

export interface QrttWord {
  word: string;
  /** `surah:ayah:word`. */
  location: string;
  /** Seconds. */
  start: number;
  end: number;
  score: number;
  [key: string]: unknown;
}

export interface QrttSegment {
  segment: number;
  start: number;
  end: number;
  words: QrttWord[];
  [key: string]: unknown;
}

export interface QrttAyah {
  ayah: number;
  start: number;
  end: number;
  matched_ref?: string | null;
  segments: QrttSegment[];
  [key: string]: unknown;
}

export interface QrttSurah {
  surah: number;
  ayahs: QrttAyah[];
  [key: string]: unknown;
}

export interface QrttResult {
  total_surahs: number;
  surahs: QrttSurah[];
  /** Everything recited, in time order. */
  segments: Record<string, unknown>[];
}

export interface AlignOptions {
  /** A qiraa or rawi name, for example `hafs`, `warsh`, `qaloon`. Default `hafs`. */
  qiraat?: string;
  /** Default 4. */
  blankPenalty?: number;
  onProgress?(progress: { stage: 'vad' | 'transcribing' | 'aligning'; percent: number }): void;
  signal?: AbortSignal;
}

export declare class QrttError extends Error {}

export declare class QrttEngine {
  /** Fetches the engine, the models and the reference data. `assets` is the URL of the data folder. */
  static load(options: {
    ort: OrtModule;
    assets: string;
    wasm?: string | URL;
    fetch?: typeof fetch;
  }): Promise<QrttEngine>;

  /** Starts the engine from bytes and ONNX sessions you already have. */
  static create(options: {
    ort: Pick<OrtModule, 'Tensor'>;
    wasm: BufferSource;
    vad: Ort.InferenceSession;
    ctc: Ort.InferenceSession;
    verses: Uint8Array;
    refNorm: Uint8Array;
    phIndex: Uint8Array;
    tokens: Uint8Array;
    surahInfo: Uint8Array;
    /** Returns `mappings/<name>.json`. Needed for any qiraa other than Hafs. */
    loadMapping?(name: string): Promise<Uint8Array>;
  }): Promise<QrttEngine>;

  /** Aligns 16 kHz mono samples. One recording at a time per engine. */
  align(pcm: Float32Array, options?: AlignOptions): Promise<QrttResult>;
}

/** Decodes any audio file the browser can play into 16 kHz mono samples. */
export declare function decodeToPcm16k(file: ArrayBuffer): Promise<Float32Array>;
