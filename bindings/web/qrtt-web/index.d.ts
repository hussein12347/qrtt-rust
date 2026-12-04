export interface QrttWord {
  word: string;
  start: number;
  end: number;
  [key: string]: unknown;
}

export interface QrttSegment {
  segment: number;
  start: number;
  end: number;
  transcribed_text: string;
  words?: QrttWord[];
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

export interface QrttArtifacts {
  'output.json': { total_surahs: number; surahs: QrttSurah[]; [key: string]: unknown };
  'ctc_aligned_phonemes.json': Record<string, unknown>;
  'raw_transcription.json': Record<string, unknown>;
  'recovered_speech.json': Record<string, unknown>;
  'qurancaption_segments.json': Record<string, unknown>;
}

export interface QrttResponse {
  ok: true;
  artifacts: QrttArtifacts;
}

export interface QrttClientOptions {
  baseUrl?: string;
  qiraat?: string;
  blankPenalty?: number;
}

export declare class QrttError extends Error {
  status?: number;
  constructor(message: string, status?: number);
}

export declare class QrttClient {
  constructor(options?: QrttClientOptions);
  baseUrl: string;
  qiraat: string;
  blankPenalty: number;
  health(): Promise<boolean>;
  transcribeFile(
    audio: Blob | File | ArrayBuffer | Uint8Array | string,
    options?: { qiraat?: string; blankPenalty?: number }
  ): Promise<QrttResponse>;
  transcribePcm(samples: Float32Array | number[], options?: { qiraat?: string }): Promise<QrttResponse>;
}

export declare function decodeToPcm16k(arrayBuffer: ArrayBuffer): Promise<Float32Array>;
