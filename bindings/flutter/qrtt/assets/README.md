# assets

`data/` holds the reference tables, `tokens.txt` and the Silero VAD model, `models/`
holds the VAD model the pubspec lists. They come from the upstream project:

```
https://raw.githubusercontent.com/Iam-Muslim/QuranReciteToText/HEAD/data/...
https://raw.githubusercontent.com/snakers4/silero-vad/1e261b036686cd0017d500ee96acd1c4ba572a9d/src/silero_vad/data/silero_vad_half.onnx
```

16 MB, not in git; they ship in the release zip. `tool/fetch_data.sh` re-downloads them.
