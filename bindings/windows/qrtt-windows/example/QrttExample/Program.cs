using System.Runtime.InteropServices;
using System.Text.Json;

internal static class Qrtt
{
    private const string Lib = "qrtt_vad";

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    private static extern IntPtr qrtt_engine_new(
        [MarshalAs(UnmanagedType.LPUTF8Str)] string dataDir, [MarshalAs(UnmanagedType.LPUTF8Str)] string qiraat, float blankPenalty, int threads);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    private static extern void qrtt_engine_free(IntPtr engine);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    private static extern IntPtr qrtt_run_file(IntPtr engine, [MarshalAs(UnmanagedType.LPUTF8Str)] string audioPath);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    private static extern void qrtt_string_free(IntPtr s);

    public static JsonDocument Transcribe(string dataDir, string audioPath)
    {
        IntPtr engine = qrtt_engine_new(dataDir, "hafs", 0, 0);
        if (engine == IntPtr.Zero) throw new InvalidOperationException("qrtt_engine_new returned null");
        try
        {
            IntPtr raw = qrtt_run_file(engine, audioPath);
            if (raw == IntPtr.Zero) throw new InvalidOperationException("engine returned null");
            try
            {
                string json = Marshal.PtrToStringUTF8(raw) ?? "";
                var doc = JsonDocument.Parse(json);
                if (!doc.RootElement.GetProperty("ok").GetBoolean())
                    throw new InvalidOperationException(doc.RootElement.GetProperty("error").GetString());
                return doc;
            }
            finally { qrtt_string_free(raw); }
        }
        finally { qrtt_engine_free(engine); }
    }
}

internal static class Program
{
    private static void Main(string[] args)
    {
        if (args.Length < 2)
        {
            Console.WriteLine("usage: QrttExample <data-dir> <audio-file>");
            return;
        }
        using var doc = Qrtt.Transcribe(args[0], args[1]);
        var surahs = doc.RootElement.GetProperty("artifacts").GetProperty("output.json").GetProperty("surahs");
        foreach (var surah in surahs.EnumerateArray())
        {
            foreach (var ayah in surah.GetProperty("ayahs").EnumerateArray())
            {
                if (!ayah.TryGetProperty("segments", out var segments)) continue;
                foreach (var seg in segments.EnumerateArray())
                {
                    if (!seg.TryGetProperty("words", out var words)) continue;
                    foreach (var w in words.EnumerateArray())
                    {
                        Console.WriteLine($"{w.GetProperty("word").GetString()}  {w.GetProperty("start").GetDouble():0.000}s - {w.GetProperty("end").GetDouble():0.000}s");
                    }
                }
            }
        }
    }
}
