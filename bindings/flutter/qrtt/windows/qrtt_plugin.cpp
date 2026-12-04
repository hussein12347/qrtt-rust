// Nothing to register: the app opens the engine with dart:ffi. The file exists
// because Flutter's Windows build expects a target for every plugin.
#include <windows.h>

extern "C" __declspec(dllexport) void qrtt_plugin_placeholder() {}
