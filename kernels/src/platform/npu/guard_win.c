// guard_win.c - guard.cpp's work on Windows on ARM: runs a call into ggml so that a C++ exception thrown in it comes
// back to the engine as an error. Not a C++ try: GenieX's ggml is built with Microsoft's compiler, and an engine built
// with llvm-mingw has another C++ runtime, whose catch does not see Microsoft's exceptions (they pass it and end the
// process). A Microsoft C++ exception is a Windows structured exception underneath, and __except sees those whichever
// compiler built either side. Only the code Microsoft's C++ throws with is taken: anything else (a bad memory access,
// say) still ends the process, as it should.

#include <stddef.h>
#include <string.h>
#include <windows.h>

#define MSVC_CPP_EXCEPTION 0xE06D7363u

// Calls f(arg); 0 when it returned, 1 when it threw (a message in err). The exception object is neither read nor
// destroyed: that takes the C++ runtime it came from, and leaving it costs its message's few bytes.
int torc_npu_guard(void (*f)(void *), void *arg, char *err, size_t len) {
    static const char what[] = "a C++ exception in ggml (a line of ggml's own above may say which)";
    __try {
        f(arg);
        return 0;
    } __except (GetExceptionCode() == MSVC_CPP_EXCEPTION ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
        if (len > 0) {
            size_t n = sizeof what < len ? sizeof what : len;
            memcpy(err, what, n);
            err[n - 1] = 0;
        }
    }
    return 1;
}

// For the tests: raises what a C++ throw raises, without an object.
void torc_npu_guard_throw(void *arg) {
    (void)arg;
    RaiseException(MSVC_CPP_EXCEPTION, EXCEPTION_NONCONTINUABLE, 0, NULL);
}
