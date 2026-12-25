// build.rs - the NPU tier's guard, which turns an exception thrown inside ggml into an error: guard.cpp on Linux,
// guard_win.c on Windows on ARM (both in src/platform/npu). `npu_guard` is set where it was built. Elsewhere there is
// no Snapdragon NPU and nothing to build.
fn main() {
    println!("cargo:rerun-if-changed=src/platform/npu/guard.cpp");
    println!("cargo:rerun-if-changed=src/platform/npu/guard_win.c");
    println!("cargo:rustc-check-cfg=cfg(npu_guard)");
    let var = |name: &str| std::env::var(name).unwrap_or_default();
    let (os, arch, env) = (var("CARGO_CFG_TARGET_OS"), var("CARGO_CFG_TARGET_ARCH"), var("CARGO_CFG_TARGET_ENV"));
    if os == "linux" && (arch == "aarch64" || arch == "x86_64") {
        cc::Build::new().cpp(true).file("src/platform/npu/guard.cpp").compile("torc_npu_guard");
        println!("cargo:rustc-cfg=npu_guard");
    } else if os == "windows" && arch == "aarch64" {
        let mut b = cc::Build::new();
        b.file("src/platform/npu/guard_win.c");
        // clang knows __try only with Microsoft's extensions on
        if env != "msvc" {
            b.flag("-fms-extensions");
        }
        // not fatal: an x86-64 machine checking the ARM build has no ARM compiler, and the engine runs without it
        match b.try_compile("torc_npu_guard") {
            Ok(()) => println!("cargo:rustc-cfg=npu_guard"),
            Err(e) => println!(
                "cargo:warning=no C compiler for the NPU tier's guard, so an exception in ggml will end the process: {e}"
            ),
        }
    }
}
