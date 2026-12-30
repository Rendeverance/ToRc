use std::env;
use std::path::Path;
use std::process::Command;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(torc_rdma)");
    println!("cargo:rerun-if-changed=src/runtime/rdma_shim.c");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "linux" {
        return;
    }
    if !Path::new("/usr/include/infiniband/verbs.h").exists() {
        return;
    }

    let out_dir = env::var("OUT_DIR").expect("OUT_DIR");
    let obj = Path::new(&out_dir).join("rdma_shim.o");
    let lib = Path::new(&out_dir).join("libtorc_rdma_shim.a");

    let status = Command::new("cc")
        .args(["-O3", "-fPIC", "-Wall", "-Wextra", "-c", "src/runtime/rdma_shim.c", "-o"])
        .arg(&obj)
        .status()
        .expect("invoke cc for rdma_shim.c");
    assert!(status.success(), "cc failed compiling rdma_shim.c");

    let ar = Command::new("ar").args(["rcs"]).arg(&lib).arg(&obj).status().expect("invoke ar for libtorc_rdma_shim.a");
    assert!(ar.success(), "ar failed archiving libtorc_rdma_shim.a");

    println!("cargo:rustc-cfg=torc_rdma");
    println!("cargo:rustc-link-search=native={out_dir}");
    println!("cargo:rustc-link-lib=static=torc_rdma_shim");
    println!("cargo:rustc-link-lib=ibverbs");
}
