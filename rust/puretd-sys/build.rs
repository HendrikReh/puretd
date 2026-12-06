use std::env;
use std::path::{Path, PathBuf};

fn rerun_if_changed(path: &Path) {
    println!("cargo:rerun-if-changed={}", path.display());
}

fn main() {
    let manifest_dir =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set"));
    let repo_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .expect("rust/puretd-sys must live two levels under repo root");

    let c_engine = repo_root.join("c_engine");
    let c_inference = repo_root.join("c_inference");
    let c_api = repo_root.join("c_api");
    let c_shims = manifest_dir.join("c_shims");

    let oracle_enabled = env::var_os("CARGO_FEATURE_ORACLE").is_some();

    let mut headers = vec![
        c_engine.join("bg_engine.h"),
        c_inference.join("nn_eval.h"),
        c_api.join("puretd.h"),
        c_api.join("puretd_internal.h"),
    ];

    let mut sources = vec![
        c_engine.join("bg_engine.c"),
        c_api.join("puretd_janowski.c"),
        c_shims.join("layout_check.c"),
    ];

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let portable = env::var("PORTABLE").map(|v| v == "1").unwrap_or(false);
    println!("cargo:rerun-if-env-changed=PORTABLE");

    let mut build = cc::Build::new();
    build
        .include(&c_engine)
        .include(&c_inference)
        .include(&c_api)
        .opt_level(3)
        .flag("-std=c11")
        .flag("-fvisibility=hidden")
        // Upstream C sources have two benign -Wextra notices; keep -Wall active.
        .warnings(true)
        .extra_warnings(false);

    // Apple Clang's `-march=native` targets generic `apple-m1`; use `-mcpu=native`
    // on macOS arm64 (unless PORTABLE=1) to unlock host CPU scheduling & ISA features.
    if target_os == "macos" && target_arch == "aarch64" && !portable {
        build.flag("-mcpu=native");
    }

    if oracle_enabled {
        headers.push(c_api.join("puretd_backend.h"));
        sources.extend([
            c_inference.join("nn_eval.c"),
            c_api.join("puretd.c"),
            c_api.join("puretd_collect.c"),
            c_api.join("backend_ref.c"),
        ]);
    } else {
        sources.push(c_shims.join("janowski_no_oracle_stubs.c"));
    }

    for header in &headers {
        rerun_if_changed(header);
    }
    for src in &sources {
        rerun_if_changed(src);
        build.file(src);
    }
    println!("cargo:rerun-if-changed=build.rs");

    // IMPORTANT: Never pass -ffast-math (breaks expf/sigmoid and IEEE rounding),
    // -DBGC_PROFILE (adds process-wide global profiling state), or -DBGC_BF16.
    build.compile("puretd_sys_c");

    // Link libm on Unix targets other than macOS (libSystem already bundles libm on macOS).
    if target_os != "windows" && target_os != "macos" {
        println!("cargo:rustc-link-lib=m");
    }
}
