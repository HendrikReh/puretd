fn main() {
    println!("cargo:rerun-if-changed=src/wide.c");
    println!("cargo:rustc-check-cfg=cfg(puretd_sme)");
    let mut build = cc::Build::new();
    if !build.is_flag_supported("-mcpu=apple-m4").unwrap_or(false) {
        // Older Apple Clang versions lack the streaming intrinsics.
        return;
    }
    build
        .file("src/wide.c")
        .flag("-mcpu=apple-m4")
        .flag("-ffp-contract=off")
        .compile("puretd_wide");

    // rustc links with -nodefaultlibs. Clang's streaming ABI needs its
    // TPIDR2 save helper even when the kernel is the only user of ZA.
    let output = build
        .get_compiler()
        .to_command()
        .arg("-print-file-name=libclang_rt.osx.a")
        .output()
        .expect("query Clang runtime");
    let path = String::from_utf8(output.stdout).expect("Clang runtime path");
    let dir = std::path::Path::new(path.trim())
        .parent()
        .expect("Clang runtime directory");
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-lib=static:-bundle=clang_rt.osx");
    println!("cargo:rustc-cfg=puretd_sme");
}
