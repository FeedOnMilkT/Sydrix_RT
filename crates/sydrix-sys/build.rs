//! Builds the C++ engine (libsydrix.a + sydrix.metallib) with CMake and links it.
use std::path::PathBuf;

fn main() {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default());
    let root = manifest.join("../..");
    for dir in ["engine", "third_party", "CMakeLists.txt"] {
        println!("cargo:rerun-if-changed={}", root.join(dir).display());
    }

    let profile = if std::env::var("PROFILE").as_deref() == Ok("release") {
        "Release"
    } else {
        "Debug"
    };
    let mut config = cmake::Config::new(&root);
    println!("cargo:rerun-if-env-changed=SYDRIX_DEFAULT_METALLIB");
    if let Ok(path) = std::env::var("SYDRIX_DEFAULT_METALLIB") {
        config.define("SYDRIX_DEFAULT_METALLIB:STRING", path);
    }
    let dst = config
        .profile(profile)
        .define("SYDRIX_BUILD_TESTS", "OFF")
        .define("SYDRIX_BUILD_BENCH", "OFF")
        .build_target("sydrix")
        .build();

    let lib_dir = dst.join("build/engine");
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=static=sydrix");
    for framework in [
        "Foundation",
        "Metal",
        "CoreML",
        "IOKit",
        "CoreFoundation",
        "CoreVideo",
        "IOSurface",
    ] {
        println!("cargo:rustc-link-lib=framework={framework}");
    }
    println!("cargo:rustc-link-lib=dylib=objc");
    println!("cargo:rustc-link-lib=dylib=c++");
}
