# third_party

Vendored dependencies. **Do not modify files in here**; upgrade by replacing a whole directory and recording it below.

| Directory | Upstream | Version | License | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `metal-cpp/` | https://github.com/apple/metal-cpp (Apple official) | tag `release/metal-cpp_macOS26.4_iOS26.4`, commit `c595afef4a5dc388f4047cd0c69f9e7f9468d9ed` | Apache-2.0 (`metal-cpp/LICENSE.txt`) | Only `Foundation/` and `Metal/` are vendored (no MetalFX / QuartzCore / SingleHeader). Includes Metal 4 (`MTL4*`) APIs. |
| `nlohmann-json/` | https://github.com/nlohmann/json | tag `v3.12.0`, commit `65ee68451d8eb2b5f3a30b410476ab83deb3289b`; `json.hpp` sha256 `aaf127c04cb31c406e5b04a63f1ae89369fccde6d8fa7cdda1ed4f32dfc5de63` (release asset, identical to `single_include/`) | MIT (`nlohmann-json/LICENSE.MIT`) | Single header at `include/nlohmann/json.hpp`. Load-time parsing only (`.sdx` header, ArchDescriptor). Engine code must call `json::parse(..., nullptr, false)` and use `find()` / `is_*()` accessors so nothing throws (development-conventions.md §5.1). |
