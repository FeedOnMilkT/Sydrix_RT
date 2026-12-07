# third_party

Vendored dependencies. **Do not modify files in here**; upgrade by replacing a whole directory and recording it below.

| Directory | Upstream | Version | License | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `metal-cpp/` | https://github.com/apple/metal-cpp (Apple official) | tag `release/metal-cpp_macOS26.4_iOS26.4`, commit `c595afef4a5dc388f4047cd0c69f9e7f9468d9ed` | Apache-2.0 (`metal-cpp/LICENSE.txt`) | Only `Foundation/` and `Metal/` are vendored (no MetalFX / QuartzCore / SingleHeader). Includes Metal 4 (`MTL4*`) APIs. |
