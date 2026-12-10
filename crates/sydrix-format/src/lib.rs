//! Pure-Rust knowledge shared by the converter, the server and the CLI, with no engine link:
//!
//! - [`sdx`]: the `.sdx` v1 layout — dtype table, writer, header reader (sdx-format.md)
//! - [`store`]: where converted models live under `$SYDRIX_HOME` (development-conventions.md §3)

pub mod sdx;
pub mod store;
