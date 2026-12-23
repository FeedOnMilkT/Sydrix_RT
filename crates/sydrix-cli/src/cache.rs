//! `--session-cache` and `sydrix cache`: the state of idle sessions on disk (ADR-009).

use std::time::SystemTime;

use sydrix_server::cache::{self, CacheOptions};
use sydrix_session_store::{Limits, clear, list};

use crate::gib;

#[derive(clap::Args, Clone, Copy)]
pub struct CacheOpt {
    /// Keep the state of idle conversations on disk, so that they continue without prefilling
    /// again after a restart or memory pressure. The files are as private as the conversations
    /// themselves: not encrypted, readable by this user only; see `sydrix cache`.
    #[arg(long)]
    session_cache: bool,
    /// Largest size of the session cache in GiB; the least recently used conversations go first.
    #[arg(
        long,
        value_name = "GIB",
        default_value_t = 8,
        requires = "session_cache"
    )]
    session_cache_size: u64,
}

impl From<CacheOpt> for Option<CacheOptions> {
    fn from(opt: CacheOpt) -> Self {
        opt.session_cache.then(|| CacheOptions {
            limits: Limits {
                quota_bytes: opt.session_cache_size << 30,
                ..Limits::default()
            },
            ..CacheOptions::default()
        })
    }
}

#[derive(clap::Subcommand)]
pub enum Action {
    /// Show the stored conversations and how much was written and reused.
    List,
    /// Delete all of them.
    Clear,
}

pub fn run(action: &Action) -> anyhow::Result<()> {
    let root = cache::root()?;
    match action {
        Action::List => {
            let (entries, totals) = list(&root)?;
            for e in &entries {
                let age = SystemTime::now()
                    .duration_since(e.last_used)
                    .unwrap_or_default();
                println!(
                    "{:24} {:7} tokens {:6.2} GiB  used {:.1} h ago  {}",
                    e.id,
                    e.tokens,
                    gib(e.bytes),
                    age.as_secs_f64() / 3600.0,
                    e.model
                );
            }
            println!(
                "{} conversations, {:.2} GiB in {}",
                entries.len(),
                gib(entries.iter().map(|e| e.bytes).sum()),
                root.display()
            );
            println!(
                "since creation: {:.2} GiB written, {} restores, {} tokens restored",
                gib(totals.written_bytes),
                totals.restores,
                totals.restored_tokens
            );
        }
        Action::Clear => println!("deleted {} conversations", clear(&root)?),
    }
    Ok(())
}
