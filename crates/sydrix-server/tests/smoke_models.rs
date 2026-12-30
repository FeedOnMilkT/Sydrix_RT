//! ADR-003 smoke test on every converted model of every known model card under
//! `$SYDRIX_HOME/models` (same cases as `sydrix smoke --all`). Missing models are skipped, and so
//! are those without a card, which another version of the program may have converted.
//!
//! A model that admission refuses for lack of system memory (`ErrorKind::OutOfMemory` from
//! `Worker::start`) is reported as a skip with its reason, not a failure. Every other error still
//! fails the test. If converted models exist and every one was skipped, the test fails, so a
//! machine that is too full never looks green.
use sydrix::{Error as EngineError, ErrorKind};
use sydrix_format::store::ModelStore;
use sydrix_server::card::{self, ModelCard};
use sydrix_server::worker::{Worker, WorkerOptions};

/// The engine's typed refusal from admission, if `err` carries one anywhere in its chain.
fn memory_refusal(err: &anyhow::Error) -> Option<&EngineError> {
    err.downcast_ref::<EngineError>()
        .filter(|e| e.kind == ErrorKind::OutOfMemory)
}

#[test]
fn converted_models_answer_the_smoke_questions() -> anyhow::Result<()> {
    let store = ModelStore::open()?;
    let mut failures = Vec::new();
    let mut skipped: Vec<String> = Vec::new();
    let mut models_found = 0;
    let mut models_ran = 0;
    let mut cases = 0;
    for id in store.models() {
        let dir = store.model_dir(&id);
        if !dir.join("card.toml").is_file() && ModelCard::of(&id, &dir).is_err() {
            eprintln!("skip: there is no card for {id}");
            continue;
        }
        for quant in store.quants(&id) {
            models_found += 1;
            let model = card::resolve(&id, Some(&quant))?;
            let name = model.name.clone();
            let options = WorkerOptions {
                max_context: 256,
                memory_wait_seconds: 600,
                ..WorkerOptions::default()
            };
            let worker = match Worker::start(model, &options) {
                Ok(worker) => worker,
                Err(err) => match memory_refusal(&err) {
                    Some(refusal) => {
                        let reason =
                            format!("{name} refused by memory admission: {}", refusal.message);
                        eprintln!("skip (not enough memory): {reason}");
                        skipped.push(reason);
                        continue;
                    }
                    None => return Err(err),
                },
            };
            models_ran += 1;
            for o in sydrix_server::smoke::run(&worker)? {
                eprintln!(
                    "{name:24} {:8} {} {:?}",
                    o.name,
                    if o.ok { "ok" } else { "FAIL" },
                    o.answer
                );
                if !o.ok {
                    failures.push(format!("{name} {}: {:?}", o.name, o.answer));
                }
                cases += 1;
            }
        }
    }
    eprintln!(
        "smoke summary: {models_found} converted models, {models_ran} ran, {} skipped, \
         {cases} smoke cases",
        skipped.len()
    );
    assert!(failures.is_empty(), "smoke failures: {failures:#?}");
    assert!(
        models_found == 0 || models_ran > 0,
        "all {models_found} converted models were skipped for lack of system memory; \
         nothing was smoke-tested: {skipped:#?}"
    );
    Ok(())
}
