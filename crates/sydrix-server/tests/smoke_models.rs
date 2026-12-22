//! ADR-003 smoke test on every converted model of every known model card under
//! `$SYDRIX_HOME/models` (same cases as `sydrix smoke --all`). Missing models are skipped.
use sydrix_format::store::ModelStore;
use sydrix_server::card::{self, ModelCard};
use sydrix_server::worker::{Worker, WorkerOptions};

#[test]
fn converted_models_answer_the_smoke_questions() -> anyhow::Result<()> {
    let store = ModelStore::open()?;
    let mut failures = Vec::new();
    let mut ran = 0;
    for id in ModelCard::ids() {
        let quants = store.quants(id);
        if quants.is_empty() {
            eprintln!("skip: no {id} models");
        }
        for quant in quants {
            let model = card::resolve(id, Some(&quant))?;
            let name = model.name.clone();
            let worker = Worker::start(
                model,
                &WorkerOptions {
                    max_context: 256,
                    memory_wait_seconds: 600,
                    ..WorkerOptions::default()
                },
            )?;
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
                ran += 1;
            }
        }
    }
    eprintln!("{ran} smoke cases");
    assert!(failures.is_empty(), "smoke failures: {failures:#?}");
    Ok(())
}
