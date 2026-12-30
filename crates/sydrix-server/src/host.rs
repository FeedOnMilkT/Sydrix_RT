//! Which model answers a request: the one that the server was started with, or else the one that
//! the request names.
//!
//! The machine holds one model at a time. Another one is loaded only after the engine thread of the
//! last has answered what it was already asked and has given its memory back. An engine thread that
//! ended by itself, by a bug, is replaced in the same way when the next request comes.

use std::sync::Arc;
use std::time::Instant;

use tokio::sync::{Mutex, OwnedMappedMutexGuard, OwnedMutexGuard};

use crate::card::{self, ResolvedModel};
use crate::worker::{GenError, Worker, WorkerOptions};

/// Loads `model` and says so on stderr.
pub fn load(model: ResolvedModel, options: &WorkerOptions) -> anyhow::Result<Worker> {
    eprintln!("loading  {} ({})", model.name, model.sdx.display());
    let started = Instant::now();
    let worker = Worker::start(model, options)?;
    eprintln!(
        "ready    context {} tokens on {}, {:.1} s",
        worker.max_context,
        worker.units,
        started.elapsed().as_secs_f64()
    );
    if worker.max_context < worker.wanted_context {
        eprintln!(
            "note     memory is short: the context should be {} tokens",
            worker.wanted_context
        );
    }
    Ok(worker)
}

/// How long the engine may wait for the memory of the model before: macOS takes a second or two to
/// take it back after the thread has ended, and until then the next model seems not to fit. The
/// engine goes on as soon as there is enough, and waits no longer than this for it anyway.
const RECLAIM_SECONDS: u32 = 8;

/// The models that a request may name, and how to load one.
trait Models: Send + Sync {
    /// `None`: there is no such model.
    fn find(&self, name: &str) -> anyhow::Result<Option<ResolvedModel>>;
    /// `after_another`: a moment after another model has left.
    fn load(&self, model: ResolvedModel, after_another: bool) -> anyhow::Result<Worker>;
}

/// The model store, every model with the same options.
struct Store(WorkerOptions);

impl Models for Store {
    fn find(&self, name: &str) -> anyhow::Result<Option<ResolvedModel>> {
        card::find(name)
    }

    fn load(&self, model: ResolvedModel, after_another: bool) -> anyhow::Result<Worker> {
        let mut options = self.0.clone();
        if after_another {
            options.memory_wait_seconds = options.memory_wait_seconds.max(RECLAIM_SECONDS);
        }
        load(model, &options)
    }
}

/// Why there is no model for a request.
#[derive(Debug)]
pub enum Refusal {
    /// The server was started with another model than the request names.
    NotServed { asked: String, serves: String },
    /// No converted model has this name.
    Unknown { asked: String },
    /// The request names no model and none is loaded.
    Unnamed,
    /// The model did not load.
    Load(GenError),
}

/// The loaded model. No other one is loaded while this exists, so drop it once the request is with
/// the engine thread.
pub type Loaded = OwnedMappedMutexGuard<Option<Worker>, Worker>;

#[derive(Clone)]
pub struct ModelHost {
    current: Arc<Mutex<Option<Worker>>>,
    models: Arc<dyn Models>,
    /// The model that the server was started with, if it serves no other.
    only: Option<Arc<ResolvedModel>>,
    profile: sydrix::Profile,
}

impl ModelHost {
    /// Serves `worker`, which was loaded with `options`, and nothing else.
    pub fn fixed(worker: Worker, options: WorkerOptions) -> Self {
        let profile = options.profile;
        Self {
            profile,
            ..Self::choosing(Arc::new(Store(options)), Some(worker))
        }
    }

    /// Loads what the requests ask for, one model at a time.
    pub fn on_demand(options: WorkerOptions) -> Self {
        Self {
            profile: options.profile,
            ..Self::choosing(Arc::new(Store(options)), None)
        }
    }

    fn choosing(models: Arc<dyn Models>, only: Option<Worker>) -> Self {
        Self {
            only: only.as_ref().map(|w| Arc::clone(&w.model)),
            current: Arc::new(Mutex::new(only)),
            models,
            profile: sydrix::Profile::default(),
        }
    }

    /// The model called `asked` (`<id>` or `<id>:<quant>`), or the loaded one if the request names
    /// none. If another one is loaded, that one goes first. Requests come in here in order.
    pub async fn model(&self, asked: Option<&str>) -> Result<Loaded, Refusal> {
        let meant = |model: &ResolvedModel| asked.is_none_or(|name| model.is_called(name));
        let mut current = Arc::clone(&self.current).lock_owned().await;
        current = match OwnedMutexGuard::try_map(current, |w| {
            w.as_mut().filter(|w| w.is_running() && meant(&w.model))
        }) {
            Ok(loaded) => return Ok(loaded),
            Err(other) => other,
        };
        let asked = asked.map(str::to_string);
        // Known without a look into the store: the only model, or the one whose thread has ended.
        let known = match (&self.only, asked) {
            (Some(only), Some(asked)) if !meant(only) => {
                let serves = only.card.model.id.clone();
                return Err(Refusal::NotServed { asked, serves });
            }
            (Some(only), _) => Ok(Arc::clone(only)),
            (None, asked) => match (current.as_ref().filter(|w| meant(&w.model)), asked) {
                (Some(ended), _) => Ok(Arc::clone(&ended.model)),
                (None, Some(asked)) => Err(asked),
                (None, None) => return Err(Refusal::Unnamed),
            },
        };
        let models = Arc::clone(&self.models);
        // The blocking task keeps the lock and runs to its end even if the client goes away
        // meanwhile. Otherwise the next request could load a second model next to this one.
        let switch = tokio::task::spawn_blocking(move || {
            let failed = |e: anyhow::Error| Refusal::Load(GenError::from_anyhow(&e));
            let model = match known {
                Ok(model) => Arc::unwrap_or_clone(model),
                Err(asked) => match models.find(&asked).map_err(failed)? {
                    Some(model) => model,
                    None => return Err(Refusal::Unknown { asked }),
                },
            };
            let last = current.take();
            let after_another = last.is_some();
            if let Some(last) = last {
                let how = if last.is_running() {
                    ""
                } else {
                    ", which failed"
                };
                eprintln!("leaving  {}{how}", last.model.name);
                last.stop();
            }
            *current = Some(models.load(model, after_another).map_err(failed)?);
            OwnedMutexGuard::try_map(current, Option::as_mut).map_err(|_| Refusal::Unnamed)
        });
        switch
            .await
            .unwrap_or_else(|e| Err(Refusal::Load(GenError::from_anyhow(&e.into()))))
    }

    /// Frees the memory of the loaded model once it has answered what it was asked. The next request
    /// loads it again.
    pub async fn unload(&self) {
        if let Some(worker) = self.current.lock().await.as_ref() {
            worker.unload();
        }
    }

    /// Frees the memory of the loaded model for good, after what it was asked and after a load that
    /// is under way. For a server that takes no more requests.
    pub async fn stop(&self) {
        if let Some(worker) = self.current.lock().await.take() {
            let _ = tokio::task::spawn_blocking(move || worker.stop()).await;
        }
    }

    /// Name, file and context of every model that a request may name. A loaded model has the context
    /// that it really got; while one is being loaded, all have that of their cards.
    pub fn list(&self) -> anyhow::Result<Vec<Listed>> {
        let current = self.current.try_lock().ok();
        let loaded = current.as_ref().and_then(|c| c.as_ref()).map(|w| Listed {
            id: w.model.card.model.id.clone(),
            file: w.model.name.clone(),
            context: w.max_context,
        });
        let listed = |model: &ResolvedModel| match &loaded {
            Some(l) if l.id == model.card.model.id => l.clone(),
            _ => Listed {
                context: model.card.profiles.get(self.profile).max_context,
                id: model.card.model.id.clone(),
                file: model.name.clone(),
            },
        };
        match &self.only {
            Some(only) => Ok(vec![listed(only)]),
            None => Ok(card::available()?.iter().map(listed).collect()),
        }
    }
}

/// A model as `/v1/models` shows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Listed {
    pub id: String,
    /// `<id>:<quant>`.
    pub file: String,
    pub context: u32,
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex as StdMutex;
    use std::time::Duration;

    use super::*;
    use crate::worker::Job;

    type Log = Arc<StdMutex<Vec<String>>>;

    /// Models "a", "b" and "full", which never loads. Each takes a while to load and to stop.
    struct Fake(Log);

    fn note(log: &Log, what: String) {
        if let Ok(mut log) = log.lock() {
            log.push(what);
        }
    }

    impl Models for Fake {
        fn find(&self, name: &str) -> anyhow::Result<Option<ResolvedModel>> {
            let known = ["a", "b", "full"].contains(&name);
            known.then(|| ResolvedModel::named(name)).transpose()
        }

        fn load(&self, model: ResolvedModel, after_another: bool) -> anyhow::Result<Worker> {
            let id = model.card.model.id.clone();
            let when = if after_another { " after another" } else { "" };
            note(&self.0, format!("load {id}{when}"));
            std::thread::sleep(Duration::from_millis(50));
            anyhow::ensure!(id != "full", "no memory for it");
            note(&self.0, format!("ready {id}"));
            let log = Arc::clone(&self.0);
            Ok(Worker::with_thread(model, move |jobs| {
                while let Ok(job) = jobs.recv() {
                    assert!(!matches!(job, Job::Panic), "told to");
                }
                std::thread::sleep(Duration::from_millis(50));
                note(&log, format!("gone {id}"));
            }))
        }
    }

    fn host() -> (Arc<ModelHost>, Log) {
        let log = Log::default();
        let host = ModelHost::choosing(Arc::new(Fake(Arc::clone(&log))), None);
        (Arc::new(host), log)
    }

    fn lines(log: &Log) -> Vec<String> {
        log.lock().map(|l| l.clone()).unwrap_or_default()
    }

    async fn ask(host: &ModelHost, name: Option<&str>) -> Result<String, Refusal> {
        host.model(name)
            .await
            .map(|w| w.model.card.model.id.clone())
    }

    #[tokio::test]
    async fn the_last_model_is_gone_before_the_next_one_loads() {
        let (host, log) = host();
        assert!(matches!(ask(&host, None).await, Err(Refusal::Unnamed)));
        assert_eq!(ask(&host, Some("a")).await.ok().as_deref(), Some("a"));
        assert_eq!(ask(&host, Some("a:q4")).await.ok().as_deref(), Some("a"));
        assert_eq!(ask(&host, None).await.ok().as_deref(), Some("a"));
        assert_eq!(ask(&host, Some("b")).await.ok().as_deref(), Some("b"));
        assert_eq!(
            lines(&log),
            [
                "load a",
                "ready a",
                "gone a",
                "load b after another",
                "ready b"
            ]
        );
    }

    #[tokio::test]
    async fn an_unknown_model_leaves_the_loaded_one() {
        let (host, log) = host();
        assert!(ask(&host, Some("a")).await.is_ok());
        assert!(matches!(
            ask(&host, Some("c")).await,
            Err(Refusal::Unknown { asked }) if asked == "c"
        ));
        assert_eq!(ask(&host, None).await.ok().as_deref(), Some("a"));
        assert_eq!(lines(&log), ["load a", "ready a"]);
    }

    #[tokio::test]
    async fn after_a_failed_load_the_next_request_loads_again() {
        let (host, _) = host();
        assert!(ask(&host, Some("a")).await.is_ok());
        assert!(matches!(
            ask(&host, Some("full")).await,
            Err(Refusal::Load(e)) if e.message.contains("no memory")
        ));
        assert!(matches!(ask(&host, None).await, Err(Refusal::Unnamed)));
        assert_eq!(ask(&host, Some("a")).await.ok().as_deref(), Some("a"));
    }

    #[tokio::test]
    async fn a_client_that_leaves_does_not_make_two_models_load_at_once() {
        let (host, log) = host();
        let impatient = tokio::time::timeout(Duration::from_millis(10), host.model(Some("a")));
        assert!(impatient.await.is_err());
        assert_eq!(ask(&host, Some("b")).await.ok().as_deref(), Some("b"));
        assert_eq!(
            lines(&log),
            [
                "load a",
                "ready a",
                "gone a",
                "load b after another",
                "ready b"
            ]
        );
    }

    #[tokio::test]
    async fn a_server_for_one_model_refuses_the_others() -> anyhow::Result<()> {
        let fake = Fake(Log::default());
        let worker = fake.load(ResolvedModel::named("a")?, false)?;
        let host = ModelHost::choosing(Arc::new(fake), Some(worker));
        assert_eq!(ask(&host, None).await.ok().as_deref(), Some("a"));
        assert!(matches!(
            ask(&host, Some("b")).await,
            Err(Refusal::NotServed { asked, serves }) if asked == "b" && serves == "a"
        ));
        assert_eq!(host.list()?.len(), 1);
        Ok(())
    }

    /// The thread of the loaded model ends by a bug.
    async fn kill(host: &ModelHost) {
        if let Some(worker) = host.current.lock().await.as_ref() {
            worker.kill();
        }
    }

    #[tokio::test]
    async fn an_engine_that_failed_is_loaded_again() {
        let (host, log) = host();
        assert!(ask(&host, Some("a")).await.is_ok());
        kill(&host).await;
        assert_eq!(ask(&host, Some("a")).await.ok().as_deref(), Some("a"));
        kill(&host).await;
        // Without a name it is still the one that was loaded.
        assert_eq!(ask(&host, None).await.ok().as_deref(), Some("a"));
        kill(&host).await;
        assert_eq!(ask(&host, Some("b")).await.ok().as_deref(), Some("b"));
        let log = lines(&log);
        let loads: Vec<_> = log.iter().filter(|l| l.starts_with("load")).collect();
        assert_eq!(
            loads,
            [
                "load a",
                "load a after another",
                "load a after another",
                "load b after another"
            ]
        );
    }

    #[tokio::test]
    async fn a_server_for_one_model_loads_it_again_too() -> anyhow::Result<()> {
        let log = Log::default();
        let fake = Fake(Arc::clone(&log));
        let worker = fake.load(ResolvedModel::named("a")?, false)?;
        let host = ModelHost::choosing(Arc::new(fake), Some(worker));
        kill(&host).await;
        assert_eq!(host.list()?.len(), 1);
        assert_eq!(ask(&host, None).await.ok().as_deref(), Some("a"));
        kill(&host).await;
        assert!(matches!(
            ask(&host, Some("b")).await,
            Err(Refusal::NotServed { serves, .. }) if serves == "a"
        ));
        assert_eq!(ask(&host, Some("a:q4")).await.ok().as_deref(), Some("a"));
        assert_eq!(lines(&log).iter().filter(|l| *l == "ready a").count(), 3);
        Ok(())
    }

    #[tokio::test]
    async fn stopping_waits_until_the_model_is_gone() {
        let (host, log) = host();
        host.stop().await; // nothing is loaded
        assert!(ask(&host, Some("a")).await.is_ok());
        host.stop().await;
        assert_eq!(lines(&log).last().map(String::as_str), Some("gone a"));
    }
}
