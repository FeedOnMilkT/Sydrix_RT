//! Sessions: prefill, decode and generate.

use std::any::Any;
use std::marker::PhantomData;
use std::os::raw::{c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::ptr::NonNull;

use sydrix_sys as sys;

use crate::error::{Result, check};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvDtype {
    /// The profile decides (P1: f16 everywhere).
    #[default]
    Default,
    F16,
    /// Not implemented yet: `ErrorKind::Unsupported`.
    Q8,
}

#[derive(Debug, Clone, Default)]
pub struct SessionOptions {
    /// 0 = min(context_length, what the memory budget allows).
    pub max_context: u32,
    pub kv_dtype: KvDtype,
    /// When `max_context > 0`, clamp down to fit with a warning instead of failing (ADR-007 ③).
    pub allow_clamp_context: bool,
    /// [`Session::generate`] guesses tokens that repeat the context and checks several in one
    /// forward pass (ADR-025). The text is the same but for candidates that are nearly tied.
    /// Ignored for a model that cannot take back a wrong guess.
    pub drafts: bool,
}

/// What came of [`SessionOptions::drafts`] since the session was created.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DraftStats {
    /// Forward passes of [`Session::generate`].
    pub passes: u64,
    /// Tokens that were guessed.
    pub tried: u64,
    pub right: u64,
}

impl SessionOptions {
    pub(crate) fn to_raw(&self) -> sys::sdx_session_options {
        let mut opts = sys::sdx_session_options::default();
        // SAFETY: opts is a valid, writable sdx_session_self.
        unsafe { sys::sdx_session_options_init(&mut opts) };
        opts.max_context = self.max_context;
        opts.kv_dtype = match self.kv_dtype {
            KvDtype::Default => sys::SDX_KV_DEFAULT,
            KvDtype::F16 => sys::SDX_KV_F16,
            KvDtype::Q8 => sys::SDX_KV_Q8,
        };
        if self.allow_clamp_context {
            opts.flags |= sys::SDX_SESSION_CLAMP_CONTEXT;
        }
        if self.drafts {
            opts.flags |= sys::SDX_SESSION_DRAFTS;
        }
        opts
    }
}

/// Sampling parameters (c-abi.md §4.4). `Default` is greedy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub seed: u64,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            seed: 0,
        }
    }
}

impl Sampling {
    /// `ErrorKind::InvalidArgument`, naming the value, if `decode` and `generate` would refuse it.
    pub fn check(&self) -> Result<()> {
        // SAFETY: the pointer is valid for the call.
        check(unsafe { sys::sdx_sampling_check(&self.to_raw()) })
    }

    fn to_raw(self) -> sys::sdx_sampling {
        let mut s = sys::sdx_sampling::default();
        // SAFETY: s is a valid, writable sdx_sampling.
        unsafe { sys::sdx_sampling_init(&mut s) };
        s.temperature = self.temperature;
        s.top_p = self.top_p;
        s.top_k = self.top_k;
        s.min_p = self.min_p;
        s.repetition_penalty = self.repetition_penalty;
        s.seed = self.seed;
        s
    }
}

/// Why [`Session::generate`] returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// `max_tokens` tokens were accepted.
    MaxTokens,
    /// The last accepted token is one of the stop tokens.
    StopToken,
    /// The next token would exceed the session's `max_context`.
    ContextFull,
    /// The callback asked to stop.
    Callback,
    /// The memory watchdog reached L3 (or already had): the session's state was released and its
    /// token history is gone.
    MemoryPressure,
    /// The callback refused the last token. It was not accepted: the session is as if it had never
    /// been drawn.
    Refused,
}

/// What the callback of [`Session::generate`] says about a token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    GoOn,
    /// The token is accepted, and is the last one.
    Stop,
    /// The token is not accepted, and generation ends.
    Refuse,
}

impl Verdict {
    fn to_raw(self) -> sys::sdx_token_verdict {
        match self {
            Self::GoOn => sys::SDX_TOKEN_GO_ON,
            Self::Stop => sys::SDX_TOKEN_STOP,
            Self::Refuse => sys::SDX_TOKEN_REFUSE,
        }
    }
}

impl FinishReason {
    fn from_raw(v: sys::sdx_finish_reason) -> Self {
        match v {
            sys::SDX_FINISH_STOP_TOKEN => Self::StopToken,
            sys::SDX_FINISH_CONTEXT_FULL => Self::ContextFull,
            sys::SDX_FINISH_CALLBACK => Self::Callback,
            sys::SDX_FINISH_MEMORY_PRESSURE => Self::MemoryPressure,
            sys::SDX_FINISH_REFUSED => Self::Refused,
            _ => Self::MaxTokens,
        }
    }
}

/// Limits and sampling of one [`Session::generate`] call.
#[derive(Debug, Clone, Copy)]
pub struct GenerateOptions<'a> {
    pub sampling: Sampling,
    /// At most this many tokens are generated; 0 generates nothing.
    pub max_tokens: u32,
    /// Generation ends after one of these tokens is accepted (it is accepted: in the history and
    /// passed to the callback).
    pub stop_tokens: &'a [i32],
    /// Which tokens may come first, as the mask of [`Session::decode`].
    pub first_mask: Option<&'a [u32]>,
}

impl Default for GenerateOptions<'_> {
    fn default() -> Self {
        Self {
            sampling: Sampling::default(),
            max_tokens: u32::MAX,
            stop_tokens: &[],
            first_mask: None,
        }
    }
}

/// What [`Session::generate`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Generated {
    /// Tokens accepted: appended to the session's history and passed to the callback.
    pub tokens: u32,
    pub finish: FinishReason,
}

/// The closure of an engine call and the panic it may have raised.
struct Callback<F> {
    f: F,
    panic: Option<Box<dyn Any + Send>>,
}

/// Runs the closure for the C ABI. A panic must not unwind through C: it is caught, kept for
/// `generate` to resume once the engine has returned, and answered with "stop".
unsafe extern "C" fn token_trampoline<F: FnMut(i32) -> Verdict>(
    token: i32,
    user: *mut c_void,
) -> c_int {
    // SAFETY: `user` is the `Callback<F>` that `generate` keeps alive on its stack for the whole
    // engine call; the engine calls us on that thread only, one call at a time.
    let state = unsafe { &mut *user.cast::<Callback<F>>() };
    if state.panic.is_some() {
        return sys::SDX_TOKEN_STOP;
    }
    match catch_unwind(AssertUnwindSafe(|| (state.f)(token))) {
        Ok(verdict) => verdict.to_raw(),
        Err(payload) => {
            state.panic = Some(payload);
            sys::SDX_TOKEN_STOP
        }
    }
}

/// The same for the closure of `prefill_while`.
unsafe extern "C" fn go_on_trampoline<F: FnMut() -> bool>(user: *mut c_void) -> c_int {
    // SAFETY: as in `token_trampoline`, with the `Callback<F>` of `prefill_while`.
    let state = unsafe { &mut *user.cast::<Callback<F>>() };
    match catch_unwind(AssertUnwindSafe(|| (state.f)())) {
        Ok(go_on) => c_int::from(go_on),
        Err(payload) => {
            state.panic = Some(payload);
            0
        }
    }
}

/// What the bytes of [`Session::export_state`] are.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StateInfo {
    pub bytes_per_token: u64,
    /// Changes whenever the bytes mean something else; only valid for the same model file.
    pub layout_id: u64,
    /// Layers that read a window of the context may have lost the state of older tokens. To go on
    /// after some tokens, the state of the last `window` of them must be whole; 0: it always is.
    pub window: u32,
    /// Size of the state of recurrent layers, which is not made of tokens; 0: the model has none.
    /// Going on after some tokens then takes that of [`Session::export_carry`] as well.
    pub carry_bytes: u64,
}

/// One conversation's KV cache and token history.
pub struct Session<'m> {
    pub(crate) raw: NonNull<sys::sdx_session>,
    pub(crate) _model: PhantomData<&'m ()>,
}

impl Session<'_> {
    /// Appends tokens and runs them; `ErrorKind::ContextFull` leaves the session unchanged.
    pub fn prefill(&mut self, tokens: &[i32]) -> Result<()> {
        // SAFETY: live session, exclusively borrowed; the slice is valid for its length.
        check(unsafe { sys::sdx_session_prefill(self.raw.as_ptr(), tokens.as_ptr(), tokens.len()) })
    }

    /// `prefill` that can be given up: `go_on` is asked before every forward pass and within long
    /// ones, and once it says no, the tokens of the passes that are not done are left out. Returns
    /// how many are in the session; after an error [`Session::n_tokens`] says so.
    pub fn prefill_while<F: FnMut() -> bool>(&mut self, tokens: &[i32], go_on: F) -> Result<usize> {
        let mut state = Callback {
            f: go_on,
            panic: None,
        };
        let mut done = 0;
        // SAFETY: live session, exclusively borrowed; the slice and `state` outlive the call, the
        // output is writable, and the trampoline never unwinds.
        let status = unsafe {
            sys::sdx_session_prefill_while(
                self.raw.as_ptr(),
                tokens.as_ptr(),
                tokens.len(),
                Some(go_on_trampoline::<F>),
                (&raw mut state).cast::<c_void>(),
                &mut done,
            )
        };
        if let Some(payload) = state.panic.take() {
            resume_unwind(payload);
        }
        check(status)?;
        Ok(done)
    }

    /// Samples one token from the pending logits, appends it and runs it.
    /// `allowed_mask`: ceil(vocab_size / 32) words, bit t%32 of word t/32 = token t allowed.
    pub fn decode(&mut self, sampling: &Sampling, allowed_mask: Option<&[u32]>) -> Result<i32> {
        let s = sampling.to_raw();
        let (mask, words) = allowed_mask.map_or((std::ptr::null(), 0), |m| (m.as_ptr(), m.len()));
        let mut token = -1;
        // SAFETY: live session, exclusively borrowed; s and the mask outlive the call.
        check(unsafe { sys::sdx_session_decode(self.raw.as_ptr(), &s, mask, words, &mut token) })?;
        Ok(token)
    }

    /// Generates up to `options.max_tokens` tokens in one call: each is drawn from the pending
    /// logits, handed to `on_token` and, unless that refuses it, appended to the history.
    /// Afterwards the session is exactly as after that many `decode` calls. Greedy and temperature
    /// sampling with `top_k` in `1..=64` run on the GPU with the next step already queued while
    /// `on_token` runs; other sampling settings run on the CPU one step at a time with the same
    /// results as `decode`.
    ///
    /// To hold the text to a grammar, refuse what does not fit and call again with what does as
    /// `first_mask` and, unless greedy, another seed (ADR-022).
    ///
    /// A full context and memory pressure are reported in [`Generated::finish`], not as errors.
    /// A panic in `on_token` stops generation, and is resumed here once the engine has returned,
    /// so the session stays consistent with the tokens `on_token` saw.
    pub fn generate<F>(&mut self, options: &GenerateOptions<'_>, on_token: F) -> Result<Generated>
    where
        F: FnMut(i32) -> Verdict,
    {
        let s = options.sampling.to_raw();
        // SAFETY: zeroed is a valid bit pattern for this POD struct; init fills every field.
        let mut opts: sys::sdx_generate_options = unsafe { std::mem::zeroed() };
        // SAFETY: opts is a valid, writable sdx_generate_options.
        unsafe { sys::sdx_generate_options_init(&mut opts) };
        let mut state = Callback {
            f: on_token,
            panic: None,
        };
        opts.max_tokens = options.max_tokens;
        opts.sampling = &s;
        opts.stop_tokens = options.stop_tokens.as_ptr();
        opts.n_stop_tokens = options.stop_tokens.len();
        opts.on_token = Some(token_trampoline::<F>);
        opts.user = (&raw mut state).cast::<c_void>();
        if let Some(mask) = options.first_mask {
            (opts.first_mask, opts.first_mask_words) = (mask.as_ptr(), mask.len());
        }
        let mut n_tokens = 0;
        let mut reason = sys::SDX_FINISH_MAX_TOKENS;
        // SAFETY: live session, exclusively borrowed; opts, s, the stop tokens, the mask and
        // `state` outlive the call, and the trampoline never unwinds.
        let status = unsafe {
            sys::sdx_session_generate(self.raw.as_ptr(), &opts, &mut n_tokens, &mut reason)
        };
        if let Some(payload) = state.panic.take() {
            resume_unwind(payload);
        }
        check(status)?;
        Ok(Generated {
            tokens: n_tokens,
            finish: FinishReason::from_raw(reason),
        })
    }

    /// Goes back to the first `keep_tokens` tokens (prefix KV reuse) and returns how many are left:
    /// none if a layer that reads a window of the context no longer has the one before that point,
    /// and with recurrent layers as many as at the nearest place before where their state was kept.
    pub fn truncate(&mut self, keep_tokens: usize) -> Result<usize> {
        let mut kept = 0;
        // SAFETY: live session, exclusively borrowed; the output is writable.
        check(unsafe { sys::sdx_session_truncate(self.raw.as_ptr(), keep_tokens, &mut kept) })?;
        Ok(kept)
    }

    /// What [`Session::truncate`] would keep.
    pub fn kept(&self, keep_tokens: usize) -> Result<usize> {
        let mut kept = 0;
        // SAFETY: live session; the output is writable.
        check(unsafe { sys::sdx_session_kept(self.raw.as_ptr(), keep_tokens, &mut kept) })?;
        Ok(kept)
    }

    pub fn n_tokens(&self) -> usize {
        // SAFETY: live session handle.
        unsafe { sys::sdx_session_n_tokens(self.raw.as_ptr()) }
    }

    pub fn max_context(&self) -> u32 {
        // SAFETY: live session handle.
        unsafe { sys::sdx_session_max_context(self.raw.as_ptr()) as u32 }
    }

    /// All 0 without [`SessionOptions::drafts`].
    pub fn drafts(&self) -> Result<DraftStats> {
        let mut stats = DraftStats::default();
        // SAFETY: live session; the outputs are writable.
        check(unsafe {
            sys::sdx_session_drafts(
                self.raw.as_ptr(),
                &mut stats.passes,
                &mut stats.tried,
                &mut stats.right,
            )
        })?;
        Ok(stats)
    }

    /// Size and meaning of the state [`Session::export_state`] copies.
    pub fn state_info(&self) -> Result<StateInfo> {
        let mut info = StateInfo::default();
        // SAFETY: live session; both outputs are writable.
        check(unsafe {
            sys::sdx_session_state_info(
                self.raw.as_ptr(),
                &mut info.bytes_per_token,
                &mut info.layout_id,
                &mut info.window,
                &mut info.carry_bytes,
            )
        })?;
        Ok(info)
    }

    /// Copies the state of tokens `first..first + n` to `dst`, `n * bytes_per_token` bytes. False
    /// if the session has lost some of it, see [`StateInfo::window`].
    pub fn export_state(&self, first: usize, n: usize, dst: &mut [u8]) -> Result<bool> {
        let mut whole = 0;
        // SAFETY: live session; dst is writable for its length.
        check(unsafe {
            sys::sdx_session_state_export(
                self.raw.as_ptr(),
                first,
                n,
                dst.as_mut_ptr().cast(),
                dst.len(),
                &mut whole,
            )
        })?;
        Ok(whole != 0)
    }

    /// Appends `tokens` with the state that `export_state` wrote for exactly these tokens after
    /// the same context, without running them; `whole` as it said. Logits are gone afterwards, as
    /// after `truncate`.
    pub fn import_state(&mut self, tokens: &[i32], src: &[u8], whole: bool) -> Result<()> {
        // SAFETY: live session, exclusively borrowed; both slices are valid for their length.
        check(unsafe {
            sys::sdx_session_state_import(
                self.raw.as_ptr(),
                tokens.as_ptr(),
                tokens.len(),
                src.as_ptr().cast(),
                src.len(),
                i32::from(whole),
            )
        })
    }

    /// Copies bytes `offset..offset + dst.len()` of the recurrent state after the first `n` tokens,
    /// which the session must still have: [`Session::kept`] of `n` is `n`.
    pub fn export_carry(&self, n: usize, offset: u64, dst: &mut [u8]) -> Result<()> {
        // SAFETY: live session; dst is writable for its length.
        check(unsafe {
            sys::sdx_session_carry_export(
                self.raw.as_ptr(),
                n,
                offset,
                dst.as_mut_ptr().cast(),
                dst.len(),
            )
        })
    }

    /// The recurrent state after the tokens that the session holds, in pieces without a gap from
    /// offset 0 on. It counts once the last byte is there. Pass at least one more token to
    /// `prefill` afterwards, or the engine computes all of them again.
    pub fn import_carry(&mut self, offset: u64, src: &[u8]) -> Result<()> {
        // SAFETY: live session, exclusively borrowed; src is valid for its length.
        check(unsafe {
            sys::sdx_session_carry_import(self.raw.as_ptr(), offset, src.as_ptr().cast(), src.len())
        })
    }

    /// Gives back the memory of the session's state and of the Neural Engine's graphs at once and
    /// keeps the model loaded: what the engine does by itself when memory runs out during
    /// [`Session::generate`]. The history is gone; every call that needs the state then fails
    /// with `ErrorKind::MemoryPressure`, so drop the session and create another to go on. Calling
    /// it again is fine.
    pub fn release(&mut self) -> Result<()> {
        // SAFETY: live session, exclusively borrowed.
        check(unsafe { sys::sdx_session_release(self.raw.as_ptr()) })
    }
}

impl Drop for Session<'_> {
    fn drop(&mut self) {
        // SAFETY: raw came from sdx_session_create and is destroyed exactly once.
        unsafe { sys::sdx_session_destroy(self.raw.as_ptr()) }
    }
}
