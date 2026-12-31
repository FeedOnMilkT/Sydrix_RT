/*
 * Sydrix_RT public C ABI — the ONLY boundary between the C++ engine and any other language.
 * Spec: docs/specs/c-abi.md. Every incompatible change bumps SDX_ABI_VERSION.
 *
 * Rules: no exceptions cross this boundary; all objects are opaque handles; every struct passed in
 * or out starts with `struct_size` so it can grow without breaking callers.
 */
#ifndef SYDRIX_SYDRIX_H
#define SYDRIX_SYDRIX_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SDX_ABI_VERSION 8u

typedef enum sdx_status {
  SDX_OK = 0,
  SDX_ERR_INVALID_ARGUMENT = 1,
  SDX_ERR_IO = 2,
  SDX_ERR_FORMAT = 3,
  SDX_ERR_UNSUPPORTED = 4,
  SDX_ERR_DEVICE = 5,
  SDX_ERR_INTERNAL = 6,
  SDX_ERR_OUT_OF_MEMORY = 7, /* over the profile's memory budget, or the system is out of memory */
  SDX_ERR_CONTEXT_FULL = 8,  /* prefill/decode would exceed max_context; session unchanged */
  SDX_ERR_MEMORY_PRESSURE = 9, /* paused or aborted by the memory pressure watchdog (ADR-007 ④) */
} sdx_status;

/* Resource profile, see docs/guide/configuration.md. Fixed at runtime creation. */
typedef enum sdx_profile {
  SDX_PROFILE_DEDICATED = 0,
  SDX_PROFILE_COMPANION = 1,
} sdx_profile;

/* Bit flags for compute units. */
#define SDX_UNIT_CPU (1u << 0)
#define SDX_UNIT_GPU (1u << 1)
#define SDX_UNIT_ANE (1u << 2)
#define SDX_UNIT_ALL (SDX_UNIT_CPU | SDX_UNIT_GPU | SDX_UNIT_ANE)

typedef struct sdx_runtime sdx_runtime;

typedef struct sdx_runtime_config {
  uint32_t struct_size;
  sdx_profile profile;
  uint32_t allowed_units;       /* SDX_UNIT_* mask; units not present on the machine are ignored */
  const char* metallib_path;    /* NULL = built-in default path */
  uint32_t memory_wait_seconds; /* 0 = use $SYDRIX_MEMORY_WAIT or fail immediately (ADR-007 ⑥) */
  uint32_t min_headroom_mib;    /* least memory left to the system when a model needs the rest;
                                   0 = the profile's, which this can only lower (ADR-007 ②) */
  uint32_t squeeze_mib;         /* most that loading a model may squeeze out of idle programs when
                                   memory is short; 0 = nothing (ADR-007 ②) */
} sdx_runtime_config;

typedef struct sdx_device_info {
  uint32_t struct_size;
  char gpu_name[64];
  uint64_t unified_memory_bytes;
  uint64_t gpu_recommended_working_set_bytes;
  uint32_t cpu_performance_cores;
  uint32_t cpu_efficiency_cores;
  uint32_t ane_cores;       /* 0 if the Neural Engine is not reachable */
  uint32_t available_units; /* SDX_UNIT_* mask, intersected with allowed_units */
} sdx_device_info;

typedef struct sdx_file_info {
  uint32_t struct_size;
  uint32_t format_version;
  uint64_t header_bytes; /* length of the JSON header */
  uint64_t data_offset;  /* 64 KiB aligned start of the tensor data blob */
  uint64_t file_bytes;
} sdx_file_info;

uint32_t sdx_abi_version(void);
const char* sdx_version_string(void);
/* Id of this machine's chip, e.g. "apple-m2-pro-16gc". Names calib/<chip-id>/ under $SYDRIX_HOME
 * and the benchmark baselines. Valid for the life of the process; never NULL. */
const char* sdx_chip_id(void);

/* Fills defaults (dedicated profile, all units, default metallib). */
void sdx_runtime_config_init(sdx_runtime_config* config);
sdx_status sdx_runtime_create(const sdx_runtime_config* config, sdx_runtime** out_runtime);
void sdx_runtime_destroy(sdx_runtime* runtime);
sdx_status sdx_runtime_device_info(const sdx_runtime* runtime, sdx_device_info* out_info);

/* Runs a tiny GPU kernel and checks the result. SDX_ERR_UNSUPPORTED if the engine's kernels cannot
 * run: there is no metallib, or the GPU has no simdgroup matrices (before the M1, and the "Apple
 * Paravirtual device" of virtual machines). sdx_model_load refuses for the same reasons. */
sdx_status sdx_runtime_selftest(sdx_runtime* runtime);

/* Validates the fixed-size preamble of a .sdx file (docs/specs/sdx-format.md). */
sdx_status sdx_file_inspect(const char* path, sdx_file_info* out_info);

/* Message for the last non-OK status returned on the calling thread. Never NULL. */
const char* sdx_last_error(void);

/* ---- Logging (c-abi.md §4.1) ------------------------------------------------------------- */

typedef enum sdx_log_level {
  SDX_LOG_DEBUG = 0,
  SDX_LOG_INFO = 1,
  SDX_LOG_WARN = 2,
  SDX_LOG_ERROR = 3,
} sdx_log_level;
typedef void (*sdx_log_fn)(sdx_log_level level, const char* message, void* user);

/* Process-wide. NULL restores the default (stderr, WARN and above). The callback may be called
 * from engine-internal threads and must be thread-safe. */
void sdx_set_log_callback(sdx_log_fn fn, void* user, sdx_log_level min_level);

/* ---- Models (c-abi.md §4.2) -------------------------------------------------------------- */

typedef struct sdx_model sdx_model;

#define SDX_LOAD_VERIFY_CHECKSUMS (1u << 0) /* xxh64 of every tensor (slow) */
/* Loads the MTP block of the file, if it has one, for sessions with SDX_SESSION_DRAFTS: they guess
 * with it wherever the context has nothing to copy. Its weights count as those of the model. */
#define SDX_LOAD_DRAFT_HEAD (1u << 1)

/* Weights that the Neural Engine gets for its matrix products (ADR-015). It takes part in prefill
 * when graphs for that width exist for this model and chip (docs/specs/ane-artifacts.md);
 * otherwise, and with OFF, the GPU does everything. */
typedef enum sdx_ane_weights {
  SDX_ANE_DEFAULT = 0, /* INT8 */
  SDX_ANE_INT8 = 1,
  SDX_ANE_OFF = 2,
} sdx_ane_weights;

typedef struct sdx_load_options {
  uint32_t struct_size;
  uint32_t flags;        /* SDX_LOAD_* */
  const char* calib_dir; /* NULL = $SYDRIX_HOME/calib/<chip-id>/<model-id>/ ; missing => GPU-only */
  uint32_t ane_weights;  /* sdx_ane_weights */
  uint32_t reserved;     /* 0 */
} sdx_load_options;

typedef struct sdx_model_info {
  uint32_t struct_size;
  char model_id[128]; /* .sdx header "model_id" (sdx-format.md §2.2), NUL-terminated, truncated */
  uint32_t vocab_size;
  uint32_t n_layers;
  uint32_t context_length; /* trained maximum, from the ArchDescriptor */
  uint32_t placed_units;   /* SDX_UNIT_* actually used by the loaded PlacementPlan */
  uint64_t weight_bytes;   /* mapped weight bytes */
} sdx_model_info;

void sdx_load_options_init(sdx_load_options* options);
sdx_status sdx_model_load(sdx_runtime* runtime, const char* sdx_path,
                          const sdx_load_options* options /* NULL = defaults */,
                          sdx_model** out_model);
void sdx_model_destroy(sdx_model* model); /* all its sessions must be destroyed first */
sdx_status sdx_model_info_get(const sdx_model* model, sdx_model_info* out_info);

/* ---- Sessions (c-abi.md §4.3) ------------------------------------------------------------ */

typedef struct sdx_session sdx_session;

typedef enum sdx_kv_dtype { SDX_KV_DEFAULT = 0, SDX_KV_F16 = 1, SDX_KV_Q8 = 2 } sdx_kv_dtype;

#define SDX_SESSION_CLAMP_CONTEXT (1u << 0) /* clamp max_context to fit with a warning */
/* sdx_session_generate guesses tokens that repeat the context and checks several in one forward
 * pass. The text is the one that would have come without it, but for candidates that are nearly
 * tied: passes of different sizes round differently. Needs a few MiB more; a model that cannot take
 * back a wrong guess ignores the flag. */
#define SDX_SESSION_DRAFTS (1u << 1)

typedef struct sdx_session_options {
  uint32_t struct_size;
  uint32_t max_context;  /* 0 = min(model context_length, what fits) */
  sdx_kv_dtype kv_dtype; /* DEFAULT = f16; SDX_KV_Q8 is UNSUPPORTED for now */
  uint32_t flags;        /* SDX_SESSION_* */
} sdx_session_options;

/* ---- Sampling (c-abi.md §4.4) ------------------------------------------------------------ */

typedef struct sdx_sampling {
  uint32_t struct_size;
  float temperature;        /* 0 = greedy (argmax), other fields ignored */
  float top_p;              /* 1 = off */
  uint32_t top_k;           /* 0 = off */
  float min_p;              /* 0 = off */
  float repetition_penalty; /* 1 = off; applied over the session's tokens */
  uint64_t seed;            /* mixed with the context position: one seed per request is enough,
                               same seed + same session state = same token */
} sdx_sampling;

void sdx_sampling_init(sdx_sampling* sampling); /* greedy */

/* SDX_ERR_INVALID_ARGUMENT if decode and generate would refuse these values; sdx_last_error says
 * which one and what it may be. Needs no runtime, so a request can be checked before its model is
 * loaded. */
sdx_status sdx_sampling_check(const sdx_sampling* sampling);

void sdx_session_options_init(sdx_session_options* options);
sdx_status sdx_session_create(sdx_model* model, const sdx_session_options* options /* NULL ok */,
                              sdx_session** out_session);
void sdx_session_destroy(sdx_session* session);

/* Appends tokens to the context and runs the forward pass; the logits of the last token are kept
 * for the next decode call. SDX_ERR_CONTEXT_FULL leaves the session unchanged. */
sdx_status sdx_session_prefill(sdx_session* session, const int32_t* tokens, size_t n_tokens);

/* Whether to go on; 0 = no. Runs on the calling thread; must not call back into the session, and
 * must not let an exception or panic unwind through it. */
typedef int (*sdx_go_on_fn)(void* user);

/* sdx_session_prefill that can be given up: go_on (NULL = always go on) is asked before every
 * forward pass, and between the layers of one that is shared with the Neural Engine, which can take
 * seconds. Once it says no the call returns SDX_OK; the tokens of the passes that are done stay in
 * the context, and those of the pass that was given up do not. *out_n_tokens, also set on an error,
 * is how many of `tokens` stay. If it is fewer than n_tokens, prefill the rest, or something else
 * after a truncate; decode would first compute the logits of the last token. */
sdx_status sdx_session_prefill_while(sdx_session* session, const int32_t* tokens, size_t n_tokens,
                                     sdx_go_on_fn go_on, void* user, size_t* out_n_tokens);

/* Samples ONE token from the pending logits, appends it and runs its forward pass.
 * allowed_mask: NULL = unconstrained; otherwise a bitmap of ceil(vocab_size / 32) words,
 * bit (t % 32) of word (t / 32) set = token t allowed. */
sdx_status sdx_session_decode(sdx_session* session, const sdx_sampling* sampling,
                              const uint32_t* allowed_mask, size_t mask_words, int32_t* out_token);

/* Why sdx_session_generate returned. */
typedef enum sdx_finish_reason {
  SDX_FINISH_MAX_TOKENS = 0,      /* max_tokens tokens were accepted */
  SDX_FINISH_STOP_TOKEN = 1,      /* the last accepted token is in the stop set */
  SDX_FINISH_CONTEXT_FULL = 2,    /* the next token would exceed max_context */
  SDX_FINISH_CALLBACK = 3,        /* on_token asked to stop */
  SDX_FINISH_MEMORY_PRESSURE = 4, /* watchdog L3: the session's state was released */
  SDX_FINISH_REFUSED = 5,         /* on_token refused the last token */
} sdx_finish_reason;

/* What on_token returns. */
typedef enum sdx_token_verdict {
  SDX_TOKEN_GO_ON = 0,
  SDX_TOKEN_STOP = 1,   /* the token is accepted, and is the last one; so is any other value */
  SDX_TOKEN_REFUSE = 2, /* the token is not accepted, and generation ends */
} sdx_token_verdict;

/* Called with every token that was drawn, the stop token included. Returns an sdx_token_verdict;
 * unless that is SDX_TOKEN_REFUSE the token is appended to the context. Runs on the calling
 * thread; must not call back into the session, and must not let an exception or panic unwind
 * through it. */
typedef int (*sdx_token_fn)(int32_t token, void* user);

typedef struct sdx_generate_options {
  uint32_t struct_size;
  uint32_t max_tokens;          /* at most this many tokens; 0 generates nothing */
  const sdx_sampling* sampling; /* NULL = greedy */
  const int32_t* stop_tokens;   /* generation ends after one of these is accepted */
  size_t n_stop_tokens;         /* stop_tokens may be NULL only when this is 0 */
  sdx_token_fn on_token;        /* NULL = no callback */
  void* user;                   /* passed to on_token */
  const uint32_t* first_mask;   /* which tokens may come first, as allowed_mask; NULL = any */
  size_t first_mask_words;
} sdx_generate_options;

/* max_tokens = UINT32_MAX (no limit), greedy, no stop tokens, no callback, no mask. */
void sdx_generate_options_init(sdx_generate_options* options);

/* Generates up to max_tokens tokens: each is drawn from the pending logits, appended to the
 * context and given to on_token. Afterwards the session is exactly as after that many
 * sdx_session_decode calls. Greedy and temperature sampling with top_k in [1, 64] run on the GPU
 * with the next step already queued while the callback runs; any other sampling (top_k 0 or > 64
 * with temperature > 0, repetition penalty) is sampled on the CPU one step at a time, with the
 * same results as sdx_session_decode.
 * To hold the text to a grammar, let on_token refuse what does not fit (ADR-022). The session is
 * then as if that token had never been drawn; compute the mask of what does fit, and call again
 * with it as first_mask and, unless greedy, another seed. That gives every token the probability
 * that a mask in every step would, and costs nothing as long as nothing is refused. The first
 * token under a mask is drawn on the CPU. In a model with recurrent layers the first refusal of a
 * reply computes their state again, from the nearest place where the session kept it.
 * *out_n_tokens (tokens accepted) and *out_reason are set whenever the pointers are non-NULL,
 * also on an error status. A full context or memory pressure is a finish reason, not an error. */
sdx_status sdx_session_generate(sdx_session* session, const sdx_generate_options* options,
                                uint32_t* out_n_tokens, sdx_finish_reason* out_reason);

/* Prefix KV reuse: keep the first keep_tokens tokens, drop the rest (keep_tokens <= n_tokens).
 * *out_kept is the number of tokens the session has now, which can be less; go on from there. When
 * the model reads windows of the context and the session no longer has the one before that point it
 * is 0 (ADR-016); going back at most 1024 tokens from the longest the context ever was always
 * works. When the model has recurrent layers it is the nearest place before where the session kept
 * their state (ADR-018), such as the end of a prompt. */
sdx_status sdx_session_truncate(sdx_session* session, size_t keep_tokens, size_t* out_kept);
/* What sdx_session_truncate would keep, without doing it. */
sdx_status sdx_session_kept(const sdx_session* session, size_t keep_tokens, size_t* out_kept);
size_t sdx_session_n_tokens(const sdx_session* session);
size_t sdx_session_max_context(const sdx_session* session);
/* What came of SDX_SESSION_DRAFTS since the session was created: forward passes of
 * sdx_session_generate, tokens that were guessed, and how many of those were right. All 0 without
 * the flag. */
sdx_status sdx_session_drafts(const sdx_session* session, uint64_t* out_passes, uint64_t* out_tried,
                              uint64_t* out_right);

/* The state of tokens as bytes, to keep a conversation outside of the session (ADR-009). The engine
 * only copies: it knows nothing of files, and none of this runs during generation.
 * layout_id changes whenever dtype or layout does; bytes with another id must not be imported. Only
 * meaningful together with the same model file. */
/* *out_window: layers of the model that read a window of the context may have lost the state of
 * older tokens. To go on after n tokens, the state of the last *out_window of them must be whole;
 * 0: it always is.
 * *out_carry_bytes: size of the state of recurrent layers, which is not made of tokens; 0: the
 * model has none. Where it is not 0, going on after n tokens takes their state and the recurrent
 * state after exactly n tokens (sdx_session_carry_export). */
sdx_status sdx_session_state_info(const sdx_session* session, uint64_t* out_bytes_per_token,
                                  uint64_t* out_layout_id, uint32_t* out_window,
                                  uint64_t* out_carry_bytes);
/* Copies the state of tokens [first, first + n) to dst; dst_bytes == n * bytes_per_token.
 * *out_whole: 1, or 0 if some of it is lost; that part of dst is zero. */
sdx_status sdx_session_state_export(const sdx_session* session, size_t first, size_t n, void* dst,
                                    size_t dst_bytes, int32_t* out_whole);
/* Appends n tokens whose state was exported in one call, for the same n tokens after the same
 * context; `whole` as that call returned it. No forward pass runs; as after sdx_session_truncate,
 * the next decode recomputes the last token. SDX_ERR_CONTEXT_FULL leaves the session unchanged.
 * While the last *out_window tokens are not whole, or the recurrent state after the last token is
 * not there, prefill and decode are refused. */
sdx_status sdx_session_state_import(sdx_session* session, const int32_t* tokens, size_t n,
                                    const void* src, size_t src_bytes, int32_t whole);
/* Copies bytes [offset, offset + bytes) of the recurrent state after the first n tokens to dst: as
 * much at a time as the caller likes. SDX_ERR_INVALID_ARGUMENT if the session does not have the
 * state after n tokens any more; it has it if sdx_session_kept(n) is n. */
sdx_status sdx_session_carry_export(const sdx_session* session, size_t n_tokens, uint64_t offset,
                                    void* dst, size_t bytes);
/* The recurrent state after the tokens that the session holds, in pieces without a gap from offset
 * 0 on. It counts once the last byte is there; truncate and sdx_session_state_import in between
 * start it over. Pass at least one more token to prefill afterwards: decode would need the state
 * before the last one, which the session does not have, and compute all tokens again. */
sdx_status sdx_session_carry_import(sdx_session* session, uint64_t offset, const void* src,
                                    size_t bytes);

/* Gives back the memory of the session's state and of the Neural Engine's graphs at once, and
 * keeps the model loaded: what the engine does by itself when memory runs out during
 * sdx_session_generate (SDX_FINISH_MEMORY_PRESSURE). The history is cleared. Afterwards every
 * call that needs the state returns SDX_ERR_MEMORY_PRESSURE; destroy the session and create
 * another to go on, which takes the graphs up again if there is room. Calling it again is fine. */
sdx_status sdx_session_release(sdx_session* session);

/* ---- Resource control, memory awareness and statistics (c-abi.md §4.5, ADR-007) ---------- */

typedef enum sdx_memory_pressure {
  SDX_PRESSURE_NORMAL = 0,
  SDX_PRESSURE_WARN = 1,
  SDX_PRESSURE_CRITICAL = 2,
} sdx_memory_pressure;

typedef enum sdx_watchdog_level {
  SDX_WATCHDOG_L0_NORMAL = 0,
  SDX_WATCHDOG_L1_TIGHTEN = 1,
  SDX_WATCHDOG_L2_THROTTLE = 2,
  SDX_WATCHDOG_L3_RELEASE = 3,
} sdx_watchdog_level;

typedef struct sdx_memory_plan {
  uint32_t struct_size;
  uint32_t max_context;          /* effective context (requested, clamped, or auto-fitted) */
  uint32_t fit_context;          /* max positions that fit right now */
  uint32_t model_context_length; /* trained maximum from the ArchDescriptor */
  uint64_t weight_bytes;
  uint64_t state_bytes; /* KV/state for max_context */
  uint64_t state_bytes_per_token;
  uint64_t activations_bytes; /* fixed activations, scratch, logits, RoPE table */
  uint64_t total_bytes;       /* weights + state + activations + neural_engine */
  uint64_t available_bytes;   /* min(profile remaining, system reclaimable - peers - headroom) */
  uint64_t profile_budget_bytes;
  uint64_t system_reclaimable_bytes; /* free + file cache + purgeable */
  uint64_t headroom_bytes; /* left to the rest of the system; less next to a large model */
  uint32_t fits;           /* 1 if what the model cannot run without fits right now, else 0 */
  uint32_t pressure_level; /* sdx_memory_pressure */
  /* Added in ABI v5: */
  uint64_t neural_engine_bytes; /* what the Neural Engine's graphs would hold once the model and
                                   a session are there; 0 for none. Optional: `fits` ignores it */
} sdx_memory_plan;

void sdx_memory_plan_init(sdx_memory_plan* plan);
/* Reads only the .sdx header and the calibration data (no mmap, no GPU allocation) and checks
 * against the runtime's current profile budget and live system memory (ADR-007 ③). Pass the
 * options that sdx_model_load will get: they decide which graphs of the Neural Engine count, and
 * with NULL the estimate is for the defaults of sdx_load_options_init. The estimate of each part
 * is what the ledger holds of it after sdx_model_load and sdx_session_create. */
sdx_status sdx_memory_estimate(const sdx_runtime* runtime, const char* sdx_path,
                               const sdx_load_options* load_options /* NULL = defaults */,
                               const sdx_session_options* options /* NULL ok */,
                               sdx_memory_plan* out_plan);

typedef struct sdx_pacing {
  uint32_t struct_size;
  uint32_t max_command_buffer_us; /* 0 = profile default (dedicated 50000, companion 4000) */
  uint32_t gpu_duty_cycle_pct;    /* 0 = profile default, 100 = no limit */
  uint64_t memory_budget_bytes;   /* 0 = profile default */
} sdx_pacing;

typedef struct sdx_stats {
  uint32_t struct_size;
  uint64_t prefill_tokens, decode_tokens;
  double prefill_seconds, decode_seconds;
  uint64_t resident_bytes;      /* weights + state + activations + neural engine, as held now */
  double unit_busy_fraction[3]; /* [cpu, gpu, ane], since the last stats reset */
  /* Added in ABI v2 (ADR-007 M2/M3): */
  uint64_t weights_bytes;
  uint64_t state_bytes;
  uint64_t activations_bytes;
  uint64_t neural_engine_bytes; /* the Neural Engine's graphs; wired by the system, not by us */
  uint64_t peak_resident_bytes;
  uint64_t memory_budget_bytes;
  uint64_t available_bytes;
  uint64_t system_reclaimable_bytes;
  uint64_t headroom_bytes;
  uint64_t swap_used_bytes;
  uint32_t pressure_level; /* sdx_memory_pressure */
  uint32_t watchdog_level; /* sdx_watchdog_level */
  char watchdog_reason[64];
  /* Command buffer timing (ADR-007 ⑤): */
  uint64_t max_cb_gpu_us;        /* peak single command buffer GPU time since last reset */
  uint64_t command_buffer_count; /* command buffers committed since last reset */
  double cb_gap_seconds;         /* sum of GPU gaps between split command buffers */
} sdx_stats;

void sdx_pacing_init(sdx_pacing* pacing);
sdx_status sdx_runtime_set_pacing(sdx_runtime* runtime, const sdx_pacing* pacing);
sdx_status sdx_runtime_stats(const sdx_runtime* runtime, sdx_stats* out_stats, int reset);

/* What the resource profile asks of the program that owns the models and sessions. */
typedef struct sdx_host_policy {
  uint32_t struct_size;
  uint32_t release_model_on_pressure; /* at SDX_WATCHDOG_L3_RELEASE free the model as well */
  uint32_t idle_release_seconds;      /* free session and model after this long idle, 0 = never */
} sdx_host_policy;

sdx_status sdx_runtime_host_policy(const sdx_runtime* runtime, sdx_host_policy* out_policy);

/* Called from the watchdog thread when the watchdog tier changes (ADR-007 ④). Must be
 * thread-safe; NULL clears the callback. */
typedef void (*sdx_memory_fn)(sdx_watchdog_level level, sdx_memory_pressure pressure,
                              const char* reason, void* user);
void sdx_set_memory_callback(sdx_runtime* runtime, sdx_memory_fn fn, void* user);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* SYDRIX_SYDRIX_H */
