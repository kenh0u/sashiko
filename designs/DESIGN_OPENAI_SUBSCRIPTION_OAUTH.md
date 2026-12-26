# DESIGN: OpenAI Subscription (ChatGPT / Codex OAuth) Support

## Context

`OpenAiResponsesClient` (`src/ai/openai_responses.rs`) speaks OpenAI's
`/v1/responses` endpoint using a static platform API key (`OPENAI_API_KEY` or
caller-supplied `api_key`). ChatGPT Plus / Pro / Team / Enterprise
subscriptions expose reasoning and coding models (such as the `gpt-5.4`,
`gpt-5.5`, `gpt-5.6`, and Codex model families) through a distinct OAuth 2.0
grant and backend endpoint without per-token API billing.

Cross-checking three reference implementations — OpenAI's official `codex-rs`
(`openai/codex`), `OpenClaw` (`openclaw/openclaw`), and `Hermes Agent`
(`NousResearch/hermes-agent`) — establishes the exact protocol contract:

1. **OAuth 2.0 Issuer & Client Registration:**
   - Issuer: `https://auth.openai.com`
   - Public client ID: `app_EMoamEEZ73f0CkXaXp7hrann`
   - Token endpoint: `https://auth.openai.com/oauth/token`
     (`application/x-www-form-urlencoded` for authorization-code exchange;
     `application/json` for `refresh_token` rotation, matching `codex-rs`)
   - **Device Code Flow** (headless / SSH friendly):
     - `POST https://auth.openai.com/api/accounts/deviceauth/usercode` with
       JSON `{"client_id": "..."}` returns `{device_auth_id, user_code, interval}`.
     - User visits `https://auth.openai.com/codex/device` and enters `user_code`.
     - Client polls `POST https://auth.openai.com/api/accounts/deviceauth/token`
       with JSON `{device_auth_id, user_code}` (`403` / `404` while pending;
       `200` returns `{authorization_code, code_verifier, code_challenge}`).
     - Client exchanges `authorization_code` + `code_verifier` at
       `POST /oauth/token` with
       `redirect_uri = "https://auth.openai.com/deviceauth/callback"`.
   - **Browser Authorization-Code + PKCE (`S256`) Flow** (fallback for
     organizations that disable device-code grants):
     - `GET https://auth.openai.com/oauth/authorize` with
       `response_type=code`, `client_id`, `scope="openid profile email offline_access"`,
       `code_challenge`, `code_challenge_method=S256`, `state`,
       `id_token_add_organizations=true`, `codex_cli_simplified_flow=true`, and
       `redirect_uri="http://127.0.0.1:1455/auth/callback"` (registered
       fallback port `1457`).
2. **Single-Use Rotating Refresh Tokens:**
   - Every `grant_type=refresh_token` call to `/oauth/token` consumes the
     submitted `refresh_token` and returns a new `(access_token, refresh_token)`
     pair. Replaying an already-consumed refresh token returns
     `refresh_token_reused` / `invalid_grant` and can revoke the entire grant
     family.
3. **ChatGPT / Codex Responses Backend Wire Differences:**
   - Endpoint: `https://chatgpt.com/backend-api/codex/responses`
   - Required headers derived from the `access_token` JWT payload claim
     `https://api.openai.com/auth`:
     - `Authorization: Bearer <access_token>`
     - `ChatGPT-Account-ID: <chatgpt_account_id>`
     - `x-openai-internal-codex-residency: <residency>` (from
       `chatgpt_data_residency` or `chatgpt_compute_residency`, when present;
       omitting it causes `401` on residency-enforced workspaces)
     - Client identification headers (`User-Agent` and `originator`; requests
       without `User-Agent` are blocked at the edge)
   - Request payload constraints:
     - **`max_output_tokens` is rejected (`400 Bad Request`)**: neither
       `codex-rs` (`ResponsesApiRequest` in `codex-api/src/common.rs`) nor
       Hermes (`is_codex_backend` branch in `agent/transports/codex.py`) sends
       `max_output_tokens` to `chatgpt.com/backend-api/codex/responses`.
     - **Message `content` must use typed content parts**: plain string
       shorthand (`"content": "hi"`) is rejected with `400`
       (`{"detail": "Unsupported content type"}`); user/developer text must be
       `[{"type": "input_text", "text": "..."}]` and assistant text must be
       `[{"type": "output_text", "text": "..."}]`.
     - **Top-level `instructions` is required** (non-empty string) and `input`
       role items accept `"user"`, `"assistant"`, and `"developer"` (not
       `"system"`).
     - **`stream: true` and `store: false` are required**: replies arrive as
       SSE (`text/event-stream`).
     - Replayed `reasoning` items must omit `id` when `store: false` and carry
       only `encrypted_content` and `summary`.
     - Sampling `temperature` is omitted (reasoning models on the Codex
       backend reject `temperature` with `400`).

---

## Core Design Decisions

### 1. Layer Placement: `sashiko` Core + Thin `chassis` Wiring

**Decision:** Place the OAuth protocol implementation, token store, serialized
refresh engine, reactive 401 retry, JWT header derivation, and Codex
`/responses` wire adaptation inside **`sashiko`** (`src/ai/openai_oauth.rs`,
`src/ai/openai_responses.rs`, `src/ai/openai_common.rs`, compiled
unconditionally including `--no-default-features`), and add only thin
configuration and CLI wiring in **`chassis`** (`egmnt` route/settings mapping
+ `chassis auth` CLI subcommand delegating to `sashiko::ai::openai_oauth`).

**Rationale:**
- **Single owner of transport, auth, and wire format:** In the
  `chassis` -> `egmnt` -> `sashiko` architecture (`crates/egmnt/Cargo.toml`,
  `crates/egmnt/src/sashiko_bridge.rs`), `sashiko` owns HTTP clients, headers,
  streaming SSE assembly, and request/response translation.
- **Connection pooling and dynamic token rotation:** `sashiko`'s existing API-key
  path bakes a static `Authorization` header into `reqwest::Client::default_headers`
  at construction time, and `egmnt::EngineMount` caches `Arc<dyn AiProvider>`
  keyed by `ProviderKey` (which includes `api_key`). Putting OAuth refresh in
  `chassis`/`egmnt` and passing an access token string down as `api_key` would
  either freeze stale tokens in cached providers, rebuild `reqwest::Client`
  TLS pools on every rotation, or prevent reactive `401` refresh-and-retry
  inside `OpenAiResponsesClient::post_request`.
- **Tight coupling between subscription auth and `/responses` wire rules:**
  Omitting `max_output_tokens`, formatting message parts as
  `input_text`/`output_text`, mapping system items to `"developer"`, forcing
  `stream: true`, and pairing `Authorization` with `ChatGPT-Account-ID` +
  residency headers all belong directly to `OpenAiResponsesClient`.
- **Reuse across standalone binaries:** Implementing the core in `sashiko`
  (`default-features = false` compatible, adding zero external crates) enables
  `chassis` daemon, standalone `egmnt`, and `sashiko review` alike.
- **Why thin `chassis` wiring is still needed:** `chassis` users configure
  providers in `~/.config/chassis/init.lua` and install the `chassis`/`egmnt`
  binaries rather than the `sashiko` binary. Exposing `kind = "openai-codex"`
  (and `auth = "oauth"`) in `egmnt` plus `chassis auth login|status|logout`
  makes the feature turnkey without duplicating a single line of OAuth or wire
  logic.

### 2. Credential Storage & Serialized Refresh

**Decision:**
1. **Dedicated XDG State Store (Isolated from `~/.codex/auth.json`):**
   - Standalone `sashiko` default: `$XDG_STATE_HOME/sashiko/openai-oauth.json`
     (fallback `~/.local/state/sashiko/openai-oauth.json`).
   - `chassis` / `egmnt` default: `$XDG_STATE_HOME/chassis/openai-oauth.json`
     (fallback `~/.local/state/chassis/openai-oauth.json`, matching
     `~/.local/state/chassis/{sessions,web-auth,pto-oauth}`).
   - Override precedence: explicit config (`[ai.openai_compat] oauth_file` /
     `init.lua` `auth_file` / CLI `--auth-file`) > `OPENAI_OAUTH_FILE` env var
     > application default.
   - **Never share or auto-mutate `~/.codex/auth.json`:** Because OpenAI
     refresh tokens are single-use, sharing `~/.codex/auth.json` with a
     concurrent `codex` CLI or editor extension causes `refresh_token_reused`
     collisions that invalidate the user's session. Signing in creates an
     independent OAuth grant.
   - **Permissions & Atomicity:** Parent directory created with mode `0700`;
     temporary sibling file `.openai-oauth.json.tmp.<nonce>` opened with mode
     `0600` *before* writing bytes, flushed with `sync_all()`, and atomically
     renamed over the target file. All structs holding tokens implement custom
     `fmt::Debug` masking secrets as `"***"`.

2. **Two-Level Refresh Serialization (In-Process + Cross-Process `flock` + Compare-and-Adopt):**
   - **Process-wide manager deduplication:** A canonical-path registry
     (`HashMap<ManagerKey, Arc<OpenAiOAuthManager>>`) ensures that multiple
     `OpenAiResponsesClient` instances in the same process (e.g., different
     models or reasoning efforts in `egmnt`) share one `Arc<OpenAiOAuthManager>`.
     The registry keeps it for the life of the process: `chassis` builds its
     providers per request, and a grant that could not be saved yet, or the
     mutex around a refresh in flight, must not go away with one of them.
   - **Fast path:** When the in-memory cached credential is present, its disk
     `(mtime, len)` matches (so external `auth login` account switches hot-reload
     without daemon restarts), its `access_token` is not within
     `REFRESH_SKEW_SECS` (`120s`) of `expires_at`, and no `401` forced refresh
     was requested, return the derived headers immediately with zero locking or
     network I/O.
   - **Slow path (Proactive expiry or Reactive `401`):**
     1. Acquire the manager's async `refresh_mutex: tokio::sync::Mutex<()>`
        (serializes all tasks in the current process without blocking Tokio
        worker threads, and prevents in-process `flock` re-entrancy).
     2. Re-check in-memory state: if a sibling task in this process already
        rotated past `observed_access_token` and the new token is valid, adopt
        it immediately (in-process singleflight).
     3. Acquire an exclusive OS file lock (`std::fs::File::try_lock` with
        bounded retry up to `30s`, exceeding the `20s` token HTTP timeout) on
        `<oauth_file>.lock` (mode `0600`) inside `tokio::task::spawn_blocking`.
        When the wait times out, or the lock file exists but cannot be opened or
        locked, stop with a `TransientError`: a peer may be spending the same
        single-use token. Going on under the in-process mutex alone is allowed
        only when no lock file exists and the directory refuses to create one.
        Saving a grant kept in memory after a failed write follows the same rule.
     4. While holding `<oauth_file>.lock`, re-read `<oauth_file>` from disk:
        - **Compare-and-Adopt:** If the on-disk `refresh_token` or
          `access_token` differs from the caller's `observed` pair and the
          on-disk `access_token` is valid (not expired and not equal to a
          `401`-rejected token), another process (`chassis`, `egmnt`, or
          `sashiko`) already refreshed or re-logged in. Update memory cache,
          release locks, and return the adopted token **without calling
          `POST /oauth/token`**.
     5. Otherwise perform `POST https://auth.openai.com/oauth/token` inside a
        task on a process-lifetime runtime owned by this module (so neither
        interactive caller cancellation nor teardown of the per-call runtime an
        embedder such as `chassis` drives it from ever aborts an in-flight
        single-use rotation before persistence) with JSON
        `{client_id, grant_type: "refresh_token", refresh_token}` (bounded
        `64 KiB` response read, `20s` timeout) while still holding the lock:
        - On `200 OK`: extract `access_token`, new `refresh_token` (falling
          back to the previous one only if omitted), `expires_at` (from
          `expires_in` or JWT `exp`), and JWT `chatgpt_account_id`, commit the
          rotated grant to memory immediately (`dirty = true`) before writing
          atomically (`0600`) via `spawn_blocking`, clear `dirty` on write
          success (or retain in memory and retry flushing on later requests if
          the filesystem failed transiently), and release locks.
          While a grant stays unsaved, remember the `refresh_token` last read
          from disk: the file keeps that consumed token however many rotations
          pass, so only a different one is a newer login to adopt. A credential
          file missing from an existing directory is a logout and drops the
          unsaved grant.
        - On `429`, `5xx`, transport error, or uncoded `403` (e.g. Cloudflare /
          proxy block): surface as `RateLimitExceeded` or `TransientError`
          without marking the refresh token dead or corrupting the stored file;
          if a proactive skew refresh fails transiently while the current
          `access_token` is still unexpired, continue with the unexpired token.
        - On permanent OAuth rejection (`401`, or `400`/`403` carrying
          `invalid_grant`, `refresh_token_reused`, `refresh_token_expired`,
          `refresh_token_invalidated`, `invalid_token`,
          `invalid_refresh_token`): record the SHA-256 fingerprint of the
          dead `refresh_token` in memory so concurrent callers do not hammer
          `auth.openai.com` with a dead grant (automatically cleared when disk
          holds a different `refresh_token` after re-login), and return an
          actionable `OpenAiCompatError::AuthenticationError`.
   - **Reactive `401`-Only Recovery & Subscription Window Quota Classification:**
     - If `/responses` returns `401 Unauthorized` (never `403 Forbidden`, which
       signals workspace/WAF/policy denial rather than token expiry) on an
       OAuth-backed request, `OpenAiResponsesClient` invokes
       `refresh_after_unauthorized(&used_access_token)` once and retries the
       request at most once with the fresh headers.
     - HTTP `429` (or SSE error) carrying `error.type = "usage_limit_reached"`
       parses `plan_type`, `resets_at`, and `limit_window_minutes` into
       `OpenAiCompatError::UsageLimitReached` so embedders can switch to a
       fallback profile immediately or display and sleep until `resets_at`.
       A `resets_at` that has already passed sets no delay, so the caller's
       own backoff paces the retries.

### 3. `max_output_tokens` Handling (Three-Layer Defense)

**Decision:**
1. **Automatic Omission on Subscription / Codex Routes (Primary):**
   When `OpenAiResponsesClient` runs in OAuth subscription mode (`auth = "oauth"`
   / `provider = "openai-codex"`) or targets a ChatGPT Codex backend URL
   (`chatgpt.com/backend-api/codex`), `ResponsesRequest::max_output_tokens` is
   unconditionally set to `None` (omitted from the serialized JSON), even when
   the caller (such as `chassis` / `egmnt`, which stamps `max_tokens = 16000`
   on every `RequestIR`) supplies a non-zero `max_tokens`.
2. **Explicit Zero-Means-Omit Configuration:**
   Setting `max_tokens = 0` in `[ai.openai_compat]` (or `max_output_tokens = 0`
   in `chassis` `init.lua`) also omits `max_output_tokens` on any `/responses`
   endpoint, matching `GeminiSettings::max_tokens` (`0` = omit cap).
3. **Reactive `400` Refusal Fallback & Memoization:**
   Mirroring `temperature_unsupported: AtomicBool` in `src/ai/openai_common.rs`,
   `post_json` detects explicit `400`/`422` parameter refusals naming
   `max_output_tokens` (`param == "max_output_tokens"` with
   `invalid_request_error` / `unsupported_parameter`, or `"unsupported parameter: 'max_output_tokens'"`), strips `max_output_tokens` from the JSON body,
   records `max_output_tokens_unsupported = true` on the client, and resends
   once. Custom relays fronting a subscription backend therefore self-heal
   without manual configuration.
4. **Backward Compatibility for Platform API Keys:**
   Existing `provider = "openai"` + `api = "responses"` routes using API keys
   against `https://api.openai.com/v1/responses` continue to send
   `max_output_tokens: Some(max_tokens)` and keep the exact same
   `cache_identity` string as before.

---

## Streaming Delta Assembly on `/responses`

`chassis` (`egmnt::EngineMount`) drives all providers via
`AiProvider::generate_content_stream` and builds live assistant turns from the
emitted `AiDelta` sequence. (`generate_content` preserves its non-streaming
default for API-key `/v1/responses`, while `generate_content_stream` requests
`stream: true` matching `OpenAiCompatClient` and `ClaudeClient`.) Because the
ChatGPT Codex backend requires `stream: true` and frequently emits terminal
`response.completed` / `response.incomplete` events with `"output": []`,
`"output": null`, no `"output"` field at all, or only some of the items,
`ResponsesStream` records each `response.output_item.done` item by
`output_index` and completes `response.output` from them before terminal
reconciliation. Text that was streamed but that neither list holds is added from
the delta state. A call is added from it only when the reply completed: in a
reply that was cut off, a call without a finished item, or with one marked
`"status": "incomplete"`, is dropped rather than returned with arguments the
model never finished. It emits:
- `AiDelta::Thought` on `response.reasoning_summary_text.delta` /
  `response.reasoning_text.delta`,
- `AiDelta::Text` on `response.output_text.delta`,
- `AiDelta::ToolCallStart` / `ToolCallDelta` / `ToolCallStop` across
  `response.output_item.added`, `response.function_call_arguments.delta`, and
  `response.output_item.done`, with no `ToolCallStop` for a call the reply was
  cut off in, so an embedder that builds turns from deltas can tell it apart,
- Lossless terminal reconciliation on `response.completed` /
  `response.incomplete` (emitting `AiDelta::ThoughtSignature` and any item
  whose intermediate delta events were omitted by a compact server stream,
  without duplicating already-streamed deltas).

---

## Testing Strategy (Offline / Mock-Verified)

1. **OAuth Unit & Mock HTTP Tests (`src/ai/openai_oauth.rs`):**
   - JWT payload parsing for `chatgpt_account_id`, residency claims, and `exp`
     (plus malformed/opaque token resilience).
   - PKCE `S256` verifier/challenge generation, constant-time `state`
     validation, and `0600` atomic file persistence.
   - Mock OAuth token server verifying:
     - Device-code flow (`usercode` -> pending `403`/`404` poll -> `200` code ->
       `oauth/token` exchange).
     - Browser loopback callback PKCE exchange.
     - Concurrent refresh serialization: N parallel tasks across multiple
       `OpenAiOAuthManager` instances pointing at the same `oauth_file` issue
       **exactly 1** `POST /oauth/token` call when rotating a single-use
       refresh token; peers adopt the rotated token from disk instead of
       triggering `refresh_token_reused`.
     - Error classification: `429` (`RateLimitExceeded`, file preserved) vs
       `400 invalid_grant` / `refresh_token_reused` (`AuthenticationError` +
       dead-grant fingerprint suppression until re-login).
2. **Responses Wire & 401 Recovery Tests (`src/ai/openai_responses.rs`, `src/ai/openai_common.rs`):**
   - Subscription mode omits `max_output_tokens` and `temperature`, sets
     `instructions`, formats user/assistant/developer messages as typed
     `input_text`/`output_text` parts, omits replayed `reasoning.id`, forces
     `stream: true`, and attaches `Authorization`, `ChatGPT-Account-ID`, and
     `x-openai-internal-codex-residency`.
   - Standard API-key mode preserves `max_output_tokens`, string message
     shorthand, `reasoning.id`, and existing `cache_identity`.
   - Reactive `400` `max_output_tokens` refusal strips the field, resends once,
     and memoizes omission for subsequent calls.
   - Reactive `401` on an OAuth client refreshes the token once against the
     mock OAuth server and retries `/responses` with the new bearer and account
     headers.
   - `generate_content_stream` emits live `Thought`, `Text`,
     `ThoughtSignature`, and `ToolCall*` deltas without loss or duplication.
3. **`chassis` / `egmnt` Integration Tests (`crates/egmnt`):**
   - `init.lua` `kind = "openai-codex"` (and `kind = "openai-responses"` with
     `auth = "oauth"`) compiles cleanly and routes through `EngineMount` to a
     mock Codex SSE server + mock OAuth refresh server, verifying no
     `max_output_tokens` appears on the wire even when `RequestIR.max_tokens`
     is `Some(16000)`.
