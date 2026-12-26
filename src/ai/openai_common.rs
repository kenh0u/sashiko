// Copyright 2026 The Sashiko Authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Plumbing common to the OpenAI transports: the pieces that depend on the
//! vendor rather than on the endpoint the request goes to.  Authentication,
//! error classification, retry timing, and token estimation are identical
//! whichever endpoint serves the request; only the request and response
//! bodies differ.

use crate::ai::sse::{
    Flow, ReadError, SseEvent, StreamEnd, is_event_stream, is_unlabelled, opens_document,
    read_events_after, read_opening,
};
use crate::ai::{AiDelta, AiErrorClass, ClassifyAiError, DeltaSink, classify_status_code};
use crate::settings::ServiceTier;
use crate::utils::redact_secret;
use anyhow::{Context, Result};
use regex::Regex;
use reqwest::Client;
use reqwest::header::HeaderMap;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer};
use serde_json::Value;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

#[derive(Debug, thiserror::Error)]
pub enum OpenAiCompatError {
    #[error("Rate limit exceeded, retry after {0:?}")]
    RateLimitExceeded(Duration),
    /// ChatGPT / Codex subscription window quota (`usage_limit_reached`),
    /// carrying the plan tier and window reset timestamp when reported by the
    /// backend so callers can fail over immediately or wait until reset.
    #[error("{summary}")]
    UsageLimitReached {
        retry_after: Option<Duration>,
        resets_at: Option<i64>,
        plan_type: Option<String>,
        limit_window_minutes: Option<u64>,
        summary: String,
    },
    /// A 429 the endpoint will keep returning until the account is funded or
    /// its plan/spend cap is changed. It shares a status with the rate limit
    /// but not a remedy.
    #[error("Quota exhausted: {0}")]
    QuotaExhausted(String),
    #[error("Transient error: {1}, retry after {0:?}")]
    TransientError(Duration, String),
    #[error("Authentication error: {0}")]
    AuthenticationError(String),
    #[error("API error {0}: {1}")]
    ApiError(reqwest::StatusCode, String),
    /// A failure the endpoint reports inside a 200 reply rather than as an
    /// HTTP status.  Only /v1/responses does this.
    #[error("Response failed: {0}")]
    ResponseFailed(String),
}

impl OpenAiCompatError {
    /// Builds a [`OpenAiCompatError::UsageLimitReached`] from parsed quota
    /// metadata fields, computing `retry_after` relative to `now_unix` when
    /// `resets_at` or `resets_in_seconds` is provided.
    ///
    /// A reset time that has passed while the endpoint still refuses, because
    /// of clock skew or a window that is slow to reopen, says nothing about
    /// when to try again.  It yields no `retry_after`, which leaves the pace
    /// to the caller's backoff.
    pub fn from_usage_limit_fields(
        plan_type: Option<String>,
        resets_at: Option<i64>,
        resets_in_seconds: Option<u64>,
        limit_window_minutes: Option<u64>,
        message: Option<&str>,
        header_retry_after: Option<Duration>,
        now_unix: i64,
    ) -> Self {
        let effective_resets_at = resets_at.or_else(|| {
            resets_in_seconds
                .filter(|&s| s > 0)
                .map(|s| now_unix.saturating_add(s as i64))
        });
        let retry_after = effective_resets_at
            .and_then(|ts| u64::try_from(ts.saturating_sub(now_unix)).ok())
            .filter(|&secs| secs > 0)
            .or(resets_in_seconds.filter(|&secs| secs > 0))
            .map(Duration::from_secs)
            .or(header_retry_after.filter(|wait| !wait.is_zero()));

        let mut meta = Vec::new();
        if let Some(plan) = plan_type.as_deref().filter(|s| !s.is_empty()) {
            meta.push(format!("plan={plan}"));
        }
        if let Some(mins) = limit_window_minutes.filter(|&m| m > 0) {
            meta.push(format!("window={mins}m"));
        }
        if let Some(ts) = effective_resets_at {
            if let Some(dt) = chrono::DateTime::<chrono::Utc>::from_timestamp(ts, 0) {
                let wait_secs = ts.saturating_sub(now_unix).max(0);
                meta.push(format!(
                    "resets_at={} (in {}s)",
                    dt.to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
                    wait_secs
                ));
            } else {
                meta.push(format!("resets_at={ts}"));
            }
        } else if let Some(dur) = retry_after {
            meta.push(format!("retry_after={}s", dur.as_secs()));
        }

        let mut summary = "OpenAI usage limit reached".to_string();
        if !meta.is_empty() {
            summary.push_str(&format!(" ({})", meta.join(", ")));
        }
        if let Some(msg) = message.map(str::trim).filter(|s| !s.is_empty()) {
            summary.push_str(": ");
            summary.push_str(msg);
        }

        OpenAiCompatError::UsageLimitReached {
            retry_after,
            resets_at: effective_resets_at,
            plan_type,
            limit_window_minutes,
            summary,
        }
    }
}

impl ClassifyAiError for OpenAiCompatError {
    fn ai_error_class(&self) -> AiErrorClass {
        match self {
            OpenAiCompatError::RateLimitExceeded(retry_after) => AiErrorClass::RateLimit {
                retry_after: *retry_after,
            },
            OpenAiCompatError::UsageLimitReached { retry_after, .. } => AiErrorClass::RateLimit {
                retry_after: retry_after.unwrap_or(Duration::from_secs(60)),
            },
            OpenAiCompatError::QuotaExhausted(_) => AiErrorClass::Fatal,
            OpenAiCompatError::TransientError(retry_after, _) => AiErrorClass::Transient {
                retry_after: *retry_after,
            },
            OpenAiCompatError::AuthenticationError(_) => AiErrorClass::Fatal,
            OpenAiCompatError::ApiError(status, _) => {
                classify_status_code(*status).unwrap_or(AiErrorClass::Fatal)
            }
            OpenAiCompatError::ResponseFailed(_) => AiErrorClass::Fatal,
        }
    }

    fn ai_error_detail(&self) -> Option<&str> {
        match self {
            OpenAiCompatError::UsageLimitReached { summary, .. } => Some(summary.as_str()),
            _ => None,
        }
    }
}

/// Deserializes a usage sub-object, dropping it when it does not fit the
/// shape we model.  The counts are accounting, and losing them costs less
/// than losing a completion that arrived intact.
pub fn lenient_option<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: DeserializeOwned,
{
    let value = Value::deserialize(deserializer)?;
    Ok(serde_json::from_value(value).unwrap_or(None))
}

/// Builds the HTTP client both transports use.  The key comes from the
/// environment rather than from settings, so an instance that has none
/// still builds a client and fails at the endpoint with a 401.  A builder
/// failure is returned rather than papered over with a bare client: that
/// one would carry neither the key nor the timeout, and its 401 would
/// point at the key.
pub fn build_http_client(api_timeout_secs: u64) -> Result<Client> {
    build_http_client_with_key(api_timeout_secs, None)
}

/// `build_http_client` with a key given by the caller; the environment is
/// consulted only when `api_key` is `None`.
pub fn build_http_client_with_key(api_timeout_secs: u64, api_key: Option<&str>) -> Result<Client> {
    let api_key = api_key
        .map(str::to_string)
        .or_else(|| {
            std::env::var("OPENAI_API_KEY")
                .or_else(|_| std::env::var("LLM_API_KEY"))
                .ok()
        })
        .unwrap_or_default();

    let mut headers = reqwest::header::HeaderMap::new();
    if !api_key.is_empty()
        && let Ok(value) = reqwest::header::HeaderValue::from_str(&format!("Bearer {}", api_key))
    {
        headers.insert("Authorization", value);
    }

    reqwest::Client::builder()
        .default_headers(headers)
        .timeout(Duration::from_secs(api_timeout_secs))
        .build()
        .context("Failed to build the OpenAI HTTP client")
}

/// Builds an HTTP client with no default `Authorization` header so dynamic
/// OAuth transports never inherit a stray `OPENAI_API_KEY` from the process
/// environment.
pub fn build_bare_http_client(api_timeout_secs: u64) -> Result<Client> {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(api_timeout_secs))
        .build()
        .context("Failed to build the OpenAI OAuth HTTP client")
}

/// Normalize a base URL so it always ends with `endpoint_path`.
///
/// LM Studio and other OpenAI-compatible servers document the base URL as
/// `http://localhost:1234/v1`, expecting the client to append the endpoint
/// path.  A client POSTs directly to the URL this returns, so the full path
/// has to be present.
pub fn normalize_base_url(url: &str, endpoint_path: &str) -> Result<String> {
    let trimmed = url.trim_end_matches('/');

    let (base, path) = match trimmed.split_once("://") {
        Some((scheme, rest)) => match rest.split_once('/') {
            Some((host, path)) => (format!("{scheme}://{host}"), format!("/{}", path)),
            None => (trimmed.to_string(), String::new()),
        },
        None => return Err(anyhow::anyhow!("Invalid url scheme in OpenAI url {}", url)),
    };

    // If the caller supplied a full URL that already targets the endpoint,
    // accept it verbatim. This allows any OpenAI-compatible provider to be
    // configured via `base_url` alone, including endpoints whose path is not
    // otherwise recognised such as z.ai's coding-plan gateway
    // (https://api.z.ai/api/coding/paas/v4/chat/completions).
    if path.ends_with(endpoint_path) {
        return Ok(format!("{base}{path}"));
    }

    let path = match path.as_str() {
        "" => endpoint_path.to_string(),
        "/v1" => format!("/v1{endpoint_path}"),
        "/api/v1" => format!("/api/v1{endpoint_path}"),
        "/backend-api" | "/backend-api/codex" | "/backend-api/codex/v1"
            if endpoint_path == "/responses" =>
        {
            format!("/backend-api/codex{endpoint_path}")
        }
        _ => return Err(anyhow::anyhow!("Invalid OpenAI url {}", url)),
    };

    Ok(format!("{base}{path}"))
}

/// Whether `url` targets the ChatGPT / Codex subscription backend
/// (`chatgpt.com/backend-api/...`), which speaks a stricter subset of the
/// Responses wire format (no `max_output_tokens`, typed content parts,
/// mandatory `instructions`, and stateless replayed reasoning items).
pub fn is_codex_subscription_url(url: &str) -> bool {
    let Some((scheme, rest)) = url.trim().split_once("://") else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("https") && !scheme.eq_ignore_ascii_case("http") {
        return false;
    }
    let (authority, path) = match rest.split_once('/') {
        Some((authority, tail)) => (authority, format!("/{tail}")),
        None => (rest, String::new()),
    };
    let host = authority
        .rsplit_once('@')
        .map(|(_, h)| h)
        .unwrap_or(authority);
    let host = host
        .split_once(':')
        .map(|(h, _)| h)
        .unwrap_or(host)
        .to_ascii_lowercase();
    (host == "chatgpt.com" || host.ends_with(".chatgpt.com")) && path.starts_with("/backend-api")
}

/// The tier a response reports when it differs from the configured one.
///
/// OpenAI echoes the tier on every response.  A request sent as "flex"
/// that the account could not run there comes back "default" and is billed
/// at the standard rate, and the echo is the only place that shows.  "auto"
/// leaves the choice to the project, so any echo matches it.
pub fn service_tier_mismatch(requested: Option<ServiceTier>, echoed: Option<&str>) -> Option<&str> {
    match (requested, echoed) {
        (None | Some(ServiceTier::Auto), _) | (_, None) => None,
        (Some(requested), Some(echoed)) if echoed == requested.as_str() => None,
        (Some(_), Some(echoed)) => Some(echoed),
    }
}

/// Warns, once per process, that a request ran on a tier other than the
/// configured one.  Every response repeats the tier on the debug-level
/// "OpenAI response received" line, so the later ones stay visible there.
pub fn warn_on_service_tier_mismatch(requested: Option<ServiceTier>, echoed: Option<&str>) {
    static WARNED: AtomicBool = AtomicBool::new(false);
    let (Some(requested), Some(ran)) = (requested, service_tier_mismatch(requested, echoed)) else {
        return;
    };
    if !WARNED.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            "OpenAI ran a request on service tier {ran}, not the configured {}",
            requested.as_str()
        );
    }
}

/// Whether an error is the OpenAI API, or a compatible endpoint, refusing
/// the temperature field for this model.  The API names the field in param
/// and sends type invalid_request_error; code is not consulted for that
/// shape, because /v1/chat/completions sends unsupported_value where
/// /v1/responses sends null for the same refusal.  Gateways that leave
/// param out are recognized by the message text instead.
pub fn rejects_temperature_parameter(error: &OpenAiCompatError) -> bool {
    let OpenAiCompatError::ApiError(status, body) = error else {
        return false;
    };
    if !matches!(
        *status,
        reqwest::StatusCode::BAD_REQUEST | reqwest::StatusCode::UNPROCESSABLE_ENTITY
    ) {
        return false;
    }

    let parsed = serde_json::from_str::<Value>(body).ok();
    let detail = parsed.as_ref().map(|value| &value["error"]);
    let param = detail.and_then(|value| value["param"].as_str());
    let kind = detail.and_then(|value| value["type"].as_str());
    let code = detail.and_then(|value| value["code"].as_str());
    if param == Some("temperature")
        && (kind == Some("invalid_request_error") || code == Some("unsupported_parameter"))
    {
        return true;
    }

    let message = detail
        .and_then(|value| value["message"].as_str())
        .unwrap_or(body)
        .to_ascii_lowercase();
    message.contains("unsupported parameter: 'temperature'")
        || message.contains("unsupported parameter: \"temperature\"")
        || message.contains("unsupported parameter: temperature")
        || message.contains("temperature is not supported")
        || message.contains("'temperature' is not supported")
        || message.contains("does not support temperature") // LiteLLM
}

fn strip_temperature(body: &mut Value) -> bool {
    body.as_object_mut()
        .and_then(|fields| fields.remove("temperature"))
        .is_some()
}

/// Whether an error is a Responses endpoint (such as ChatGPT / Codex
/// subscription backend or a strict proxy) refusing `max_output_tokens` as an
/// unsupported or unknown parameter. Range validation errors (such as a minimum
/// token count) are deliberately not matched so invalid budgets still surface.
pub fn rejects_max_output_tokens_parameter(error: &OpenAiCompatError) -> bool {
    let OpenAiCompatError::ApiError(status, body) = error else {
        return false;
    };
    if !matches!(
        *status,
        reqwest::StatusCode::BAD_REQUEST | reqwest::StatusCode::UNPROCESSABLE_ENTITY
    ) {
        return false;
    }

    let parsed = serde_json::from_str::<Value>(body).ok();
    let detail = parsed.as_ref().map(|value| &value["error"]);
    let param = detail.and_then(|value| value["param"].as_str());
    let kind = detail.and_then(|value| value["type"].as_str());
    let code = detail.and_then(|value| value["code"].as_str());
    let message = detail
        .and_then(|value| value["message"].as_str())
        .or_else(|| parsed.as_ref().and_then(|value| value["detail"].as_str()))
        .unwrap_or(body)
        .to_ascii_lowercase();

    let mentions_unsupported = message.contains("unsupported parameter")
        || message.contains("unknown parameter")
        || message.contains("unrecognized")
        || message.contains("not supported")
        || message.contains("does not support")
        || message.contains("extra inputs are not permitted")
        || message.contains("unexpected field");

    if param == Some("max_output_tokens")
        && (code == Some("unsupported_parameter")
            || code == Some("unknown_parameter")
            || (kind == Some("invalid_request_error") && mentions_unsupported))
    {
        return true;
    }

    message.contains("max_output_tokens") && mentions_unsupported
}

fn strip_max_output_tokens(body: &mut Value) -> bool {
    body.as_object_mut()
        .and_then(|fields| fields.remove("max_output_tokens"))
        .is_some()
}

/// Whether a 429 body reports an exhausted or non-included account rather than
/// a recoverable rate or window limit. Both arrive as 429; only the body
/// separates them. Match on `error.type` / `error.code` (including Codex's
/// `usage_not_included` and `spend_limit_reached`). A body that will not parse
/// falls back to a substring search: mistaking a rate limit for exhaustion ends
/// one review, while the reverse retries forever.
fn is_insufficient_quota(error_text: &str) -> bool {
    match serde_json::from_str::<Value>(error_text) {
        Ok(body) => {
            let err = &body["error"];
            let kind = err["type"].as_str().unwrap_or("");
            let code = err["code"].as_str().unwrap_or("");
            matches!(kind, "insufficient_quota" | "usage_not_included")
                || matches!(
                    code,
                    "insufficient_quota"
                        | "credit_balance_exhausted"
                        | "organization_usage_limit_exceeded"
                        | "spend_limit_reached"
                )
        }
        Err(_) => error_text.contains("insufficient_quota"),
    }
}

/// Reads a Unix timestamp in seconds, rounding a fractional one up so that
/// a wait derived from it does not end early.
pub fn unix_seconds(value: &Value) -> Option<i64> {
    value.as_i64().or_else(|| {
        value
            .as_f64()
            .map(f64::ceil)
            .filter(|secs| (0.0..=i64::MAX as f64).contains(secs))
            .map(|secs| secs as i64)
    })
}

fn parse_usage_limit_reached(
    error_text: &str,
    retry_after_duration: Option<Duration>,
    now_unix: i64,
) -> Option<OpenAiCompatError> {
    let parsed = serde_json::from_str::<Value>(error_text).ok()?;
    let err = parsed
        .get("error")
        .filter(|v| v.is_object())
        .or_else(|| parsed.get("detail").filter(|v| v.is_object()))
        .unwrap_or(&parsed);
    let kind = err.get("type").and_then(Value::as_str).unwrap_or("");
    let code = err.get("code").and_then(Value::as_str).unwrap_or("");
    let is_usage_limit = matches!(
        kind,
        "usage_limit_reached"
            | "workspace_owner_usage_limit_reached"
            | "workspace_member_usage_limit_reached"
    ) || matches!(
        code,
        "usage_limit_reached"
            | "workspace_owner_usage_limit_reached"
            | "workspace_member_usage_limit_reached"
    );
    if !is_usage_limit || code == "spend_limit_reached" {
        return None;
    }

    let plan_type = err
        .get("plan_type")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let resets_at = err.get("resets_at").and_then(unix_seconds);
    let resets_in_seconds = err.get("resets_in_seconds").and_then(Value::as_u64);
    let limit_window_minutes = err.get("limit_window_minutes").and_then(Value::as_u64);
    let message = err.get("message").and_then(Value::as_str);

    Some(OpenAiCompatError::from_usage_limit_fields(
        plan_type,
        resets_at,
        resets_in_seconds,
        limit_window_minutes,
        message,
        retry_after_duration,
        now_unix,
    ))
}

/// POSTs `body` to `url` and decodes the reply, mapping every failure to the
/// class the retry path acts on.  The endpoint decides the shape of `T`; the
/// status handling above it does not depend on which endpoint answered.
///
/// A reasoning model samples at a fixed temperature of 1 and answers any
/// other value with a 400 or a 422.  The planning phases ask for 0.0, so that
/// status, which classifies as fatal, would end the review before the
/// model sees the patch.  On such a reply the field is dropped and the
/// request sent once more, and `temperature_unsupported` records the
/// refusal so later requests through the same client omit the field up
/// front.  The refusal is learned from the reply rather than the model
/// name, so a new model or a compatible endpoint needs no list to
/// maintain.
///
/// With `stream` set, the request is expected to carry `"stream": true`,
/// and an event-stream reply is folded back into the document a
/// non-streamed request returns before it is decoded.  A reply that comes
/// back as a plain document anyway is decoded as one.  Returns whether
/// the reply was an event stream; `on_delta`, when given, sees each piece
/// of a streamed reply as it arrives.
pub async fn post_json<T: DeserializeOwned>(
    client: &Client,
    url: &str,
    headers: &HeaderMap,
    body: &mut Value,
    temperature_unsupported: &AtomicBool,
    stream: Option<NewAssembler>,
    on_delta: Option<DeltaSink<'_>>,
) -> Result<(T, bool), OpenAiCompatError> {
    post_json_with_fallbacks(
        client,
        url,
        headers,
        body,
        temperature_unsupported,
        None,
        stream,
        on_delta,
    )
    .await
}

/// [`post_json`] with an optional memoized `max_output_tokens_unsupported`
/// fallback for Responses endpoints that reject `max_output_tokens`.
#[allow(clippy::too_many_arguments)]
pub async fn post_json_with_fallbacks<T: DeserializeOwned>(
    client: &Client,
    url: &str,
    headers: &HeaderMap,
    body: &mut Value,
    temperature_unsupported: &AtomicBool,
    max_output_tokens_unsupported: Option<&AtomicBool>,
    stream: Option<NewAssembler>,
    on_delta: Option<DeltaSink<'_>>,
) -> Result<(T, bool), OpenAiCompatError> {
    if temperature_unsupported.load(Ordering::Relaxed) {
        strip_temperature(body);
    }
    if max_output_tokens_unsupported.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        strip_max_output_tokens(body);
    }
    let nothing = |_| {};
    let on_delta = on_delta.unwrap_or(&nothing);
    loop {
        match post_json_once(client, url, headers, body, stream, on_delta).await {
            Err(ref error) if rejects_temperature_parameter(error) && strip_temperature(body) => {
                tracing::debug!(
                    "{url} takes only the default temperature; resending without the field"
                );
                temperature_unsupported.store(true, Ordering::Relaxed);
            }
            Err(ref error)
                if max_output_tokens_unsupported.is_some()
                    && rejects_max_output_tokens_parameter(error)
                    && strip_max_output_tokens(body) =>
            {
                tracing::debug!("{url} rejects max_output_tokens; resending without the field");
                if let Some(flag) = max_output_tokens_unsupported {
                    flag.store(true, Ordering::Relaxed);
                }
            }
            other => return other,
        }
    }
}

/// Folds the events of one streamed reply back into the document the
/// endpoint returns for the same request without streaming.
pub trait StreamAssembler: Send {
    /// The event that ends a complete stream, named in the error for a
    /// stream that ends without it.
    fn terminal_event(&self) -> &'static str;

    /// Whether a stream that ended without its terminal event still holds
    /// the whole generation.
    fn complete_at_eof(&self) -> bool {
        false
    }

    /// Takes one event, returning `Flow::Done` once the document is
    /// complete.  An event that breaks the format is an error.
    fn on_event(&mut self, event: SseEvent) -> Result<Flow, OpenAiCompatError>;

    /// The rebuilt document.  Called only after `on_event` returned
    /// `Flow::Done`, or the stream ended and `complete_at_eof` held.
    fn into_document(self: Box<Self>) -> Value;

    /// What the last `on_event` added to the reply, for a caller watching
    /// it being written.  Empty for an assembler whose events carry whole
    /// documents rather than pieces.
    fn take_deltas(&mut self) -> Vec<AiDelta> {
        Vec::new()
    }
}

/// Makes the assembler for one request.  A function rather than a value,
/// because the temperature fallback sends a request twice.
pub type NewAssembler = fn() -> Box<dyn StreamAssembler>;

/// An event that breaks the stream's format.  It fails the way a body that
/// does not parse fails: the endpoint would send the same again.
pub fn stream_protocol_error(detail: impl std::fmt::Display) -> OpenAiCompatError {
    let detail = redact_secret(&detail.to_string());
    tracing::error!("Malformed OpenAI event stream: {}", detail);
    OpenAiCompatError::ApiError(reqwest::StatusCode::OK, format!("Stream error: {detail}"))
}

/// Parses an event's data as the JSON object every OpenAI event carries.
pub fn event_json(event: &SseEvent) -> Result<Value, OpenAiCompatError> {
    match serde_json::from_str::<Value>(&event.data) {
        Ok(value) if value.is_object() => Ok(value),
        Ok(_) => Err(stream_protocol_error("event data is not a JSON object")),
        Err(e) => Err(stream_protocol_error(format_args!(
            "event data is not JSON: {e}"
        ))),
    }
}

/// A failure to read the rest of a reply, which another attempt may not
/// meet.
fn body_read_error(detail: &str) -> OpenAiCompatError {
    tracing::error!("Failed to read OpenAI response body: {}", detail);
    OpenAiCompatError::TransientError(Duration::from_secs(30), detail.to_string())
}

/// Reads an event-stream reply and returns the document it rebuilds, as
/// JSON text for the same decoding a plain reply goes through.  `opening`
/// is what has already been read of the body.
async fn collect_stream(
    opening: Vec<u8>,
    res: reqwest::Response,
    new_assembler: NewAssembler,
    on_delta: DeltaSink<'_>,
) -> Result<String, OpenAiCompatError> {
    let mut assembler = new_assembler();
    let mut on_event = |event: SseEvent| {
        let flow = assembler.on_event(event)?;
        for delta in assembler.take_deltas() {
            on_delta(delta);
        }
        Ok(flow)
    };
    match read_events_after(opening, res, &mut on_event).await {
        Ok(StreamEnd::Terminal) => {}
        Ok(StreamEnd::Eof) if assembler.complete_at_eof() => {
            tracing::debug!(
                "OpenAI stream ended without {}; every choice had finished",
                assembler.terminal_event()
            );
        }
        Ok(StreamEnd::Eof) => {
            return Err(body_read_error(&format!(
                "stream ended before {}",
                assembler.terminal_event()
            )));
        }
        Err(ReadError::Transport(e)) => {
            return Err(body_read_error(&redact_secret(&e.to_string())));
        }
        Err(ReadError::Framing(e)) => return Err(stream_protocol_error(e)),
        Err(ReadError::Handler(e)) => return Err(e),
    }
    serde_json::to_string(&assembler.into_document())
        .map_err(|e| stream_protocol_error(format_args!("rebuilt document: {e}")))
}

/// The pattern a 429 body states its retry hint in, compiled once for the
/// process rather than on every request.  The literal is fixed, so the
/// compile cannot fail.
fn retry_in_regex() -> &'static Regex {
    static RETRY_IN: OnceLock<Regex> = OnceLock::new();
    RETRY_IN.get_or_init(|| {
        Regex::new(r"Please retry in ([0-9.]+)s").expect("the retry hint pattern is a valid regex")
    })
}

async fn post_json_once<T: DeserializeOwned>(
    client: &Client,
    url: &str,
    headers: &HeaderMap,
    body: &Value,
    stream: Option<NewAssembler>,
    on_delta: DeltaSink<'_>,
) -> Result<(T, bool), OpenAiCompatError> {
    // Request headers replace default headers of the same name, so an extra
    // authorization header overrides the bearer token.
    let request = client.post(url).headers(headers.clone()).json(body);
    let mut res = match request.send().await {
        Ok(res) => res,
        Err(e) => {
            let err_str = redact_secret(&e.to_string());
            tracing::error!("OpenAI request failed (transport): {}", err_str);
            return Err(OpenAiCompatError::TransientError(
                Duration::from_secs(30),
                err_str,
            ));
        }
    };

    if res.status().is_success() {
        let status = res.status();
        let mut opening = Vec::new();
        let streamed = if stream.is_none() {
            false
        } else if is_unlabelled(&res) {
            opening = read_opening(&mut res)
                .await
                .map_err(|e| body_read_error(&redact_secret(&e.to_string())))?;
            !opens_document(&opening)
        } else {
            is_event_stream(&res)
        };
        let body_text = match stream {
            Some(new_assembler) if streamed => {
                collect_stream(opening, res, new_assembler, on_delta).await?
            }
            _ if !opening.is_empty() => {
                let rest = res
                    .bytes()
                    .await
                    .map_err(|e| body_read_error(&redact_secret(&e.to_string())))?;
                opening.extend_from_slice(&rest);
                String::from_utf8_lossy(&opening).into_owned()
            }
            _ => res
                .text()
                .await
                .map_err(|e| body_read_error(&redact_secret(&e.to_string())))?,
        };
        return match serde_json::from_str::<T>(&body_text) {
            Ok(response) => Ok((response, streamed)),
            Err(e) => {
                tracing::error!("Failed to decode OpenAI response: {}", e);
                Err(OpenAiCompatError::ApiError(
                    status,
                    format!("Parse error: {}", e),
                ))
            }
        };
    }

    let status = res.status();

    let retry_after_duration = res
        .headers()
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|h| h.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
        .map(Duration::from_secs);

    let error_text = redact_secret(&res.text().await.unwrap_or_default());

    Err(status_error(status, retry_after_duration, error_text))
}

/// Types an error status by what retrying can do about it.  `error_text`
/// is the redacted body that came with it.
pub fn status_error(
    status: reqwest::StatusCode,
    retry_after_duration: Option<Duration>,
    error_text: String,
) -> OpenAiCompatError {
    match status.as_u16() {
        429 if is_insufficient_quota(&error_text) => {
            tracing::error!("OpenAI quota exhausted: {}", error_text);
            OpenAiCompatError::QuotaExhausted(error_text)
        }
        429 => {
            let now_unix = chrono::Utc::now().timestamp();
            if let Some(usage_limit) =
                parse_usage_limit_reached(&error_text, retry_after_duration, now_unix)
            {
                tracing::warn!("{usage_limit}");
                return usage_limit;
            }
            let default_retry = retry_after_duration.unwrap_or(Duration::from_secs(60));
            let retry_duration = retry_in_regex()
                .captures(&error_text)
                .and_then(|caps| caps[1].parse::<f64>().ok())
                .and_then(|secs| Duration::try_from_secs_f64(secs).ok())
                .unwrap_or(default_retry);
            tracing::warn!(
                "OpenAI 429 Rate Limit. Retry in {}s",
                retry_duration.as_secs_f64()
            );
            OpenAiCompatError::RateLimitExceeded(retry_duration)
        }
        401 => OpenAiCompatError::AuthenticationError(error_text),
        500..=599 => {
            tracing::warn!("OpenAI Server Error {}: {}", status, error_text);
            OpenAiCompatError::TransientError(
                retry_after_duration.unwrap_or(Duration::from_secs(0)),
                error_text,
            )
        }
        _ => OpenAiCompatError::ApiError(status, error_text),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::ai::DEFAULT_RETRY_AFTER;

    const CHAT: &str = "/chat/completions";

    #[test]
    fn service_tier_mismatch_reports_only_a_different_tier() {
        use ServiceTier::{Auto, Flex};
        assert_eq!(service_tier_mismatch(None, Some("default")), None);
        assert_eq!(service_tier_mismatch(Some(Auto), Some("default")), None);
        assert_eq!(service_tier_mismatch(Some(Flex), Some("flex")), None);
        assert_eq!(service_tier_mismatch(Some(Flex), None), None);
        assert_eq!(
            service_tier_mismatch(Some(Flex), Some("default")),
            Some("default")
        );
    }

    /// The bodies gpt-6-luna and gpt-5.6-sol returned for temperature 0.0
    /// on 2026-09-24, from /v1/chat/completions and from /v1/responses.
    pub(crate) const TEMPERATURE_REFUSED: &str = r#"{
  "error": {
    "message": "Unsupported value: 'temperature' does not support 0.0 with this model. Only the default (1) value is supported.",
    "type": "invalid_request_error",
    "param": "temperature",
    "code": "unsupported_value"
  }
}"#;
    pub(crate) const TEMPERATURE_REFUSED_RESPONSES: &str = r#"{
  "error": {
    "message": "Unsupported parameter: 'temperature' is not supported with this model.",
    "type": "invalid_request_error",
    "param": "temperature",
    "code": null
  }
}"#;

    fn refused(body: &str) -> OpenAiCompatError {
        OpenAiCompatError::ApiError(reqwest::StatusCode::BAD_REQUEST, body.to_string())
    }

    #[test]
    fn rejects_temperature_parameter_reads_type_and_param() {
        assert!(rejects_temperature_parameter(&refused(TEMPERATURE_REFUSED)));
        assert!(rejects_temperature_parameter(&refused(
            TEMPERATURE_REFUSED_RESPONSES
        )));

        // Another unsupported field, and another kind of error naming the
        // temperature field, both keep the value in the request.
        let other_param =
            TEMPERATURE_REFUSED.replace(r#""param": "temperature""#, r#""param": "top_p""#);
        assert!(!rejects_temperature_parameter(&refused(&other_param)));
        let other_type = TEMPERATURE_REFUSED.replace(
            r#""type": "invalid_request_error""#,
            r#""type": "server_error""#,
        );
        assert!(!rejects_temperature_parameter(&refused(&other_type)));

        assert!(!rejects_temperature_parameter(&refused("")));
    }

    #[test]
    fn rejects_temperature_parameter_matches_only_explicit_unsupported_errors() {
        let error = |status, message: &str| {
            OpenAiCompatError::ApiError(
                status,
                serde_json::json!({"error": {"message": message}}).to_string(),
            )
        };
        assert!(rejects_temperature_parameter(&error(
            reqwest::StatusCode::BAD_REQUEST,
            "Unsupported parameter: 'temperature' is not supported with this model."
        )));
        assert!(rejects_temperature_parameter(&OpenAiCompatError::ApiError(
            reqwest::StatusCode::UNPROCESSABLE_ENTITY,
            serde_json::json!({"error": {"param": "temperature", "code": "unsupported_parameter"}})
                .to_string(),
        )));
        assert!(!rejects_temperature_parameter(&error(
            reqwest::StatusCode::BAD_REQUEST,
            "Temperature must be between 0 and 1"
        )));
        assert!(!rejects_temperature_parameter(&error(
            reqwest::StatusCode::BAD_REQUEST,
            "Unsupported parameter: 'max_tokens'"
        )));
        assert!(!rejects_temperature_parameter(&error(
            reqwest::StatusCode::UNAUTHORIZED,
            "Unsupported parameter: 'temperature'"
        )));
    }

    /// Serve one canned reply per connection, in order, and record each
    /// request body.
    pub(crate) async fn serve_replies(
        replies: Vec<(u16, String)>,
    ) -> (String, std::sync::Arc<std::sync::Mutex<Vec<Value>>>) {
        serve_typed_replies(
            replies
                .into_iter()
                .map(|(status, body)| (status, "application/json", body))
                .collect(),
        )
        .await
    }

    /// As serve_replies, with each reply's content type given.  An empty
    /// one leaves the header out.
    pub(crate) async fn serve_typed_replies(
        replies: Vec<(u16, &'static str, String)>,
    ) -> (String, std::sync::Arc<std::sync::Mutex<Vec<Value>>>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let recorder = seen.clone();
        tokio::spawn(async move {
            for (status, content_type, body) in replies {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = vec![0u8; 65536];
                let mut n = 0;
                let request = loop {
                    n += sock.read(&mut buf[n..]).await.unwrap();
                    let text = String::from_utf8_lossy(&buf[..n]).into_owned();
                    if let Some((head, tail)) = text.split_once("\r\n\r\n") {
                        let len: usize = head
                            .lines()
                            .find_map(|l| l.strip_prefix("content-length: "))
                            .and_then(|v| v.trim().parse().ok())
                            .unwrap_or(0);
                        if tail.len() >= len {
                            break tail.to_string();
                        }
                    }
                };
                recorder
                    .lock()
                    .unwrap()
                    .push(serde_json::from_str(&request).unwrap());
                let content_type = match content_type {
                    "" => String::new(),
                    media => format!("content-type: {media}\r\n"),
                };
                let reply = format!(
                    "HTTP/1.1 {status} X\r\n{content_type}content-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                sock.write_all(reply.as_bytes()).await.unwrap();
                sock.shutdown().await.unwrap();
            }
        });
        (format!("http://{addr}/v1"), seen)
    }

    #[test]
    fn strip_temperature_reports_whether_the_field_was_present() {
        let mut body = serde_json::json!({"model": "m", "temperature": 0.0});
        assert!(strip_temperature(&mut body));
        assert!(body.get("temperature").is_none());
        assert!(!strip_temperature(&mut body));
        assert_eq!(body["model"], "m");
    }

    #[test]
    fn test_openai_compat_error_classification() {
        let cases = [
            (
                OpenAiCompatError::RateLimitExceeded(Duration::from_secs(7)),
                AiErrorClass::RateLimit {
                    retry_after: Duration::from_secs(7),
                },
            ),
            (
                OpenAiCompatError::TransientError(Duration::from_secs(11), "busy".to_string()),
                AiErrorClass::Transient {
                    retry_after: Duration::from_secs(11),
                },
            ),
            (
                OpenAiCompatError::AuthenticationError("bad key".to_string()),
                AiErrorClass::Fatal,
            ),
            (
                OpenAiCompatError::QuotaExhausted("no credits".to_string()),
                AiErrorClass::Fatal,
            ),
            (
                OpenAiCompatError::ApiError(
                    reqwest::StatusCode::SERVICE_UNAVAILABLE,
                    "unavailable".to_string(),
                ),
                AiErrorClass::Transient {
                    retry_after: DEFAULT_RETRY_AFTER,
                },
            ),
            (
                OpenAiCompatError::ApiError(
                    reqwest::StatusCode::BAD_REQUEST,
                    "bad request".to_string(),
                ),
                AiErrorClass::Fatal,
            ),
        ];

        for (err, expected) in cases {
            assert_eq!(err.ai_error_class(), expected);
        }
    }

    /// The live body an exhausted account returns, and the one a genuine
    /// rate limit returns.  Both are 429; only `error.type` separates them.
    #[test]
    fn test_insufficient_quota_is_told_from_a_rate_limit() {
        let exhausted = r#"{"error":{"message":"You have no credits remaining.",
            "type":"insufficient_quota","param":null,
            "code":"credit_balance_exhausted"}}"#;
        let throttled = r#"{"error":{"message":"Rate limit reached. Please retry in 1.2s",
            "type":"requests","param":null,"code":"rate_limit_exceeded"}}"#;

        assert!(is_insufficient_quota(exhausted));
        assert!(!is_insufficient_quota(throttled));
        // An unparseable body still has to be told apart.
        assert!(is_insufficient_quota("502 Bad Gateway: insufficient_quota"));
        assert!(!is_insufficient_quota("502 Bad Gateway"));
    }

    #[test]
    fn test_normalize_base_url_appends_chat_completions() {
        // LM Studio style: just /v1
        assert_eq!(
            normalize_base_url("http://localhost:1234/v1", CHAT).unwrap(),
            "http://localhost:1234/v1/chat/completions"
        );
        // Trailing slash
        assert_eq!(
            normalize_base_url("http://localhost:1234/v1/", CHAT).unwrap(),
            "http://localhost:1234/v1/chat/completions"
        );
        // Already has full path
        assert_eq!(
            normalize_base_url("https://api.openai.com/v1/chat/completions", CHAT).unwrap(),
            "https://api.openai.com/v1/chat/completions"
        );
        // Full path with trailing slash
        assert_eq!(
            normalize_base_url("http://localhost:1234/v1/chat/completions/", CHAT).unwrap(),
            "http://localhost:1234/v1/chat/completions"
        );
        // Bare host
        assert_eq!(
            normalize_base_url("http://localhost:1234", CHAT).unwrap(),
            "http://localhost:1234/chat/completions"
        );
        // Test the specific nested bogus path scenario we analyzed
        assert!(normalize_base_url("http://localhost:1234/v1/text/completions", CHAT).is_err());
        // Bare host with different host
        assert_eq!(
            normalize_base_url("https://openai.com", CHAT).unwrap(),
            "https://openai.com/chat/completions"
        );
        // OpenRouter /api/v1 style paths
        assert_eq!(
            normalize_base_url("https://openrouter.ai/api/v1", CHAT).unwrap(),
            "https://openrouter.ai/api/v1/chat/completions"
        );
        assert_eq!(
            normalize_base_url("https://openrouter.ai/api/v1/", CHAT).unwrap(),
            "https://openrouter.ai/api/v1/chat/completions"
        );
        assert_eq!(
            normalize_base_url("https://openrouter.ai/api/v1/chat/completions", CHAT).unwrap(),
            "https://openrouter.ai/api/v1/chat/completions"
        );
        // z.ai / Zhipu endpoints: full URLs ending in /chat/completions are
        // accepted verbatim, so providers with otherwise-unrecognised paths
        // (direct API and coding-plan gateway) can be used via base_url only.
        assert_eq!(
            normalize_base_url("https://api.z.ai/api/paas/v4/chat/completions", CHAT).unwrap(),
            "https://api.z.ai/api/paas/v4/chat/completions"
        );
        let coding = "https://api.z.ai/api/coding/paas/v4/chat/completions";
        assert_eq!(normalize_base_url(coding, CHAT).unwrap(), coding);
        // Trailing slash on a full endpoint URL is trimmed
        let coding_slash = format!("{coding}/");
        assert_eq!(normalize_base_url(&coding_slash, CHAT).unwrap(), coding);
        // Paths that are not full chat/completions URLs and are not a known
        // shorthand are still rejected.
        assert!(normalize_base_url("https://api.z.ai/api/paas/v4", CHAT).is_err());
        // Test arbitrary deep nested paths that shouldn't be accepted
        let nested = "http://localhost:1234/v1/v1v1/text/completions";
        assert!(normalize_base_url(nested, CHAT).is_err());
        // Test strings completely lacking a valid protocol scheme format
        assert!(normalize_base_url("completely-broken-input-string", CHAT).is_err());
    }

    #[test]
    fn test_lenient_option_drops_a_shape_it_cannot_read() -> Result<()> {
        #[derive(Debug, Default, Deserialize)]
        struct Details {
            #[serde(default)]
            cached_tokens: Option<u32>,
        }

        #[derive(Debug, Deserialize)]
        struct Usage {
            #[serde(default, deserialize_with = "lenient_option")]
            details: Option<Details>,
        }

        let usage: Usage = serde_json::from_str(r#"{"details": {"cached_tokens": 12}}"#)?;
        assert_eq!(usage.details.and_then(|d| d.cached_tokens), Some(12));

        for details in [r#"{"cached_tokens": 1920.5}"#, r#""1920""#, "null"] {
            let usage: Usage = serde_json::from_str(&format!(r#"{{"details": {details}}}"#))?;
            assert!(usage.details.is_none(), "{details}");
        }

        Ok(())
    }

    #[test]
    fn test_codex_subscription_url_detection_and_normalization() {
        assert_eq!(
            normalize_base_url("https://chatgpt.com/backend-api", "/responses").unwrap(),
            "https://chatgpt.com/backend-api/codex/responses"
        );
        assert_eq!(
            normalize_base_url("https://chatgpt.com/backend-api/codex", "/responses").unwrap(),
            "https://chatgpt.com/backend-api/codex/responses"
        );
        assert_eq!(
            normalize_base_url("https://chatgpt.com/backend-api/codex/", "/responses").unwrap(),
            "https://chatgpt.com/backend-api/codex/responses"
        );
        assert_eq!(
            normalize_base_url(
                "https://chatgpt.com/backend-api/codex/responses",
                "/responses"
            )
            .unwrap(),
            "https://chatgpt.com/backend-api/codex/responses"
        );
        // Chat completions are never served under /backend-api/codex.
        assert!(normalize_base_url("https://chatgpt.com/backend-api/codex", CHAT).is_err());

        assert!(is_codex_subscription_url(
            "https://chatgpt.com/backend-api/codex/responses"
        ));
        assert!(is_codex_subscription_url(
            "https://ab.chatgpt.com:443/backend-api/codex/responses"
        ));
        assert!(!is_codex_subscription_url(
            "https://api.openai.com/v1/responses"
        ));
        assert!(!is_codex_subscription_url(
            "https://evilchatgpt.com/backend-api/codex/responses"
        ));
        assert!(!is_codex_subscription_url(
            "https://chatgpt.com.evil.example/backend-api/codex/responses"
        ));
    }

    #[test]
    fn test_rejects_max_output_tokens_parameter_matches_only_unsupported_refusals() {
        let openai_shape = OpenAiCompatError::ApiError(
            reqwest::StatusCode::BAD_REQUEST,
            serde_json::json!({
                "error": {
                    "message": "Unsupported parameter: 'max_output_tokens' is not supported with this model.",
                    "type": "invalid_request_error",
                    "param": "max_output_tokens",
                    "code": "unsupported_parameter"
                }
            })
            .to_string(),
        );
        assert!(rejects_max_output_tokens_parameter(&openai_shape));

        let codex_detail_shape = OpenAiCompatError::ApiError(
            reqwest::StatusCode::BAD_REQUEST,
            serde_json::json!({
                "detail": "Extra inputs are not permitted: max_output_tokens"
            })
            .to_string(),
        );
        assert!(rejects_max_output_tokens_parameter(&codex_detail_shape));

        let range_error = OpenAiCompatError::ApiError(
            reqwest::StatusCode::BAD_REQUEST,
            serde_json::json!({
                "error": {
                    "message": "Invalid 'max_output_tokens': integer below minimum value. Expected a value >= 16, but got 1.",
                    "type": "invalid_request_error",
                    "param": "max_output_tokens",
                    "code": "integer_below_min_value"
                }
            })
            .to_string(),
        );
        assert!(!rejects_max_output_tokens_parameter(&range_error));
    }

    #[test]
    fn test_usage_limit_reached_and_403_status_classification() {
        let now = chrono::Utc::now().timestamp();
        let target_reset = now + 1800;
        let body_with_reset = serde_json::json!({
            "error": {
                "type": "usage_limit_reached",
                "message": "5-hour usage window reached for your subscription.",
                "plan_type": "plus",
                "resets_at": target_reset,
                "limit_window_minutes": 300,
            }
        })
        .to_string();

        let err = status_error(
            reqwest::StatusCode::TOO_MANY_REQUESTS,
            None,
            body_with_reset,
        );
        match &err {
            OpenAiCompatError::UsageLimitReached {
                retry_after,
                resets_at,
                plan_type,
                limit_window_minutes,
                summary,
            } => {
                assert_eq!(*resets_at, Some(target_reset));
                assert_eq!(plan_type.as_deref(), Some("plus"));
                assert_eq!(*limit_window_minutes, Some(300));
                let wait = retry_after.expect("resets_at yields retry_after").as_secs();
                assert!((1795..=1805).contains(&wait), "unexpected wait={wait}");
                assert!(summary.contains("OpenAI usage limit reached"), "{summary}");
                assert!(summary.contains("plan=plus"), "{summary}");
                assert!(summary.contains("window=300m"), "{summary}");
                assert!(summary.contains("resets_at="), "{summary}");
                assert_eq!(err.ai_error_detail(), Some(summary.as_str()));
            }
            other => panic!("expected UsageLimitReached, got {other:?}"),
        }
        assert!(matches!(
            err.ai_error_class(),
            AiErrorClass::RateLimit { .. }
        ));

        // Without resets_at or Retry-After, retry_after stays None so callers
        // can fall back to standard exponential backoff while preserving detail.
        let body_without_reset = serde_json::json!({
            "error": {
                "type": "usage_limit_reached",
                "message": "Weekly usage limit reached.",
                "plan_type": "pro",
            }
        })
        .to_string();
        let err_no_reset = status_error(
            reqwest::StatusCode::TOO_MANY_REQUESTS,
            None,
            body_without_reset,
        );
        match &err_no_reset {
            OpenAiCompatError::UsageLimitReached {
                retry_after,
                resets_at,
                plan_type,
                summary,
                ..
            } => {
                assert!(retry_after.is_none());
                assert!(resets_at.is_none());
                assert_eq!(plan_type.as_deref(), Some("pro"));
                assert!(summary.contains("plan=pro"));
            }
            other => panic!("expected UsageLimitReached, got {other:?}"),
        }
        assert_eq!(
            err_no_reset.ai_error_class(),
            AiErrorClass::RateLimit {
                retry_after: Duration::from_secs(60),
            }
        );

        // r-2: A reset time that has passed is reported but sets no delay.
        // Taking it for one retried every second for as long as the endpoint
        // kept refusing.
        for (resets_at, extra, header, expected) in [
            (now - 5, None, None, None),
            (now, None, Some(0), None),
            (now - 5, None, Some(90), Some(90)),
            (now - 5, Some(120), Some(90), Some(120)),
        ] {
            let err = OpenAiCompatError::from_usage_limit_fields(
                Some("plus".to_string()),
                Some(resets_at),
                extra,
                None,
                None,
                header.map(Duration::from_secs),
                now,
            );
            let OpenAiCompatError::UsageLimitReached {
                retry_after,
                resets_at: reported,
                summary,
                ..
            } = &err
            else {
                panic!("expected UsageLimitReached, got {err:?}");
            };
            assert_eq!(*retry_after, expected.map(Duration::from_secs));
            assert_eq!(*reported, Some(resets_at));
            assert!(summary.contains("resets_at="), "{summary}");
            assert_eq!(
                err.ai_error_class(),
                AiErrorClass::RateLimit {
                    retry_after: Duration::from_secs(expected.unwrap_or(60)),
                }
            );
        }

        // spend_limit_reached and usage_not_included are fatal QuotaExhausted.
        for fatal_body in [
            serde_json::json!({"error": {"type": "usage_limit_reached", "code": "spend_limit_reached", "message": "cap"}}),
            serde_json::json!({"error": {"type": "usage_not_included", "message": "upgrade"}}),
        ] {
            let fatal_err = status_error(
                reqwest::StatusCode::TOO_MANY_REQUESTS,
                None,
                fatal_body.to_string(),
            );
            assert!(matches!(fatal_err, OpenAiCompatError::QuotaExhausted(_)));
            assert_eq!(fatal_err.ai_error_class(), AiErrorClass::Fatal);
        }

        // J-2 / m-1: 401 maps to AuthenticationError (triggers OAuth 401 refresh),
        // while 403 maps to ApiError(403) (Fatal, never triggers token rotation).
        let err_401 = status_error(
            reqwest::StatusCode::UNAUTHORIZED,
            None,
            "expired".to_string(),
        );
        assert!(matches!(err_401, OpenAiCompatError::AuthenticationError(_)));

        let err_403 = status_error(
            reqwest::StatusCode::FORBIDDEN,
            None,
            "workspace denied".to_string(),
        );
        assert!(matches!(
            err_403,
            OpenAiCompatError::ApiError(reqwest::StatusCode::FORBIDDEN, _)
        ));
        assert_eq!(err_403.ai_error_class(), AiErrorClass::Fatal);
    }
}
