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

//! OpenAI's `/v1/responses` endpoint.
//!
//! The chat transport in `openai.rs` serves every OpenAI-compatible vendor
//! sashiko supports and stays the default.  This one reaches what that
//! endpoint cannot: the gpt-5.6 family refuses a request carrying function
//! tools unless reasoning is off, and a project whose gpt-5.4 grant is
//! scoped to this endpoint gets "does not have access" from the other one.
//!
//! See designs/DESIGN_OPENAI_RESPONSES_TRANSPORT.md.

use crate::ai::openai_common::{
    NewAssembler, OpenAiCompatError, StreamAssembler, build_bare_http_client,
    build_http_client_with_key, event_json, is_codex_subscription_url, lenient_option,
    normalize_base_url, post_json_with_fallbacks, stream_protocol_error, unix_seconds,
};
use crate::ai::openai_oauth::OpenAiOAuthManager;
use crate::ai::sse::{Flow, SseEvent};
use crate::ai::{
    AiDelta, AiImage, AiMessage, AiProvider, AiRequest, AiResponse, AiResponseFormat, AiRole,
    AiTool, AiUsage, Delivery, DeltaSink, ProviderCapabilities, ToolCall, deltas_of,
};
use crate::settings::ServiceTier;
use anyhow::{Context, Result};
use async_trait::async_trait;
use reqwest::Client;
use reqwest::header::{ACCEPT, HeaderMap, HeaderName, HeaderValue, USER_AGENT};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

/// Path this transport speaks, appended to a `base_url` that names only the
/// API root.
const ENDPOINT_PATH: &str = "/responses";

/// Asks for the reasoning blob in the reply.  Nothing is kept server-side,
/// so this is the only way the next turn can hand the chain back.
const INCLUDE_ENCRYPTED_REASONING: &str = "reasoning.encrypted_content";

/// Fallback top-level `instructions` required by the ChatGPT / Codex
/// subscription backend when a caller supplies no system prompt.
const DEFAULT_CODEX_INSTRUCTIONS: &str = "You are a helpful assistant.";

/// Default `originator` header identifying Sashiko when speaking to the
/// ChatGPT / Codex subscription backend (callers such as `chassis` can
/// override via `extra_headers`).
const DEFAULT_ORIGINATOR: &str = "sashiko";

#[derive(Debug, Serialize, Deserialize)]
pub struct ResponsesRequest {
    pub model: String,
    /// Where the system prompt goes.  There is no system message in the
    /// input array.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    pub input: Vec<ResponsesItem>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ResponsesTool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<ResponsesReasoningConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<Value>,
    /// Defaults to true at the endpoint, which retains the prompt.  A patch
    /// review bot has no reason to leave copies of its prompts there.
    pub store: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub include: Vec<String>,
    /// Processing tier.  Omitted unless configured, which leaves the
    /// request on the account's default tier.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<ServiceTier>,
    /// Per-session cache routing hint supported by the ChatGPT / Codex
    /// Responses backend when `conversation_id` is available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_key: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponsesReasoningConfig {
    pub effort: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponsesTool {
    #[serde(rename = "type")]
    pub tool_type: String,
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

/// One element of the `input` or `output` array.  Both directions use the
/// same item types, which is what lets a reasoning item go back out the way
/// it came in.  An item type this build does not model deserializes as
/// `Other` rather than failing the whole reply.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponsesItem {
    Message(ResponsesMessage),
    FunctionCall(ResponsesFunctionCall),
    FunctionCallOutput(ResponsesFunctionCallOutput),
    Reasoning(ResponsesReasoning),
    #[serde(other)]
    Other,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponsesMessage {
    pub role: String,
    pub content: ResponsesContent,
}

/// A message sent as input carries its text directly; one that comes back
/// carries a list of parts.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ResponsesContent {
    Text(String),
    Parts(Vec<ResponsesContentPart>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponsesContentPart {
    #[serde(rename = "type")]
    pub part_type: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub text: String,
    /// Set on a part of type "refusal", which carries the model's reason
    /// for declining in place of any text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refusal: Option<String>,
    /// Set on an input part of type "input_image".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_url: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponsesFunctionCall {
    /// The identifier a result refers to.  The item also carries an `id`
    /// (`fc_...`), which is not it.
    pub call_id: String,
    pub name: String,
    /// A JSON object, encoded as a string.
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponsesFunctionCallOutput {
    pub call_id: String,
    pub output: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponsesReasoning {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// Empty unless the request asked for a summary.  Serialized even so:
    /// the endpoint requires the field on an item sent back as input.
    #[serde(default)]
    pub summary: Vec<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encrypted_content: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub content: Vec<Value>,
}

fn null_as_empty_vec<'de, D, T>(deserializer: D) -> std::result::Result<Vec<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Ok(Option::<Vec<T>>::deserialize(deserializer)?.unwrap_or_default())
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ResponsesResponse {
    #[serde(default)]
    pub status: Option<String>,
    /// Set on a reply whose `status` is "failed".  The endpoint answers
    /// 200 in that case, so this is the only account of what went wrong.
    #[serde(default)]
    pub error: Option<ResponsesError>,
    #[serde(default)]
    pub incomplete_details: Option<ResponsesIncompleteDetails>,
    #[serde(default, deserialize_with = "null_as_empty_vec")]
    pub output: Vec<ResponsesItem>,
    #[serde(default)]
    pub usage: ResponsesUsage,
    /// The tier that processed the request; see service_tier_mismatch().
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct ResponsesError {
    #[serde(default)]
    pub code: Option<String>,
    #[serde(default)]
    pub message: Option<String>,
    /// Details of a usage limit.  They only refine the wait and the message,
    /// so one of an unexpected shape is dropped rather than turning a limit
    /// that clears by itself into a reply that does not parse.
    #[serde(default, deserialize_with = "lenient_option")]
    pub plan_type: Option<String>,
    #[serde(default, deserialize_with = "lenient_unix_seconds")]
    pub resets_at: Option<i64>,
    #[serde(default, deserialize_with = "lenient_option")]
    pub limit_window_minutes: Option<u64>,
}

fn lenient_unix_seconds<'de, D>(deserializer: D) -> std::result::Result<Option<i64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(unix_seconds(&Value::deserialize(deserializer)?))
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ResponsesIncompleteDetails {
    #[serde(default)]
    pub reason: Option<String>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct ResponsesUsage {
    #[serde(default)]
    pub input_tokens: u32,
    #[serde(default)]
    pub output_tokens: u32,
    #[serde(default)]
    pub total_tokens: u32,
    #[serde(
        default,
        deserialize_with = "lenient_option",
        skip_serializing_if = "Option::is_none"
    )]
    pub input_tokens_details: Option<ResponsesInputTokensDetails>,
    #[serde(
        default,
        deserialize_with = "lenient_option",
        skip_serializing_if = "Option::is_none"
    )]
    pub output_tokens_details: Option<ResponsesOutputTokensDetails>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct ResponsesInputTokensDetails {
    #[serde(default)]
    pub cached_tokens: Option<u32>,
    /// Reported alongside the cache hit and consumed by nothing today.
    #[serde(default)]
    pub cache_write_tokens: Option<u32>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct ResponsesOutputTokensDetails {
    /// Part of `output_tokens`, and billed as output.  `AiUsage` has no
    /// field for it, so it reaches the log and stops there.
    #[serde(default)]
    pub reasoning_tokens: Option<u32>,
}

impl ResponsesContent {
    /// The refusal text, when the message declines rather than answers.
    fn refusal(&self) -> Option<&str> {
        match self {
            ResponsesContent::Text(_) => None,
            ResponsesContent::Parts(parts) => parts.iter().find_map(|part| part.refusal.as_deref()),
        }
    }

    /// The text of each part in order, borrowed rather than joined.
    fn texts(&self) -> Box<dyn Iterator<Item = &str> + '_> {
        match self {
            ResponsesContent::Text(text) => Box::new(std::iter::once(text.as_str())),
            ResponsesContent::Parts(parts) => Box::new(parts.iter().map(|part| part.text.as_str())),
        }
    }

    fn text(&self) -> String {
        self.texts().collect::<Vec<_>>().concat()
    }
}

pub struct OpenAiResponsesClient {
    model: String,
    base_url: String,
    context_window_size: usize,
    max_tokens: Option<u32>,
    effort: Option<String>,
    service_tier: Option<ServiceTier>,
    /// Learned by post_json_with_fallbacks; see there.
    temperature_unsupported: AtomicBool,
    /// Learned when an endpoint refuses max_output_tokens.
    max_output_tokens_unsupported: AtomicBool,
    /// Ask for an event stream, which keeps bytes flowing while the model
    /// works; see ResponsesStream.
    stream: bool,
    extra_headers: HeaderMap,
    oauth: Option<Arc<OpenAiOAuthManager>>,
    client: Client,
}

impl OpenAiResponsesClient {
    pub fn new(
        base_url: String,
        model: String,
        context_window_size: usize,
        max_tokens: u32,
        api_timeout_secs: u64,
        effort: Option<String>,
        service_tier: Option<ServiceTier>,
    ) -> Result<Self> {
        Self::with_api_key(
            base_url,
            model,
            context_window_size,
            max_tokens,
            api_timeout_secs,
            effort,
            service_tier,
            None,
        )
    }

    /// `new` with the API key given by the caller instead of the environment.
    #[allow(clippy::too_many_arguments)]
    pub fn with_api_key(
        base_url: String,
        model: String,
        context_window_size: usize,
        max_tokens: u32,
        api_timeout_secs: u64,
        effort: Option<String>,
        service_tier: Option<ServiceTier>,
        api_key: Option<&str>,
    ) -> Result<Self> {
        let client = build_http_client_with_key(api_timeout_secs, api_key)?;
        let base_url = normalize_base_url(&base_url, ENDPOINT_PATH)?;

        Ok(Self {
            model,
            base_url,
            context_window_size,
            max_tokens: (max_tokens > 0).then_some(max_tokens),
            effort,
            service_tier,
            temperature_unsupported: AtomicBool::new(false),
            max_output_tokens_unsupported: AtomicBool::new(false),
            stream: false,
            extra_headers: HeaderMap::new(),
            oauth: None,
            client,
        })
    }

    /// Builds a Responses client backed by an OpenAI subscription OAuth grant.
    ///
    /// Uses a bare HTTP client so process-wide `OPENAI_API_KEY` environment
    /// variables never collide with the dynamic OAuth bearer token, enables
    /// SSE streaming by default (required by `chatgpt.com/backend-api/codex`),
    /// and omits `max_output_tokens` on ChatGPT / Codex subscription URLs.
    #[allow(clippy::too_many_arguments)]
    pub fn with_oauth(
        base_url: String,
        model: String,
        context_window_size: usize,
        max_tokens: Option<u32>,
        api_timeout_secs: u64,
        effort: Option<String>,
        service_tier: Option<ServiceTier>,
        oauth: Arc<OpenAiOAuthManager>,
    ) -> Result<Self> {
        crate::ai::openai_oauth::validate_oauth_endpoint_url(&base_url, "OpenAI OAuth base_url")?;
        let client = build_bare_http_client(api_timeout_secs)?;
        let base_url = normalize_base_url(&base_url, ENDPOINT_PATH)?;

        Ok(Self {
            model,
            base_url,
            context_window_size,
            max_tokens: max_tokens.filter(|&n| n > 0),
            effort,
            service_tier,
            temperature_unsupported: AtomicBool::new(false),
            max_output_tokens_unsupported: AtomicBool::new(false),
            stream: true,
            extra_headers: HeaderMap::new(),
            oauth: Some(oauth),
            client,
        })
    }

    /// Whether requests must follow the stricter ChatGPT / Codex subscription
    /// Responses dialect (no `max_output_tokens`, typed message content parts,
    /// required `instructions`, `"developer"` role, and stateless reasoning
    /// replay).
    pub fn is_codex_mode(&self) -> bool {
        self.oauth.is_some() || is_codex_subscription_url(&self.base_url)
    }

    /// Asks for each reply as an event stream rather than one document.
    pub fn with_stream(mut self, stream: bool) -> Self {
        self.stream = stream;
        self
    }

    /// Attaches caller-supplied literal HTTP headers to every request.
    pub fn with_extra_headers(
        mut self,
        headers: &std::collections::BTreeMap<String, String>,
    ) -> Result<Self> {
        for (name, value) in headers {
            let header_name = HeaderName::from_bytes(name.as_bytes())
                .with_context(|| format!("invalid extra header name {name:?}"))?;
            let header_value = HeaderValue::from_str(value)
                .with_context(|| format!("invalid extra header value for {name:?}"))?;
            self.extra_headers.insert(header_name, header_value);
        }
        Ok(self)
    }

    /// OpenAI is the only vendor serving this endpoint, so the default does
    /// not vary with the model the way the chat transport's does.
    pub fn default_base_url() -> String {
        "https://api.openai.com/v1/responses".to_string()
    }

    fn build_request(&self, request: AiRequest) -> Result<ResponsesRequest> {
        let codex_mode = self.is_codex_mode();
        let max_tokens = if codex_mode { None } else { self.max_tokens };
        let mut responses_req = translate_ai_request_with_mode(request, max_tokens, codex_mode)?;
        responses_req.model = self.model.clone();
        // Omitted unless configured, which leaves the model at whatever
        // effort it defaults to.
        responses_req.reasoning = self.effort.clone().map(|effort| {
            let summary =
                (codex_mode && !effort.eq_ignore_ascii_case("none")).then(|| "auto".to_string());
            ResponsesReasoningConfig { effort, summary }
        });
        responses_req.service_tier = self.service_tier;
        Ok(responses_req)
    }

    fn build_oauth_headers(&self, oauth_headers: &HeaderMap, streaming: bool) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(
            USER_AGENT,
            HeaderValue::from_static(concat!("sashiko/", env!("CARGO_PKG_VERSION"))),
        );
        headers.insert(
            HeaderName::from_static("originator"),
            HeaderValue::from_static(DEFAULT_ORIGINATOR),
        );
        if streaming {
            headers.insert(ACCEPT, HeaderValue::from_static("text/event-stream"));
        }
        for (name, value) in oauth_headers {
            headers.insert(name.clone(), value.clone());
        }
        for (name, value) in &self.extra_headers {
            headers.insert(name.clone(), value.clone());
        }
        headers
    }

    async fn post_request(&self, body: &mut Value) -> Result<ResponsesResponse, OpenAiCompatError> {
        self.post_request_with(body, false, None)
            .await
            .map(|(resp, _)| resp)
    }

    async fn post_request_with(
        &self,
        body: &mut Value,
        force_stream: bool,
        on_delta: Option<DeltaSink<'_>>,
    ) -> Result<(ResponsesResponse, bool), OpenAiCompatError> {
        let streaming = self.stream || force_stream || self.is_codex_mode();
        let stream = if streaming {
            if let Some(fields) = body.as_object_mut() {
                fields.insert("stream".to_string(), Value::Bool(true));
            }
            Some(ResponsesStream::boxed as NewAssembler)
        } else {
            None
        };

        let (response, streamed): (ResponsesResponse, bool) = if let Some(oauth) = &self.oauth {
            let auth = oauth.resolve_auth().await?;
            let headers = self.build_oauth_headers(&auth.headers, streaming);
            match post_json_with_fallbacks(
                &self.client,
                &self.base_url,
                &headers,
                body,
                &self.temperature_unsupported,
                Some(&self.max_output_tokens_unsupported),
                stream,
                on_delta,
            )
            .await
            {
                Err(OpenAiCompatError::AuthenticationError(_)) => {
                    tracing::debug!(
                        "OpenAI OAuth request returned 401; refreshing token and retrying once"
                    );
                    let refreshed = oauth
                        .refresh_after_unauthorized(auth.access_token())
                        .await?;
                    let retry_headers = self.build_oauth_headers(&refreshed.headers, streaming);
                    post_json_with_fallbacks(
                        &self.client,
                        &self.base_url,
                        &retry_headers,
                        body,
                        &self.temperature_unsupported,
                        Some(&self.max_output_tokens_unsupported),
                        stream,
                        on_delta,
                    )
                    .await?
                }
                other => other?,
            }
        } else {
            post_json_with_fallbacks(
                &self.client,
                &self.base_url,
                &self.extra_headers,
                body,
                &self.temperature_unsupported,
                Some(&self.max_output_tokens_unsupported),
                stream,
                on_delta,
            )
            .await?
        };

        let details = response.usage.output_tokens_details.as_ref();
        tracing::debug!(
            "OpenAI response received. Tokens: in={}, out={}, reasoning={}, cache_write={}, tier={}",
            response.usage.input_tokens,
            response.usage.output_tokens,
            details.and_then(|d| d.reasoning_tokens).unwrap_or(0),
            response
                .usage
                .input_tokens_details
                .as_ref()
                .and_then(|d| d.cache_write_tokens)
                .unwrap_or(0),
            response.service_tier.as_deref().unwrap_or("-"),
        );
        crate::ai::openai_common::warn_on_service_tier_mismatch(
            self.service_tier,
            response.service_tier.as_deref(),
        );
        Ok((response, streamed))
    }
}

/// Tracks one streamed function call so `AiDelta::ToolCallStart`,
/// `ToolCallDelta`, and `ToolCallStop` use dense zero-based tool positions
/// regardless of reasoning/message items occupying earlier `output_index`
/// positions in the Responses array.
#[derive(Debug, Default)]
struct StreamToolSlot {
    output_index: Option<u64>,
    item_id: Option<String>,
    call_id: Option<String>,
    name: Option<String>,
    accumulated_args: String,
    /// The endpoint sent the finished arguments, which are empty for a tool
    /// that takes none.
    args_done: bool,
    started: bool,
    has_args: bool,
    stopped: bool,
}

/// Rebuilds a streamed reply and emits incremental [`AiDelta`] fragments as
/// SSE events arrive, completing `response.output` from
/// `response.output_item.done` and accumulated delta state whenever a terminal
/// `response.completed` / `response.incomplete` event leaves out `output` or
/// some of its items.
#[derive(Debug, Default)]
struct ResponsesStream {
    document: Option<Value>,
    pending_deltas: Vec<AiDelta>,
    emitted_thought: String,
    emitted_any_thought: bool,
    emitted_text: String,
    emitted_any_text: bool,
    tool_slots: Vec<StreamToolSlot>,
    done_items: std::collections::BTreeMap<u64, Value>,
    next_fallback_item_index: u64,
}

/// Events whose `response` field is the finished response.
const TERMINAL_EVENTS: [&str; 3] = [
    "response.completed",
    "response.incomplete",
    "response.failed",
];

fn item_type(item: &Value) -> Option<&str> {
    item.get("type").and_then(Value::as_str)
}

/// Whether an output item is a call the reply was cut off in, so that its
/// arguments are not what the model meant to send.
fn is_cut_off_call(item: &Value) -> bool {
    item_type(item) == Some("function_call") && item["status"] == "incomplete"
}

/// Whether `items` already accounts for `item`.  Only a call has a key every
/// endpoint repeats from event to event, its `call_id`.  Any other item counts
/// as present once there is one of its type, since listing it twice would
/// repeat its text.
fn accounts_for(items: &[Value], item: &Value) -> bool {
    items.iter().any(|known| {
        item_type(known) == item_type(item)
            && (item_type(item) != Some("function_call") || known["call_id"] == item["call_id"])
    })
}

/// The text of a message item, or nothing for an item of another type.
fn message_text(item: &Value) -> String {
    match &item["content"] {
        _ if item_type(item) != Some("message") => String::new(),
        Value::String(text) => text.clone(),
        Value::Array(parts) => parts.iter().filter_map(|p| p["text"].as_str()).collect(),
        _ => String::new(),
    }
}

impl ResponsesStream {
    fn boxed() -> Box<dyn StreamAssembler> {
        Box::new(Self::default())
    }

    fn ensure_tool_slot(&mut self, output_index: Option<u64>, item_id: Option<&str>) -> usize {
        if let Some(item_id) = item_id.filter(|s| !s.is_empty())
            && let Some(pos) = self
                .tool_slots
                .iter()
                .position(|s| s.item_id.as_deref() == Some(item_id))
        {
            if self.tool_slots[pos].output_index.is_none() {
                self.tool_slots[pos].output_index = output_index;
            }
            return pos;
        }
        if let Some(idx) = output_index
            && let Some(pos) = self
                .tool_slots
                .iter()
                .position(|s| s.output_index == Some(idx))
        {
            if self.tool_slots[pos].item_id.is_none() {
                self.tool_slots[pos].item_id = item_id.filter(|s| !s.is_empty()).map(str::to_owned);
            }
            return pos;
        }
        self.tool_slots.push(StreamToolSlot {
            output_index,
            item_id: item_id.filter(|s| !s.is_empty()).map(str::to_owned),
            ..Default::default()
        });
        self.tool_slots.len() - 1
    }

    fn maybe_start_tool_slot(&mut self, pos: usize) {
        let slot = &mut self.tool_slots[pos];
        if !slot.started
            && let (Some(id), Some(name)) = (slot.call_id.clone(), slot.name.clone())
            && !id.is_empty()
            && !name.is_empty()
        {
            slot.started = true;
            self.pending_deltas.push(AiDelta::ToolCallStart {
                index: pos,
                id,
                name,
            });
        }
    }

    fn on_function_call_item(&mut self, output_index: Option<u64>, item: &Value, done: bool) {
        let item_id = item.get("id").and_then(Value::as_str);
        let pos = self.ensure_tool_slot(output_index, item_id);
        if let Some(call_id) = item
            .get("call_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            self.tool_slots[pos].call_id = Some(call_id.to_owned());
        }
        if let Some(name) = item
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            self.tool_slots[pos].name = Some(name.to_owned());
        }
        self.maybe_start_tool_slot(pos);

        if let Some(args) = item
            .get("arguments")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            if self.tool_slots[pos].accumulated_args.is_empty() {
                self.tool_slots[pos].accumulated_args = args.to_owned();
            }
            if !self.tool_slots[pos].has_args && self.tool_slots[pos].started {
                self.tool_slots[pos].has_args = true;
                self.pending_deltas.push(AiDelta::ToolCallDelta {
                    index: pos,
                    arguments: args.to_owned(),
                });
            }
        }
        if done && self.tool_slots[pos].started && !self.tool_slots[pos].stopped {
            self.tool_slots[pos].stopped = true;
            self.pending_deltas
                .push(AiDelta::ToolCallStop { index: pos });
        }
    }

    fn record_done_item(&mut self, output_index: Option<u64>, mut item: Value) {
        if item.get("type").and_then(Value::as_str) == Some("function_call") {
            let item_id = item.get("id").and_then(Value::as_str);
            let args_empty = item
                .get("arguments")
                .and_then(Value::as_str)
                .unwrap_or("")
                .is_empty();
            if args_empty {
                let slot = item_id
                    .and_then(|id| {
                        self.tool_slots
                            .iter()
                            .find(|s| s.item_id.as_deref() == Some(id))
                    })
                    .or_else(|| {
                        output_index.and_then(|idx| {
                            self.tool_slots.iter().find(|s| s.output_index == Some(idx))
                        })
                    });
                if let Some(slot) = slot.filter(|s| !s.accumulated_args.is_empty())
                    && let Some(obj) = item.as_object_mut()
                {
                    obj.insert(
                        "arguments".to_string(),
                        Value::String(slot.accumulated_args.clone()),
                    );
                }
            }
        }
        let key = match output_index {
            Some(idx) => {
                self.next_fallback_item_index = self.next_fallback_item_index.max(idx + 1);
                idx
            }
            None => {
                let idx = self.next_fallback_item_index;
                self.next_fallback_item_index += 1;
                idx
            }
        };
        self.done_items.insert(key, item);
    }

    /// Adds what was streamed but no item holds.  `completed` is false for a
    /// reply that was cut off: a call without its own finished item may then
    /// lack arguments, and running it would act on something the model never
    /// asked for.
    fn add_streamed_answer(&self, items: &mut Vec<Value>, completed: bool) {
        if items.is_empty() && !self.emitted_thought.is_empty() {
            items.push(serde_json::json!({
                "type": "reasoning",
                "summary": [{
                    "type": "summary_text",
                    "text": self.emitted_thought,
                }],
            }));
        }
        let held: String = items.iter().map(message_text).collect();
        if let Some(rest) = self.emitted_text.strip_prefix(&held)
            && !rest.is_empty()
        {
            items.push(serde_json::json!({
                "type": "message",
                "role": "assistant",
                "content": [{
                    "type": "output_text",
                    "text": rest,
                }],
            }));
        }
        if !completed {
            return;
        }
        for slot in &self.tool_slots {
            let (Some(call_id), Some(name)) = (slot.call_id.as_deref(), slot.name.as_deref())
            else {
                continue;
            };
            let arguments = match slot.accumulated_args.as_str() {
                "" if !slot.args_done => continue,
                "" => "{}",
                args => args,
            };
            let call = serde_json::json!({
                "type": "function_call",
                "call_id": call_id,
                "name": name,
                "arguments": arguments,
            });
            if !accounts_for(items, &call) {
                items.push(call);
            }
        }
    }

    /// Completes the `output` of a terminal event, which may be missing or
    /// hold only some of the items the stream delivered.  Both lists keep the
    /// order of the reply, so the longer one is the base and the other adds
    /// what it lacks.  Text and calls known only from deltas are used when the
    /// terminal event itself names no answer.
    fn complete_terminal_output(&self, response: &mut Value, completed: bool) {
        let Some(fields) = response.as_object_mut() else {
            return;
        };
        let mut listed = match fields.get_mut("output").map(Value::take) {
            Some(Value::Array(items)) => items,
            None | Some(Value::Null) => Vec::new(),
            Some(malformed) => {
                // Left for the decoder to report.
                fields.insert("output".to_string(), malformed);
                return;
            }
        };
        listed.retain(|item| !is_cut_off_call(item));
        let names_answer = listed
            .iter()
            .any(|item| matches!(item_type(item), Some("message" | "function_call")));

        let done: Vec<Value> = self.done_items.values().cloned().collect();
        let (mut items, others) = if listed.len() >= done.len() {
            (listed, done)
        } else {
            (done, listed)
        };
        for item in others {
            if !accounts_for(&items, &item) {
                items.push(item);
            }
        }
        if !names_answer {
            self.add_streamed_answer(&mut items, completed);
        }
        fields.insert("output".to_string(), Value::Array(items));
    }

    fn reconcile_terminal_deltas(&mut self, response: &Value) {
        let Ok(parsed) = serde_json::from_value::<ResponsesResponse>(response.clone()) else {
            return;
        };
        if parsed.status.as_deref() == Some("failed") || parsed.error.is_some() {
            return;
        }
        let Ok(mut walk) = walk_output(parsed.output) else {
            return;
        };

        if !walk.summaries.is_empty() {
            let full_thought = walk.summaries.join("\n");
            if !self.emitted_any_thought && !full_thought.is_empty() {
                self.emitted_any_thought = true;
                self.emitted_thought = full_thought.clone();
                self.pending_deltas
                    .push(AiDelta::Thought { text: full_thought });
            } else if full_thought.len() > self.emitted_thought.len()
                && full_thought.starts_with(&self.emitted_thought)
            {
                let suffix = full_thought[self.emitted_thought.len()..].to_owned();
                self.emitted_thought = full_thought;
                self.pending_deltas.push(AiDelta::Thought { text: suffix });
            }
        }

        if let Ok(Some(signature)) = take_signature(&mut walk.turn_reasoning)
            && !signature.is_empty()
        {
            self.pending_deltas
                .push(AiDelta::ThoughtSignature { signature });
        }

        if !walk.texts.is_empty() {
            let full_text = walk.texts.concat();
            if !self.emitted_any_text && !full_text.is_empty() {
                self.emitted_any_text = true;
                self.emitted_text = full_text.clone();
                self.pending_deltas.push(AiDelta::Text { text: full_text });
            } else if full_text.len() > self.emitted_text.len()
                && full_text.starts_with(&self.emitted_text)
            {
                let suffix = full_text[self.emitted_text.len()..].to_owned();
                self.emitted_text = full_text;
                self.pending_deltas.push(AiDelta::Text { text: suffix });
            }
        }

        for call in walk.tool_calls {
            if let Some(pos) = self
                .tool_slots
                .iter()
                .position(|s| s.call_id.as_deref() == Some(call.id.as_str()))
            {
                if self.tool_slots[pos].name.is_none() {
                    self.tool_slots[pos].name = Some(call.function_name);
                }
                self.maybe_start_tool_slot(pos);
                if !self.tool_slots[pos].has_args {
                    self.tool_slots[pos].has_args = true;
                    self.pending_deltas.push(AiDelta::ToolCallDelta {
                        index: pos,
                        arguments: call.arguments.to_string(),
                    });
                }
                if !self.tool_slots[pos].stopped {
                    self.tool_slots[pos].stopped = true;
                    self.pending_deltas
                        .push(AiDelta::ToolCallStop { index: pos });
                }
            } else {
                let pos = self.tool_slots.len();
                self.tool_slots.push(StreamToolSlot {
                    output_index: None,
                    item_id: None,
                    call_id: Some(call.id.clone()),
                    name: Some(call.function_name.clone()),
                    accumulated_args: call.arguments.to_string(),
                    args_done: true,
                    started: true,
                    has_args: true,
                    stopped: true,
                });
                self.pending_deltas.push(AiDelta::ToolCallStart {
                    index: pos,
                    id: call.id,
                    name: call.function_name,
                });
                self.pending_deltas.push(AiDelta::ToolCallDelta {
                    index: pos,
                    arguments: call.arguments.to_string(),
                });
                self.pending_deltas
                    .push(AiDelta::ToolCallStop { index: pos });
            }
        }
    }
}

impl StreamAssembler for ResponsesStream {
    fn terminal_event(&self) -> &'static str {
        "response.completed"
    }

    fn on_event(&mut self, event: SseEvent) -> Result<Flow, OpenAiCompatError> {
        if event.data == "[DONE]" {
            return Err(stream_protocol_error(
                "stream sent [DONE] before a finished response",
            ));
        }
        let mut data = event_json(&event)?;
        let kind = data
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let kind = kind.as_str();
        if TERMINAL_EVENTS.contains(&kind) {
            let mut response = data
                .get_mut("response")
                .map(Value::take)
                .filter(Value::is_object)
                .ok_or_else(|| {
                    stream_protocol_error(format_args!("{kind} event carries no response object"))
                })?;
            if kind != "response.failed" {
                self.complete_terminal_output(&mut response, kind == "response.completed");
            }
            self.reconcile_terminal_deltas(&response);
            self.document = Some(response);
            return Ok(Flow::Done);
        }
        if kind == "error" {
            // The documented event keeps code and message at the top level;
            // accept them nested under "error" as an error body has them.
            // A null code falls back to the nested error's type, which is
            // where a server failure says "server_error".
            let source = match data.get("error") {
                Some(nested) if nested.is_object() => nested,
                _ => &data,
            };
            let nested_type = data.get("error").and_then(|error| error.get("type"));
            let code = source
                .get("code")
                .filter(|code| code.is_string())
                .or(nested_type.filter(|kind| kind.is_string()))
                .cloned()
                .unwrap_or(Value::Null);
            self.document = Some(serde_json::json!({
                "status": "failed",
                "error": {
                    "code": code,
                    "message": source.get("message").cloned().unwrap_or(Value::Null),
                    "plan_type": source.get("plan_type").cloned().unwrap_or(Value::Null),
                    "resets_at": source.get("resets_at").cloned().unwrap_or(Value::Null),
                    "limit_window_minutes": source
                        .get("limit_window_minutes")
                        .cloned()
                        .unwrap_or(Value::Null),
                },
            }));
            return Ok(Flow::Done);
        }

        match kind {
            "response.reasoning_summary_part.added" => {
                if self.emitted_any_thought && !self.emitted_thought.ends_with('\n') {
                    self.emitted_thought.push('\n');
                    self.pending_deltas.push(AiDelta::Thought {
                        text: "\n".to_string(),
                    });
                }
            }
            "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
                if let Some(delta) = data
                    .get("delta")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    self.emitted_any_thought = true;
                    self.emitted_thought.push_str(delta);
                    self.pending_deltas.push(AiDelta::Thought {
                        text: delta.to_owned(),
                    });
                }
            }
            "response.output_text.delta" => {
                if let Some(delta) = data
                    .get("delta")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    self.emitted_any_text = true;
                    self.emitted_text.push_str(delta);
                    self.pending_deltas.push(AiDelta::Text {
                        text: delta.to_owned(),
                    });
                }
            }
            "response.output_item.added" | "response.output_item.done" => {
                let output_index = data.get("output_index").and_then(Value::as_u64);
                if let Some(item) = data.get("item") {
                    let done = kind == "response.output_item.done" && !is_cut_off_call(item);
                    if item_type(item) == Some("function_call") {
                        self.on_function_call_item(output_index, item, done);
                    }
                    if done && item.is_object() {
                        self.record_done_item(output_index, item.clone());
                    }
                }
            }
            "response.function_call_arguments.delta" => {
                let output_index = data.get("output_index").and_then(Value::as_u64);
                let item_id = data.get("item_id").and_then(Value::as_str);
                if let Some(delta) = data
                    .get("delta")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    let pos = self.ensure_tool_slot(output_index, item_id);
                    self.tool_slots[pos].accumulated_args.push_str(delta);
                    if self.tool_slots[pos].started {
                        self.tool_slots[pos].has_args = true;
                        self.pending_deltas.push(AiDelta::ToolCallDelta {
                            index: pos,
                            arguments: delta.to_owned(),
                        });
                    }
                }
            }
            "response.function_call_arguments.done" => {
                let output_index = data.get("output_index").and_then(Value::as_u64);
                let item_id = data.get("item_id").and_then(Value::as_str);
                let pos = self.ensure_tool_slot(output_index, item_id);
                // The call itself ends with its item, which also says whether
                // the reply was cut off in it.
                self.tool_slots[pos].args_done = true;
                if let Some(args) = data
                    .get("arguments")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    if self.tool_slots[pos].accumulated_args.is_empty() {
                        self.tool_slots[pos].accumulated_args = args.to_owned();
                    }
                    if !self.tool_slots[pos].has_args && self.tool_slots[pos].started {
                        self.tool_slots[pos].has_args = true;
                        self.pending_deltas.push(AiDelta::ToolCallDelta {
                            index: pos,
                            arguments: args.to_owned(),
                        });
                    }
                }
            }
            _ => {}
        }

        Ok(Flow::Continue)
    }

    fn into_document(self: Box<Self>) -> Value {
        self.document.unwrap_or(Value::Null)
    }

    fn take_deltas(&mut self) -> Vec<AiDelta> {
        std::mem::take(&mut self.pending_deltas)
    }
}

/// Rebuilds the reasoning items an earlier turn returned.
///
/// A signature written by another provider does not parse as items, and an
/// item that lost its blob cannot be replayed once the turn it belongs to
/// is gone from the endpoint.  Both drop out here: sending them earns a
/// 400, while sending none costs the model its chain and nothing else.
fn replayed_reasoning(signature: &str, codex_mode: bool) -> Vec<ResponsesItem> {
    let items: Vec<ResponsesItem> = match serde_json::from_str(signature) {
        Ok(items) => items,
        Err(e) => {
            tracing::warn!("Dropping a thought signature this endpoint cannot read: {e}");
            return Vec::new();
        }
    };

    items
        .into_iter()
        .filter_map(|item| match item {
            ResponsesItem::Reasoning(mut reasoning) if reasoning.encrypted_content.is_some() => {
                if codex_mode {
                    reasoning.id = None;
                }
                Some(ResponsesItem::Reasoning(reasoning))
            }
            _ => None,
        })
        .collect()
}

/// Packs the reasoning items an output item came out of into that item's
/// thought signature, leaving nothing behind: the next item in the reply
/// gets only the reasoning that followed this one.
fn take_signature(reasoning: &mut Vec<ResponsesItem>) -> Result<Option<String>> {
    if reasoning.is_empty() {
        return Ok(None);
    }
    Ok(Some(serde_json::to_string(&std::mem::take(reasoning))?))
}

fn input_message(role: &str, content: Option<String>, codex_mode: bool) -> ResponsesItem {
    let text = content.unwrap_or_default();
    let content = if codex_mode {
        let part_type = if role == "assistant" {
            "output_text"
        } else {
            "input_text"
        };
        ResponsesContent::Parts(vec![ResponsesContentPart {
            part_type: part_type.to_string(),
            text,
            refusal: None,
            image_url: None,
        }])
    } else {
        ResponsesContent::Text(text)
    };
    ResponsesItem::Message(ResponsesMessage {
        role: role.to_string(),
        content,
    })
}

fn build_user_content(
    content: Option<String>,
    images: Vec<AiImage>,
    codex_mode: bool,
) -> ResponsesContent {
    if images.is_empty() && !codex_mode {
        return ResponsesContent::Text(content.unwrap_or_default());
    }
    let mut parts = Vec::new();
    if let Some(text) = content {
        if !text.is_empty() || images.is_empty() {
            parts.push(ResponsesContentPart {
                part_type: "input_text".to_string(),
                text,
                refusal: None,
                image_url: None,
            });
        }
    } else if images.is_empty() {
        parts.push(ResponsesContentPart {
            part_type: "input_text".to_string(),
            text: String::new(),
            refusal: None,
            image_url: None,
        });
    }
    for img in images {
        parts.push(ResponsesContentPart {
            part_type: "input_image".to_string(),
            text: String::new(),
            refusal: None,
            image_url: Some(format!("data:{};base64,{}", img.media_type, img.data)),
        });
    }
    ResponsesContent::Parts(parts)
}

/// An assistant turn becomes several input items: the text it produced,
/// preceded by the reasoning that led to it, then each call it made,
/// preceded by the reasoning that led to that call.
///
/// The pairing is the point.  The endpoint reads a reasoning item as
/// belonging to the item that follows it and rejects the request when that
/// is not the item it produced, so a turn that thought between two calls
/// cannot have its reasoning collected into one block up front.  Reasoning
/// with nothing to follow it is dropped for the same reason: the message
/// signature goes back only alongside a message, and a turn that produced
/// neither text nor calls sends nothing at all.
fn push_assistant_turn(
    input: &mut Vec<ResponsesItem>,
    content: Option<String>,
    thought_signature: Option<String>,
    tool_calls: Option<Vec<ToolCall>>,
    codex_mode: bool,
) {
    let content = content.filter(|text| !text.is_empty());
    let tool_calls = tool_calls.unwrap_or_default();
    if content.is_none() && tool_calls.is_empty() {
        return;
    }

    if content.is_some() {
        if let Some(signature) = thought_signature {
            input.extend(replayed_reasoning(&signature, codex_mode));
        }
        input.push(input_message("assistant", content, codex_mode));
    }
    for call in tool_calls {
        if let Some(signature) = call.thought_signature {
            input.extend(replayed_reasoning(&signature, codex_mode));
        }
        input.push(ResponsesItem::FunctionCall(ResponsesFunctionCall {
            call_id: call.id,
            name: call.function_name,
            arguments: serde_json::to_string(&call.arguments).unwrap_or_default(),
        }));
    }
}

/// The input items a conversation becomes, in order.
fn translate_input(messages: Vec<AiMessage>, codex_mode: bool) -> Vec<ResponsesItem> {
    let mut input = Vec::new();
    let system_role = if codex_mode { "developer" } else { "system" };

    for msg in messages {
        match msg.role {
            AiRole::System => input.push(input_message(system_role, msg.content, codex_mode)),
            AiRole::User => input.push(ResponsesItem::Message(ResponsesMessage {
                role: "user".to_string(),
                content: build_user_content(msg.content, msg.images, codex_mode),
            })),
            AiRole::Assistant => push_assistant_turn(
                &mut input,
                msg.content,
                msg.thought_signature,
                msg.tool_calls,
                codex_mode,
            ),
            AiRole::Tool => {
                let output = if msg.images.is_empty() {
                    Value::String(msg.content.unwrap_or_default())
                } else {
                    let mut parts = Vec::new();
                    if let Some(text) = msg.content
                        && !text.is_empty()
                    {
                        parts.push(serde_json::json!({
                            "type": "input_text",
                            "text": text,
                        }));
                    }
                    for img in msg.images {
                        parts.push(serde_json::json!({
                            "type": "input_image",
                            "image_url": format!("data:{};base64,{}", img.media_type, img.data),
                        }));
                    }
                    Value::Array(parts)
                };
                input.push(ResponsesItem::FunctionCallOutput(
                    ResponsesFunctionCallOutput {
                        call_id: msg.tool_call_id.unwrap_or_default(),
                        output,
                    },
                ));
            }
        }
    }

    input
}

/// The function tools on offer, or none when the list is empty.
fn translate_tools(tools: Option<Vec<AiTool>>) -> Option<Vec<ResponsesTool>> {
    tools.filter(|t| !t.is_empty()).map(|t| {
        t.into_iter()
            .map(|tool| ResponsesTool {
                tool_type: "function".to_string(),
                name: tool.name,
                description: tool.description,
                parameters: tool.parameters,
            })
            .collect()
    })
}

#[cfg(test)]
fn translate_ai_request(request: AiRequest, max_tokens: u32) -> Result<ResponsesRequest> {
    translate_ai_request_with_mode(request, (max_tokens > 0).then_some(max_tokens), false)
}

fn translate_ai_request_with_mode(
    request: AiRequest,
    max_tokens: Option<u32>,
    codex_mode: bool,
) -> Result<ResponsesRequest> {
    let instructions = if codex_mode {
        Some(
            request
                .system
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| DEFAULT_CODEX_INSTRUCTIONS.to_string()),
        )
    } else {
        request.system
    };
    let mut input = translate_input(request.messages, codex_mode);
    let tools = translate_tools(request.tools);
    let (tool_choice, parallel_tool_calls) = if codex_mode && tools.is_some() {
        (Some("auto".to_string()), Some(true))
    } else {
        (None, None)
    };

    let text = request.response_format.map(|rf| match rf {
        AiResponseFormat::Json { .. } => serde_json::json!({"format": {"type": "json_object"}}),
        AiResponseFormat::Text => serde_json::json!({"format": {"type": "text"}}),
    });

    // The endpoint requires the word "json" among the input items when the
    // reply is constrained to a JSON object, and scans nothing else: a
    // marker in the instructions field draws "Response input messages must
    // contain the word 'json'" instead.  Append rather than prepend so the
    // cached prompt prefix survives.
    if text
        .as_ref()
        .is_some_and(|t| t["format"]["type"] == "json_object")
        && !mentions_json(&input)
    {
        let marker_role = if codex_mode { "developer" } else { "system" };
        input.push(input_message(
            marker_role,
            Some("Respond in JSON format.".to_string()),
            codex_mode,
        ));
    }

    let prompt_cache_key = codex_mode
        .then(|| request.conversation_id.map(|id| id.to_string()))
        .flatten();

    Ok(ResponsesRequest {
        // Set by the caller, which holds the configured model.
        model: String::new(),
        instructions,
        input,
        tools,
        tool_choice,
        parallel_tool_calls,
        temperature: if codex_mode {
            None
        } else {
            request.temperature
        },
        // Set by the caller, which holds the configured level.
        reasoning: None,
        max_output_tokens: if codex_mode { None } else { max_tokens },
        text,
        store: false,
        include: vec![INCLUDE_ENCRYPTED_REASONING.to_string()],
        // Set by the caller, which holds the configured tier.
        service_tier: None,
        prompt_cache_key,
    })
}

/// Whether the input items already ask for JSON.
///
/// The instructions field is not consulted: the endpoint does not scan it
/// when it validates a json_object request, so a mention there does not
/// spare the caller the marker.
fn mentions_json(input: &[ResponsesItem]) -> bool {
    input.iter().any(|item| match item {
        ResponsesItem::Message(message) => message.content.texts().any(says_json),
        _ => false,
    })
}

/// Whether `text` contains "json" in any case.  The input holds the patch
/// and the whole transcript so far, so the search borrows it rather than
/// lowercasing a copy of it on every request.
fn says_json(text: &str) -> bool {
    text.as_bytes()
        .windows(4)
        .any(|window| window.eq_ignore_ascii_case(b"json"))
}

/// The failure an endpoint reports inside a 200 reply, as an error of the
/// kind the equivalent HTTP status would have produced.
///
/// The reply carries no output in this case, so without this the caller
/// bails on the empty array instead, and an anyhow error the classifier
/// cannot downcast is fatal by default.  That ends the review for a
/// server-side failure that a 5xx saying the same thing would have
/// retried, and drops the endpoint's own account of it on the way.
fn response_failure(status: Option<&str>, error: Option<ResponsesError>) -> Option<anyhow::Error> {
    if status != Some("failed") && error.is_none() {
        return None;
    }

    let error = error.unwrap_or_default();
    let code = error.code.unwrap_or_else(|| "no code".to_string());
    let message = error.message.unwrap_or_else(|| "no message".to_string());
    let reported = format!("{}: {}", code, message);
    tracing::warn!(
        "{}OpenAI response failed: {}",
        crate::ai::get_log_prefix(),
        reported
    );

    // server_error is this reply's 5xx, so it retries on the same terms:
    // no delay of its own, leaving the pace to the caller's backoff.
    // rate_limit_exceeded is its 429, which a stream can only report this
    // way once its 200 has gone out; it waits as long as a 429 without a
    // Retry-After does. usage_limit_reached carries subscription window reset
    // metadata. Any other code names something the request did, which another
    // attempt repeats.
    Some(match code.as_str() {
        "server_error" => {
            OpenAiCompatError::TransientError(Duration::from_secs(0), reported).into()
        }
        "rate_limit_exceeded" => {
            OpenAiCompatError::RateLimitExceeded(Duration::from_secs(60)).into()
        }
        "usage_limit_reached"
        | "workspace_owner_usage_limit_reached"
        | "workspace_member_usage_limit_reached" => OpenAiCompatError::from_usage_limit_fields(
            error.plan_type,
            error.resets_at,
            None,
            error.limit_window_minutes,
            Some(&message),
            None,
            chrono::Utc::now().timestamp(),
        )
        .into(),
        "insufficient_quota" | "usage_not_included" | "spend_limit_reached" => {
            OpenAiCompatError::QuotaExhausted(reported).into()
        }
        _ => OpenAiCompatError::ResponseFailed(reported).into(),
    })
}

fn translate_ai_response(resp: ResponsesResponse) -> Result<AiResponse> {
    if let Some(failure) = response_failure(resp.status.as_deref(), resp.error) {
        return Err(failure);
    }

    let truncated = resp.status.as_deref() == Some("incomplete");
    if truncated {
        tracing::warn!(
            "{}OpenAI response truncated: {}",
            crate::ai::get_log_prefix(),
            resp.incomplete_details
                .and_then(|d| d.reason)
                .unwrap_or_else(|| "reason unreported".to_string())
        );
    }

    let output = walk_output(resp.output)?;

    if output.texts.is_empty() && output.tool_calls.is_empty() && !truncated {
        anyhow::bail!("No message or tool call in response");
    }

    // The blob is the whole continuity across a tool call, since no history
    // is kept at the endpoint.  It travels as the assistant message's
    // thought signature, the way a Gemini one does, and comes back through
    // push_assistant_turn on the next request.  This one holds the
    // reasoning that led to the message; the reasoning that led to a call
    // rides on that call.  Anything left pending here produced nothing at
    // all, and the endpoint rejects an item with no following item, so it
    // goes no further.
    let mut turn_reasoning = output.turn_reasoning;
    let thought_signature = take_signature(&mut turn_reasoning)?;

    Ok(AiResponse {
        content: if output.texts.is_empty() {
            None
        } else {
            Some(output.texts.concat())
        },
        thought: if output.summaries.is_empty() {
            None
        } else {
            Some(output.summaries.join("\n"))
        },
        thought_signature,
        tool_calls: if output.tool_calls.is_empty() {
            None
        } else {
            Some(output.tool_calls)
        },
        usage: Some(translate_usage(resp.usage)),
        truncated,
    })
}

/// What one walk over a reply's output items yields.
struct OutputWalk {
    texts: Vec<String>,
    summaries: Vec<String>,
    tool_calls: Vec<ToolCall>,
    /// The reasoning items that led to the message, for the caller to
    /// turn into the turn's thought signature.
    turn_reasoning: Vec<ResponsesItem>,
}

/// Walks the output items, pairing each reasoning item with the message or
/// call that follows it.
fn walk_output(items: Vec<ResponsesItem>) -> Result<OutputWalk> {
    let mut texts = Vec::new();
    let mut summaries = Vec::new();
    // The reasoning items seen since the last item that could have come
    // out of them.  A turn that thinks between calls produces several, and
    // each one belongs to the single item that follows it, so they are
    // filed there rather than on the turn as a whole.
    let mut pending = Vec::new();
    let mut turn_reasoning = Vec::new();
    let mut tool_calls = Vec::new();

    for item in items {
        match item {
            ResponsesItem::Message(message) => {
                // A refusal part carries no text, so the message would
                // otherwise read as an empty reply and cost a retry that
                // never learns why.
                if let Some(refusal) = message.content.refusal() {
                    anyhow::bail!("OpenAI refused the request: {}", refusal);
                }
                texts.push(message.content.text());
                turn_reasoning.append(&mut pending);
            }
            ResponsesItem::FunctionCall(call) => tool_calls.push(ToolCall {
                id: call.call_id,
                function_name: call.name,
                arguments: serde_json::from_str(&call.arguments).unwrap_or(Value::Null),
                thought_signature: take_signature(&mut pending)?,
            }),
            ResponsesItem::Reasoning(item) => {
                summaries.extend(
                    item.summary
                        .iter()
                        .filter_map(|part| part["text"].as_str().map(str::to_string)),
                );
                pending.push(ResponsesItem::Reasoning(item));
            }
            _ => {}
        }
    }

    Ok(OutputWalk {
        texts,
        summaries,
        tool_calls,
        turn_reasoning,
    })
}

/// input_tokens already counts the cached prefix, so cached_tokens is a
/// breakdown of it rather than an addend.  A larger count means the
/// endpoint reports the prefix alongside the prompt instead, which
/// offers no usable breakdown, so it is dropped.
fn translate_usage(usage: ResponsesUsage) -> AiUsage {
    let cached = usage
        .input_tokens_details
        .and_then(|d| d.cached_tokens)
        .filter(|&c| c <= usage.input_tokens)
        .unwrap_or(0);

    AiUsage {
        prompt_tokens: usage.input_tokens as usize,
        completion_tokens: usage.output_tokens as usize,
        total_tokens: usage.total_tokens as usize,
        cached_tokens: if cached > 0 {
            Some(cached as usize)
        } else {
            None
        },
    }
}

#[async_trait]
impl AiProvider for OpenAiResponsesClient {
    async fn generate_content(&self, request: AiRequest) -> Result<AiResponse> {
        tracing::debug!("Sending OpenAI responses request...");

        let responses_req = self.build_request(request)?;

        let mut body = serde_json::to_value(&responses_req)?;
        let resp = self.post_request(&mut body).await?;
        translate_ai_response(resp)
    }

    async fn generate_content_stream(
        &self,
        request: AiRequest,
        on_delta: DeltaSink<'_>,
    ) -> Result<(AiResponse, Delivery)> {
        tracing::debug!("Sending streamed OpenAI responses request...");

        let responses_req = self.build_request(request)?;
        let mut body = serde_json::to_value(&responses_req)?;
        let (resp, streamed) = self
            .post_request_with(&mut body, true, Some(on_delta))
            .await?;
        let response = translate_ai_response(resp)?;
        let delivery = if streamed {
            Delivery::Streamed
        } else {
            for delta in deltas_of(&response) {
                on_delta(delta);
            }
            Delivery::Whole
        };
        Ok((response, delivery))
    }

    fn get_capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities {
            model_name: self.model.clone(),
            context_window_size: self.context_window_size,
        }
    }

    fn cache_identity(&self) -> String {
        // Same knobs as the chat transport, plus the endpoint itself.  One
        // model answers differently over the two, and reaches gpt-5.4 over
        // only one of them, so their entries must not collide.
        let max_tokens = (!self.is_codex_mode())
            .then_some(self.max_tokens)
            .flatten()
            .map(|n| n.to_string());
        crate::ai::cache_identity_with(
            &self.model,
            &[
                ("max_tokens", max_tokens.as_deref()),
                ("base_url", Some(self.base_url.as_str())),
                ("api", Some("responses")),
                ("effort", self.effort.as_deref()),
                ("auth", self.oauth.as_ref().map(|_| "oauth")),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::{AiMessage, AiTool};
    use serde_json::json;

    /// Replies recorded against the live API.  The first two are whole
    /// captures; the other two recombine their output items to reach the
    /// shapes a tool stage produces.
    const MESSAGE: &str = include_str!("testdata/responses_message.json");
    const REASONING_MESSAGE: &str = include_str!("testdata/responses_reasoning_message.json");
    const FUNCTION_CALL: &str = include_str!("testdata/responses_function_call.json");
    const REASONING_FUNCTION_CALL: &str =
        include_str!("testdata/responses_reasoning_function_call.json");

    fn parse(fixture: &str) -> ResponsesResponse {
        serde_json::from_str(fixture).expect("a recorded reply parses")
    }

    fn user_message(text: &str) -> AiMessage {
        AiMessage {
            role: AiRole::User,
            content: Some(text.to_string()),
            thought: None,
            thought_signature: None,
            tool_calls: None,
            tool_call_id: None,
            images: Vec::new(),
        }
    }

    fn sample_request() -> AiRequest {
        AiRequest {
            system: None,
            messages: vec![user_message("hi")],
            tools: None,
            temperature: None,
            response_format: None,
            reasoning_effort: None,
            context_tag: None,
            conversation_id: None,
        }
    }

    fn test_client(base_url: &str, model: &str, effort: Option<&str>) -> OpenAiResponsesClient {
        OpenAiResponsesClient::new(
            base_url.to_string(),
            model.to_string(),
            400_000,
            65536,
            60,
            effort.map(str::to_string),
            None,
        )
        .unwrap()
    }

    #[test]
    fn test_normalize_base_url_appends_responses() {
        assert_eq!(
            test_client("https://api.openai.com/v1", "gpt-5.4", None).base_url,
            "https://api.openai.com/v1/responses"
        );
        assert_eq!(
            test_client(&OpenAiResponsesClient::default_base_url(), "gpt-5.4", None).base_url,
            "https://api.openai.com/v1/responses"
        );
        // A chat endpoint is not this transport's, and saying so at
        // construction beats a 404 on every request.
        assert!(
            OpenAiResponsesClient::new(
                "https://api.openai.com/v1/chat/completions".to_string(),
                "gpt-5.4".to_string(),
                400_000,
                65536,
                60,
                None,
                None,
            )
            .is_err()
        );
    }

    #[test]
    fn test_translate_request_system_and_user() -> Result<()> {
        let mut request = sample_request();
        request.system = Some("You are helpful.".to_string());

        let req = translate_ai_request(request, 4096)?;

        // The system prompt is not a message here.
        assert_eq!(req.instructions.as_deref(), Some("You are helpful."));
        assert_eq!(req.input.len(), 1);
        let json = serde_json::to_value(&req)?;
        assert_eq!(json["input"][0]["type"], "message");
        assert_eq!(json["input"][0]["role"], "user");
        assert_eq!(json["input"][0]["content"], "hi");
        assert_eq!(json["max_output_tokens"], 4096);
        assert_eq!(json["store"], false);
        assert_eq!(json["include"][0], "reasoning.encrypted_content");
        assert!(json.get("reasoning").is_none());
        assert!(json.get("service_tier").is_none());

        Ok(())
    }

    #[test]
    fn test_translate_request_tools_are_flat() -> Result<()> {
        let mut request = sample_request();
        request.tools = Some(vec![AiTool {
            name: "my_tool".to_string(),
            description: "Does something.".to_string(),
            parameters: json!({"type": "object"}),
        }]);

        let json = serde_json::to_value(translate_ai_request(request, 4096)?)?;

        // Chat nests all three under "function"; this endpoint does not.
        assert_eq!(json["tools"][0]["type"], "function");
        assert_eq!(json["tools"][0]["name"], "my_tool");
        assert_eq!(json["tools"][0]["description"], "Does something.");
        assert_eq!(json["tools"][0]["parameters"]["type"], "object");
        assert!(json["tools"][0].get("function").is_none());

        Ok(())
    }

    #[test]
    fn test_translate_request_empty_tools() -> Result<()> {
        let mut request = sample_request();
        request.tools = Some(vec![]);

        assert!(translate_ai_request(request, 4096)?.tools.is_none());

        Ok(())
    }

    #[test]
    fn test_translate_request_json_format() -> Result<()> {
        let mut request = sample_request();
        request.response_format = Some(AiResponseFormat::Json { schema: None });

        let req = translate_ai_request(request, 4096)?;

        assert_eq!(req.text, Some(json!({"format": {"type": "json_object"}})));
        // The marker goes among the input items.  The endpoint rejects a
        // json_object request carrying it only in the instructions.
        assert!(req.instructions.is_none());
        assert_eq!(req.input.len(), 2);
        assert!(mentions_json(&req.input));

        // Input that already says it is left alone.
        let mut request = sample_request();
        request.messages = vec![user_message("Answer in JSON.")];
        request.response_format = Some(AiResponseFormat::Json { schema: None });
        let req = translate_ai_request(request, 4096)?;
        assert_eq!(req.input.len(), 1);

        // A mention in the system prompt does not spare the marker.
        let mut request = sample_request();
        request.system = Some("Answer in JSON.".to_string());
        request.response_format = Some(AiResponseFormat::Json { schema: None });
        let req = translate_ai_request(request, 4096)?;
        assert_eq!(req.instructions.as_deref(), Some("Answer in JSON."));
        assert_eq!(req.input.len(), 2);

        Ok(())
    }

    #[test]
    fn test_translate_request_tool_result_keys_on_call_id() -> Result<()> {
        let request = AiRequest {
            messages: vec![
                user_message("read it"),
                AiMessage {
                    role: AiRole::Assistant,
                    content: None,
                    thought: None,
                    thought_signature: None,
                    tool_calls: Some(vec![ToolCall {
                        id: "call_abc".to_string(),
                        function_name: "read_file".to_string(),
                        arguments: json!({"path": "/etc/hostname"}),
                        thought_signature: None,
                    }]),
                    tool_call_id: None,
                    images: Vec::new(),
                },
                AiMessage {
                    role: AiRole::Tool,
                    content: Some(r#"{"ok":true}"#.to_string()),
                    thought: None,
                    thought_signature: None,
                    tool_calls: None,
                    tool_call_id: Some("call_abc".to_string()),
                    images: Vec::new(),
                },
            ],
            ..sample_request()
        };

        let json = serde_json::to_value(translate_ai_request(request, 4096)?)?;

        assert_eq!(json["input"][1]["type"], "function_call");
        assert_eq!(json["input"][1]["call_id"], "call_abc");
        assert_eq!(json["input"][1]["name"], "read_file");
        assert_eq!(json["input"][1]["arguments"], r#"{"path":"/etc/hostname"}"#);
        // The result is an item of its own, not a message with a role.
        assert_eq!(json["input"][2]["type"], "function_call_output");
        assert_eq!(json["input"][2]["call_id"], "call_abc");
        assert_eq!(json["input"][2]["output"], r#"{"ok":true}"#);

        Ok(())
    }

    /// The reasoning a turn produced has to reach the next request intact,
    /// or the model loses its chain across the tool call.  Nothing errors
    /// when it does not, which is why this goes through both translations.
    #[test]
    fn test_reasoning_round_trips_through_the_thought_signature() -> Result<()> {
        let resp = translate_ai_response(parse(REASONING_FUNCTION_CALL))?;
        // This turn produced a call, so its reasoning travels on the call
        // rather than on the message.
        let signature = resp
            .tool_calls
            .as_ref()
            .and_then(|calls| calls[0].thought_signature.clone())
            .expect("a reasoning item carries a signature");

        let request = AiRequest {
            messages: vec![
                user_message("read it"),
                AiMessage {
                    role: AiRole::Assistant,
                    content: resp.content.clone(),
                    thought: resp.thought.clone(),
                    thought_signature: resp.thought_signature.clone(),
                    tool_calls: resp.tool_calls.clone(),
                    tool_call_id: None,
                    images: Vec::new(),
                },
            ],
            ..sample_request()
        };

        let json = serde_json::to_value(translate_ai_request(request, 4096)?)?;

        assert_eq!(json["input"][1]["type"], "reasoning");
        assert!(
            json["input"][1]["id"]
                .as_str()
                .is_some_and(|id| id.starts_with("rs_"))
        );
        assert!(json["input"][1]["summary"].is_array());
        let blob = json["input"][1]["encrypted_content"]
            .as_str()
            .expect("the blob survives the round trip");
        assert!(signature.contains(blob));
        // The reasoning precedes the call it led to.
        assert_eq!(json["input"][2]["type"], "function_call");

        Ok(())
    }

    /// A model that thinks between calls returns reasoning, a call, more
    /// reasoning, and another call.  Each blob has to go back in front of
    /// the call it produced: collecting them into one block up front earns
    /// "provided without its required following item", which is a 400 and
    /// therefore fatal to the review.
    #[test]
    fn test_reasoning_interleaved_with_calls_keeps_its_pairing() -> Result<()> {
        let mut reply: Value = serde_json::from_str(REASONING_FUNCTION_CALL)?;
        let output = reply["output"].as_array().expect("a recorded output");
        let (first_reasoning, first_call) = (output[0].clone(), output[1].clone());
        let mut second_reasoning = first_reasoning.clone();
        second_reasoning["id"] = json!("rs_second");
        second_reasoning["encrypted_content"] = json!("second_blob");
        let mut second_call = first_call.clone();
        second_call["call_id"] = json!("call_second");
        reply["output"] = json!([first_reasoning, first_call, second_reasoning, second_call]);

        let resp = translate_ai_response(serde_json::from_value(reply)?)?;
        let calls = resp.tool_calls.clone().expect("two calls");
        assert_eq!(calls.len(), 2);

        let request = AiRequest {
            messages: vec![
                user_message("read them"),
                AiMessage {
                    role: AiRole::Assistant,
                    content: resp.content.clone(),
                    thought: resp.thought.clone(),
                    thought_signature: resp.thought_signature.clone(),
                    tool_calls: resp.tool_calls,
                    tool_call_id: None,
                    images: Vec::new(),
                },
            ],
            ..sample_request()
        };

        let json = serde_json::to_value(translate_ai_request(request, 4096)?)?;
        let input = json["input"].as_array().expect("an input array");

        assert_eq!(input.len(), 5);
        assert_eq!(input[1]["type"], "reasoning");
        assert_ne!(input[1]["encrypted_content"], json!("second_blob"));
        assert_eq!(input[2]["type"], "function_call");
        assert_eq!(input[2]["call_id"], calls[0].id);
        assert_eq!(input[3]["type"], "reasoning");
        assert_eq!(input[3]["encrypted_content"], json!("second_blob"));
        assert_eq!(input[4]["type"], "function_call");
        assert_eq!(input[4]["call_id"], "call_second");

        Ok(())
    }

    #[test]
    fn test_reasoning_without_a_blob_is_not_replayed() -> Result<()> {
        let signature = json!([{"type": "reasoning", "id": "rs_1", "summary": []}]).to_string();

        let request = AiRequest {
            messages: vec![AiMessage {
                role: AiRole::Assistant,
                content: Some("done".to_string()),
                thought: None,
                thought_signature: Some(signature),
                tool_calls: None,
                tool_call_id: None,
                images: Vec::new(),
            }],
            ..sample_request()
        };

        let json = serde_json::to_value(translate_ai_request(request, 4096)?)?;

        assert_eq!(json["input"].as_array().map(Vec::len), Some(1));
        assert_eq!(json["input"][0]["type"], "message");

        Ok(())
    }

    /// A signature from another provider reaches this one through a stale
    /// conversation.  It is not items, and the request has to survive it.
    #[test]
    fn test_a_foreign_thought_signature_is_dropped() -> Result<()> {
        let request = AiRequest {
            messages: vec![AiMessage {
                role: AiRole::Assistant,
                content: Some("done".to_string()),
                thought: None,
                thought_signature: Some("ErwDCrkDARFNMg9YVicQUo".to_string()),
                tool_calls: None,
                tool_call_id: None,
                images: Vec::new(),
            }],
            ..sample_request()
        };

        let json = serde_json::to_value(translate_ai_request(request, 4096)?)?;

        assert_eq!(json["input"].as_array().map(Vec::len), Some(1));
        assert_eq!(json["input"][0]["type"], "message");

        Ok(())
    }

    /// A reasoning item whose turn produced nothing else has no following
    /// item, and the endpoint rejects it on those grounds.
    #[test]
    fn test_an_orphan_reasoning_item_is_dropped() -> Result<()> {
        let resp = translate_ai_response(parse(REASONING_MESSAGE))?;

        let request = AiRequest {
            messages: vec![AiMessage {
                role: AiRole::Assistant,
                content: None,
                thought: None,
                thought_signature: resp.thought_signature,
                tool_calls: None,
                tool_call_id: None,
                images: Vec::new(),
            }],
            ..sample_request()
        };

        let json = serde_json::to_value(translate_ai_request(request, 4096)?)?;

        assert_eq!(json["input"].as_array().map(Vec::len), Some(0));

        Ok(())
    }

    #[test]
    fn test_translate_response_message() -> Result<()> {
        let resp = translate_ai_response(parse(MESSAGE))?;

        assert!(
            resp.content
                .as_deref()
                .is_some_and(|c| c.contains("socket already in use"))
        );
        assert_eq!(resp.tool_calls, None);
        assert_eq!(resp.thought_signature, None);
        assert!(!resp.truncated);

        Ok(())
    }

    #[test]
    fn test_translate_response_reasoning_and_message() -> Result<()> {
        let resp = translate_ai_response(parse(REASONING_MESSAGE))?;

        assert!(resp.content.is_some());
        // The summary was not asked for, so there is no thought text, but
        // the blob that keeps the chain is there.
        assert_eq!(resp.thought, None);
        assert!(resp.thought_signature.is_some());

        Ok(())
    }

    #[test]
    fn test_translate_response_function_call() -> Result<()> {
        let resp = translate_ai_response(parse(FUNCTION_CALL))?;

        assert_eq!(resp.content, None);
        let calls = resp.tool_calls.expect("the reply carries a call");
        assert_eq!(calls.len(), 1);
        // call_id, not the fc_ id the same item carries.
        assert_eq!(calls[0].id, "call_Gkbd34E81BuPmpxyaSAre5tI");
        assert_eq!(calls[0].function_name, "read_file");
        assert_eq!(calls[0].arguments["path"], "/etc/hostname");

        Ok(())
    }

    #[test]
    fn test_translate_response_usage() -> Result<()> {
        let usage = translate_ai_response(parse(REASONING_MESSAGE))?
            .usage
            .expect("the reply carries usage");

        assert_eq!(usage.prompt_tokens, 56);
        assert_eq!(usage.completion_tokens, 267);
        assert_eq!(usage.total_tokens, 323);
        assert_eq!(usage.cached_tokens, None);

        Ok(())
    }

    /// cached_tokens is a breakdown of the prompt count, not an addend, so
    /// a consumer subtracting one from the other must not go negative.
    #[test]
    fn test_translate_response_cached_tokens_break_down_the_prompt() -> Result<()> {
        let with_usage = |usage: Value| {
            let mut reply: Value = serde_json::from_str(MESSAGE).unwrap();
            reply["usage"] = usage;
            translate_ai_response(serde_json::from_value(reply).unwrap())
                .unwrap()
                .usage
                .unwrap()
        };

        let usage = with_usage(json!({
            "input_tokens": 2048,
            "output_tokens": 20,
            "total_tokens": 2068,
            "input_tokens_details": {"cached_tokens": 1920, "cache_write_tokens": 0},
        }));
        assert_eq!(usage.prompt_tokens, 2048);
        assert_eq!(usage.cached_tokens, Some(1920));
        assert!(usage.cached_tokens.unwrap() <= usage.prompt_tokens);

        // An endpoint reporting the prefix alongside the prompt offers no
        // usable breakdown, so the whole prompt stays uncached input.
        let usage = with_usage(json!({
            "input_tokens": 2048,
            "output_tokens": 20,
            "total_tokens": 2068,
            "input_tokens_details": {"cached_tokens": 3000},
        }));
        assert_eq!(usage.prompt_tokens, 2048);
        assert_eq!(usage.cached_tokens, None);

        Ok(())
    }

    #[test]
    fn test_translate_response_truncated() -> Result<()> {
        let mut reply: Value = serde_json::from_str(REASONING_MESSAGE)?;
        reply["status"] = json!("incomplete");
        reply["incomplete_details"] = json!({"reason": "max_output_tokens"});
        reply["output"] = json!([]);

        let resp = translate_ai_response(serde_json::from_value(reply)?)?;

        assert!(resp.truncated);
        assert_eq!(resp.content, None);

        Ok(())
    }

    /// A declined request comes back as a message whose only part is a
    /// refusal.  It is a failure that names its reason, not an empty reply.
    #[test]
    fn test_translate_response_refusal_fails_with_its_reason() {
        let mut reply: Value = serde_json::from_str(MESSAGE).unwrap();
        reply["output"] = json!([{
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "refusal", "refusal": "I can't help with that"}],
        }]);

        let err = translate_ai_response(serde_json::from_value(reply).unwrap())
            .expect_err("a refusal is an error");

        assert!(err.to_string().contains("I can't help with that"));
    }

    #[test]
    fn test_translate_response_without_output() {
        let mut reply: Value = serde_json::from_str(MESSAGE).unwrap();
        reply["output"] = json!([]);

        let resp = translate_ai_response(serde_json::from_value(reply).unwrap());

        assert!(resp.is_err());
    }

    /// Some failures arrive as a 200 whose status is "failed", and the
    /// error object is the only account of them.  A server_error retries
    /// on the same terms as the 5xx it stands for; anything else names
    /// something the request did, which another attempt repeats.
    #[test]
    fn test_a_failed_status_carries_its_reason_and_class() {
        let failed = |code: &str| {
            let mut reply: Value = serde_json::from_str(MESSAGE).unwrap();
            reply["status"] = json!("failed");
            reply["output"] = json!([]);
            reply["error"] = json!({"code": code, "message": "upstream fell over"});
            translate_ai_response(serde_json::from_value(reply).unwrap())
                .expect_err("a failed reply is an error")
        };

        let transient = failed("server_error");
        assert!(transient.to_string().contains("upstream fell over"));
        assert!(matches!(
            crate::ai::classify_ai_error(&transient),
            crate::ai::AiErrorClass::Transient { .. }
        ));

        let fatal = failed("invalid_prompt");
        assert!(fatal.to_string().contains("upstream fell over"));
        assert!(matches!(
            crate::ai::classify_ai_error(&fatal),
            crate::ai::AiErrorClass::Fatal
        ));

        assert!(matches!(
            crate::ai::classify_ai_error(&failed("rate_limit_exceeded")),
            crate::ai::AiErrorClass::RateLimit { .. }
        ));
        assert!(matches!(
            crate::ai::classify_ai_error(&failed("insufficient_quota")),
            crate::ai::AiErrorClass::Fatal
        ));
    }

    /// The endpoint returns item types this build does not model, and a new
    /// one must not cost the reply it arrived with.
    #[test]
    fn test_translate_response_ignores_an_unmodelled_item() -> Result<()> {
        let mut reply: Value = serde_json::from_str(MESSAGE).unwrap();
        reply["output"]
            .as_array_mut()
            .unwrap()
            .insert(0, json!({"type": "web_search_call", "id": "ws_1"}));

        let resp = translate_ai_response(serde_json::from_value(reply)?)?;

        assert!(resp.content.is_some());

        Ok(())
    }

    #[test]
    fn configured_effort_reaches_the_request() {
        let client = test_client("https://api.openai.com/v1", "gpt-5.4", Some("high"));

        let built = client.build_request(sample_request()).unwrap();
        let json = serde_json::to_value(&built).unwrap();
        assert_eq!(json["reasoning"]["effort"], "high");
    }

    #[test]
    fn configured_service_tier_reaches_the_request() {
        let mut client = test_client("https://api.openai.com/v1", "gpt-5.4", None);
        client.service_tier = Some(ServiceTier::Flex);

        let built = client.build_request(sample_request()).unwrap();
        let json = serde_json::to_value(&built).unwrap();
        assert_eq!(json["service_tier"], "flex");
    }

    #[tokio::test]
    async fn temperature_refusal_resends_without_the_field() {
        use crate::ai::openai_common::tests::{TEMPERATURE_REFUSED_RESPONSES, serve_replies};

        let (base_url, seen) = serve_replies(vec![
            (400, TEMPERATURE_REFUSED_RESPONSES.to_string()),
            (200, MESSAGE.to_string()),
        ])
        .await;
        let client = test_client(&base_url, "gpt-5.4", None);
        let mut request = sample_request();
        request.temperature = Some(0.0);

        let response = client.generate_content(request).await.unwrap();
        assert!(response.content.is_some());

        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0]["temperature"], 0.0);
        assert!(seen[1].get("temperature").is_none());
    }

    /// Frames each value as one event named by its "type".
    fn event_stream(events: &[Value]) -> String {
        events
            .iter()
            .map(|e| format!("event: {}\ndata: {e}\n\n", e["type"].as_str().unwrap()))
            .collect()
    }

    /// The events the endpoint sends around a finished response: progress
    /// first, a text delta, keepalive comments, then the terminal event.
    fn stream_of(terminal: &str, response: &str) -> String {
        let response: Value = serde_json::from_str(response).unwrap();
        let mut events = event_stream(&[
            json!({"type": "response.created", "sequence_number": 0,
                   "response": {"status": "in_progress", "output": []}}),
            json!({"type": "response.output_text.delta", "sequence_number": 1,
                   "item_id": "msg_1", "output_index": 0, "content_index": 0,
                   "delta": "partial"}),
        ]);
        events.push_str(": keepalive\n\n");
        events.push_str(&event_stream(&[
            json!({"type": terminal, "sequence_number": 2, "response": response}),
        ]));
        events
    }

    async fn generate(
        stream: bool,
        replies: Vec<(u16, &'static str, String)>,
    ) -> (Result<AiResponse>, Vec<Value>) {
        use crate::ai::openai_common::tests::serve_typed_replies;
        let (base_url, seen) = serve_typed_replies(replies).await;
        let client = test_client(&base_url, "gpt-5.4", None).with_stream(stream);
        let response = client.generate_content(sample_request()).await;
        let seen = seen.lock().unwrap().clone();
        (response, seen)
    }

    async fn generate_streamed(body: String) -> Result<AiResponse> {
        generate(true, vec![(200, "text/event-stream", body)])
            .await
            .0
    }

    /// The point of the stream is the bytes on the wire, not its content:
    /// every recorded reply, rebuilt from its events, reaches the stage as
    /// exactly the response the plain reply does.
    #[tokio::test]
    async fn a_streamed_reply_matches_the_plain_one() {
        for fixture in [
            MESSAGE,
            REASONING_MESSAGE,
            FUNCTION_CALL,
            REASONING_FUNCTION_CALL,
        ] {
            let (plain, plain_seen) =
                generate(false, vec![(200, "application/json", fixture.to_string())]).await;
            let (streamed, streamed_seen) = generate(
                true,
                vec![(
                    200,
                    "text/event-stream",
                    stream_of("response.completed", fixture),
                )],
            )
            .await;

            assert_eq!(
                serde_json::to_value(streamed.unwrap()).unwrap(),
                serde_json::to_value(plain.unwrap()).unwrap()
            );
            assert!(plain_seen[0].get("stream").is_none());
            assert_eq!(streamed_seen[0]["stream"], true);
            let mut unstreamed = streamed_seen[0].clone();
            unstreamed.as_object_mut().unwrap().remove("stream");
            assert_eq!(unstreamed, plain_seen[0], "only the stream flag differs");
        }
    }

    /// A server that ignores the flag and answers with a document is read
    /// as one.
    #[tokio::test]
    async fn a_plain_reply_to_a_streamed_request_is_accepted() {
        let (response, seen) =
            generate(true, vec![(200, "application/json", MESSAGE.to_string())]).await;
        assert!(response.unwrap().content.is_some());
        assert_eq!(seen[0]["stream"], true);
    }

    /// The ChatGPT Codex endpoint streams its reply without a content
    /// type.  The body tells the two kinds apart.
    #[tokio::test]
    async fn a_reply_without_a_content_type_is_read_by_its_body() {
        let labelled = generate_streamed(stream_of("response.completed", MESSAGE))
            .await
            .unwrap();
        for body in [
            stream_of("response.completed", MESSAGE),
            format!("\n\n{}", stream_of("response.completed", MESSAGE)),
            format!(": hello\n\n{}", stream_of("response.completed", MESSAGE)),
            MESSAGE.to_string(),
            format!("\n {MESSAGE}"),
        ] {
            let (response, seen) = generate(true, vec![(200, "", body.clone())]).await;
            assert_eq!(
                serde_json::to_value(response.unwrap()).unwrap(),
                serde_json::to_value(&labelled).unwrap(),
                "{body}"
            );
            assert_eq!(seen[0]["stream"], true);
        }
    }

    #[tokio::test]
    async fn an_incomplete_stream_reply_is_truncated() {
        let mut reply: Value = serde_json::from_str(MESSAGE).unwrap();
        reply["status"] = json!("incomplete");
        reply["incomplete_details"] = json!({"reason": "max_output_tokens"});
        let response = generate_streamed(stream_of("response.incomplete", &reply.to_string()))
            .await
            .unwrap();
        assert!(response.truncated);
    }

    #[tokio::test]
    async fn a_failed_stream_reply_is_classified_like_a_plain_one() {
        let mut reply: Value = serde_json::from_str(MESSAGE).unwrap();
        reply["status"] = json!("failed");
        reply["output"] = json!([]);
        reply["error"] = json!({"code": "server_error", "message": "upstream fell over"});
        let err = generate_streamed(stream_of("response.failed", &reply.to_string()))
            .await
            .expect_err("a failed reply is an error");
        assert!(err.to_string().contains("upstream fell over"), "{err:#}");
        assert!(matches!(
            crate::ai::classify_ai_error(&err),
            crate::ai::AiErrorClass::Transient { .. }
        ));
    }

    #[tokio::test]
    async fn an_error_event_is_classified_like_a_failed_reply() {
        for (code, transient) in [("server_error", true), ("invalid_prompt", false)] {
            let body = event_stream(&[
                json!({"type": "response.created", "response": {"status": "in_progress"}}),
                json!({"type": "error", "code": code, "message": "went wrong", "param": null}),
            ]);
            let err = generate_streamed(body)
                .await
                .expect_err("an error event fails");
            assert!(err.to_string().contains("went wrong"), "{err:#}");
            assert_eq!(
                matches!(
                    crate::ai::classify_ai_error(&err),
                    crate::ai::AiErrorClass::Transient { .. }
                ),
                transient,
                "{code}: {err:#}"
            );
        }
    }

    /// A stream can only report a rate limit inside its 200, as a failed
    /// response or an error event, and either waits like a 429.
    #[tokio::test]
    async fn a_rate_limit_inside_a_stream_is_a_rate_limit() {
        let mut reply: Value = serde_json::from_str(MESSAGE).unwrap();
        reply["status"] = json!("failed");
        reply["output"] = json!([]);
        reply["error"] = json!({"code": "rate_limit_exceeded", "message": "try again in 2s"});
        for body in [
            stream_of("response.failed", &reply.to_string()),
            event_stream(&[json!({"type": "error", "code": "rate_limit_exceeded",
                                  "message": "try again in 2s", "param": null})]),
        ] {
            let err = generate_streamed(body)
                .await
                .expect_err("a rate limit fails");
            assert!(
                matches!(
                    crate::ai::classify_ai_error(&err),
                    crate::ai::AiErrorClass::RateLimit { .. }
                ),
                "{err:#}"
            );
        }
    }

    /// n-4: A usage limit whose details have an unexpected shape is still a
    /// usage limit, in either form a stream reports it.
    #[tokio::test]
    async fn a_usage_limit_with_unexpected_details_is_still_a_usage_limit() {
        let whole = chrono::Utc::now().timestamp() + 900;
        let mut reply: Value = serde_json::from_str(MESSAGE).unwrap();
        reply["status"] = json!("failed");
        reply["output"] = json!([]);
        for (sent, expected) in [
            (json!(whole), Some(whole)),
            (json!(whole as f64 - 0.5), Some(whole)),
            (json!("soon"), None),
        ] {
            let error = json!({"code": "usage_limit_reached", "message": "window used up",
                               "resets_at": sent, "limit_window_minutes": 299.5});
            reply["error"] = error.clone();
            for body in [
                stream_of("response.failed", &reply.to_string()),
                event_stream(&[json!({"type": "error", "error": error})]),
            ] {
                let err = generate_streamed(body)
                    .await
                    .expect_err("a usage limit fails");
                let Some(OpenAiCompatError::UsageLimitReached { resets_at, .. }) =
                    err.downcast_ref::<OpenAiCompatError>()
                else {
                    panic!("resets_at {sent}: {err:#}");
                };
                assert_eq!(*resets_at, expected, "resets_at {sent}");
            }
        }
    }

    /// A nested error with a null code is classified by its type, which
    /// is where a server failure names itself.
    #[tokio::test]
    async fn a_nested_error_event_without_a_code_uses_its_type() {
        for (kind, transient) in [("server_error", true), ("invalid_request_error", false)] {
            let body = event_stream(&[json!({"type": "error", "error": {
                "type": kind, "code": null, "message": "went wrong", "param": null}})]);
            let err = generate_streamed(body)
                .await
                .expect_err("an error event fails");
            assert!(err.to_string().contains(kind), "{err:#}");
            assert_eq!(
                matches!(
                    crate::ai::classify_ai_error(&err),
                    crate::ai::AiErrorClass::Transient { .. }
                ),
                transient,
                "{kind}: {err:#}"
            );
        }
    }

    /// A body that ends before the terminal event lost the generation on
    /// the way, which another attempt may not.
    #[tokio::test]
    async fn a_stream_cut_before_its_terminal_event_is_transient() {
        let full = stream_of("response.completed", MESSAGE);
        let cut = full[..full.rfind("event: response.completed").unwrap()].to_string();
        let err = generate_streamed(cut)
            .await
            .expect_err("a cut stream fails");
        assert!(
            err.to_string()
                .contains("stream ended before response.completed"),
            "{err:#}"
        );
        assert!(matches!(
            crate::ai::classify_ai_error(&err),
            crate::ai::AiErrorClass::Transient { .. }
        ));
    }

    #[tokio::test]
    async fn a_malformed_stream_is_fatal() {
        for body in [
            "data: not json\n\n".to_string(),
            "data: [1]\n\n".to_string(),
            "data: [DONE]\n\n".to_string(),
            event_stream(&[json!({"type": "response.completed"})]),
        ] {
            let err = generate_streamed(body.clone())
                .await
                .expect_err("a malformed stream fails");
            assert!(err.to_string().contains("Stream error"), "{body}: {err:#}");
            assert!(
                matches!(
                    crate::ai::classify_ai_error(&err),
                    crate::ai::AiErrorClass::Fatal
                ),
                "{body}: {err:#}"
            );
        }
    }

    #[tokio::test]
    async fn the_terminal_event_ends_the_read() {
        let mut body = stream_of("response.completed", MESSAGE);
        body.push_str("data: not json, and never read\n\n");
        assert!(generate_streamed(body).await.unwrap().content.is_some());
    }

    #[test]
    fn cache_identity_separates_the_two_transports() {
        use crate::ai::openai::{OpenAiCompatClient, OpenAiProviderType};

        let responses = test_client("https://api.openai.com/v1", "gpt-5.4", Some("medium"));
        let chat = OpenAiCompatClient::new(
            "https://api.openai.com/v1".to_string(),
            OpenAiProviderType::OpenAi,
            "gpt-5.4".to_string(),
            400_000,
            65536,
            60,
            Some("medium".to_string()),
            None,
        )
        .unwrap();

        assert_ne!(responses.cache_identity(), chat.cache_identity());

        let raised = test_client("https://api.openai.com/v1", "gpt-5.4", Some("high"));
        assert_ne!(responses.cache_identity(), raised.cache_identity());
    }

    #[test]
    fn test_translate_user_and_tool_images_for_responses_api() -> Result<()> {
        let mut req = sample_request();
        req.messages = vec![
            AiMessage {
                role: AiRole::User,
                content: Some("look".to_string()),
                images: vec![crate::ai::AiImage {
                    media_type: "image/png".to_string(),
                    data: "AAAA".to_string(),
                }],
                ..Default::default()
            },
            AiMessage {
                role: AiRole::Tool,
                tool_call_id: Some("call_1".to_string()),
                content: Some("read png".to_string()),
                images: vec![crate::ai::AiImage {
                    media_type: "image/jpeg".to_string(),
                    data: "BBBB".to_string(),
                }],
                ..Default::default()
            },
        ];
        let translated = translate_ai_request(req, 1024)?;
        let json = serde_json::to_value(&translated)?;
        let input = json["input"].as_array().unwrap();
        assert_eq!(input[0]["type"], "message");
        assert_eq!(input[0]["content"][0]["type"], "input_text");
        assert_eq!(input[0]["content"][1]["type"], "input_image");
        assert_eq!(
            input[0]["content"][1]["image_url"],
            "data:image/png;base64,AAAA"
        );
        assert_eq!(input[1]["type"], "function_call_output");
        assert_eq!(input[1]["output"][0]["type"], "input_text");
        assert_eq!(input[1]["output"][1]["type"], "input_image");
        assert_eq!(
            input[1]["output"][1]["image_url"],
            "data:image/jpeg;base64,BBBB"
        );
        Ok(())
    }

    #[test]
    fn codex_mode_omits_max_output_tokens_and_uses_typed_parts_and_stateless_reasoning()
    -> Result<()> {
        let prior = translate_ai_response(parse(REASONING_FUNCTION_CALL))?;
        let mut req = sample_request();
        req.temperature = Some(0.0);
        req.response_format = Some(AiResponseFormat::Json { schema: None });
        req.tools = Some(vec![AiTool {
            name: "read_file".to_string(),
            description: "Read a file".to_string(),
            parameters: json!({"type": "object"}),
        }]);
        req.messages = vec![
            AiMessage {
                role: AiRole::System,
                content: Some("Follow workspace rules.".to_string()),
                ..Default::default()
            },
            user_message("inspect it"),
            AiMessage {
                role: AiRole::Assistant,
                content: Some("Checking now.".to_string()),
                thought_signature: prior.tool_calls.as_ref().unwrap()[0]
                    .thought_signature
                    .clone(),
                tool_calls: prior.tool_calls,
                ..Default::default()
            },
        ];

        let client = OpenAiResponsesClient::new(
            "https://chatgpt.com/backend-api/codex".to_string(),
            "gpt-5.4".to_string(),
            400_000,
            65536,
            60,
            Some("high".to_string()),
            None,
        )?;
        assert!(client.is_codex_mode());

        let built = client.build_request(req)?;
        let json = serde_json::to_value(&built)?;

        assert!(json.get("max_output_tokens").is_none());
        assert!(json.get("temperature").is_none());
        assert_eq!(json["instructions"], DEFAULT_CODEX_INSTRUCTIONS);
        assert_eq!(json["tool_choice"], "auto");
        assert_eq!(json["parallel_tool_calls"], true);
        assert_eq!(json["reasoning"]["effort"], "high");
        assert_eq!(json["reasoning"]["summary"], "auto");

        let input = json["input"].as_array().unwrap();
        // System role becomes developer with typed input_text parts.
        assert_eq!(input[0]["role"], "developer");
        assert_eq!(input[0]["content"][0]["type"], "input_text");
        assert_eq!(input[0]["content"][0]["text"], "Follow workspace rules.");
        // User plain text becomes typed input_text parts (never bare string).
        assert_eq!(input[1]["role"], "user");
        assert_eq!(input[1]["content"][0]["type"], "input_text");
        assert_eq!(input[1]["content"][0]["text"], "inspect it");
        // Replayed reasoning item keeps encrypted_content and summary, omits id.
        assert_eq!(input[2]["type"], "reasoning");
        assert!(input[2].get("id").is_none());
        assert!(input[2]["encrypted_content"].is_string());
        assert!(input[2]["summary"].is_array());
        // Assistant text becomes output_text part.
        assert_eq!(input[3]["role"], "assistant");
        assert_eq!(input[3]["content"][0]["type"], "output_text");
        assert_eq!(input[3]["content"][0]["text"], "Checking now.");
        // Replayed reasoning before function_call also omits id.
        assert_eq!(input[4]["type"], "reasoning");
        assert!(input[4].get("id").is_none());
        assert_eq!(input[5]["type"], "function_call");
        // Appended JSON marker uses developer role + typed input_text part.
        assert_eq!(input[6]["role"], "developer");
        assert_eq!(input[6]["content"][0]["type"], "input_text");
        assert_eq!(input[6]["content"][0]["text"], "Respond in JSON format.");

        Ok(())
    }

    #[tokio::test]
    async fn max_output_tokens_refusal_resends_without_the_field_and_memoizes() {
        use crate::ai::openai_common::tests::serve_replies;

        let refusal = json!({
            "error": {
                "message": "Unsupported parameter: 'max_output_tokens' is not supported with this model.",
                "type": "invalid_request_error",
                "param": "max_output_tokens",
                "code": "unsupported_parameter"
            }
        })
        .to_string();
        let (base_url, seen) = serve_replies(vec![
            (400, refusal),
            (200, MESSAGE.to_string()),
            (200, MESSAGE.to_string()),
        ])
        .await;
        let client = test_client(&base_url, "gpt-5.4", None);

        let first = client.generate_content(sample_request()).await.unwrap();
        assert!(first.content.is_some());
        let second = client.generate_content(sample_request()).await.unwrap();
        assert!(second.content.is_some());

        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 3);
        assert_eq!(seen[0]["max_output_tokens"], 65536);
        assert!(seen[1].get("max_output_tokens").is_none());
        assert!(seen[2].get("max_output_tokens").is_none());
    }

    #[tokio::test]
    async fn generate_content_stream_emits_live_sse_deltas_without_duplicating_on_completed() {
        use crate::ai::openai_common::tests::serve_typed_replies;

        let terminal_resp = json!({
            "status": "completed",
            "output": [
                {
                    "type": "reasoning",
                    "id": "rs_live",
                    "summary": [{"type": "summary_text", "text": "Think step"}],
                    "encrypted_content": "enc_live_blob"
                },
                {
                    "type": "message",
                    "id": "msg_live",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "Hello world"}]
                },
                {
                    "type": "function_call",
                    "id": "fc_live",
                    "call_id": "call_live_1",
                    "name": "read_file",
                    "arguments": "{\"path\":\"/tmp/a\"}"
                }
            ],
            "usage": {"input_tokens": 12, "output_tokens": 9, "total_tokens": 21}
        });
        let sse_body = event_stream(&[
            json!({"type": "response.created", "response": {"status": "in_progress", "output": []}}),
            json!({"type": "response.reasoning_summary_text.delta", "delta": "Think "}),
            json!({"type": "response.reasoning_summary_text.delta", "delta": "step"}),
            json!({"type": "response.output_text.delta", "delta": "Hello "}),
            json!({"type": "response.output_text.delta", "delta": "world"}),
            json!({
                "type": "response.output_item.added",
                "output_index": 2,
                "item": {"type": "function_call", "id": "fc_live", "call_id": "call_live_1", "name": "read_file", "arguments": ""}
            }),
            json!({
                "type": "response.function_call_arguments.delta",
                "output_index": 2,
                "item_id": "fc_live",
                "delta": "{\"path\":"
            }),
            json!({
                "type": "response.function_call_arguments.delta",
                "output_index": 2,
                "item_id": "fc_live",
                "delta": "\"/tmp/a\"}"
            }),
            json!({
                "type": "response.output_item.done",
                "output_index": 2,
                "item": {"type": "function_call", "id": "fc_live", "call_id": "call_live_1", "name": "read_file", "arguments": "{\"path\":\"/tmp/a\"}"}
            }),
            json!({"type": "response.completed", "response": terminal_resp}),
        ]);

        let (base_url, _seen) =
            serve_typed_replies(vec![(200, "text/event-stream", sse_body)]).await;
        let client = test_client(&base_url, "gpt-5.4", None);
        let deltas = std::sync::Mutex::new(Vec::new());
        let (resp, delivery) = client
            .generate_content_stream(sample_request(), &|d| {
                deltas.lock().unwrap().push(d);
            })
            .await
            .unwrap();

        assert_eq!(delivery, Delivery::Streamed);
        assert_eq!(resp.content.as_deref(), Some("Hello world"));
        assert_eq!(resp.thought.as_deref(), Some("Think step"));
        assert_eq!(resp.tool_calls.as_ref().map(Vec::len), Some(1));

        let deltas = deltas.into_inner().unwrap();
        let text_joined: String = deltas
            .iter()
            .filter_map(|d| match d {
                AiDelta::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        let thought_joined: String = deltas
            .iter()
            .filter_map(|d| match d {
                AiDelta::Thought { text } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(text_joined, "Hello world");
        assert_eq!(thought_joined, "Think step");
        assert!(
            deltas
                .iter()
                .any(|d| matches!(d, AiDelta::ThoughtSignature { signature } if signature.contains("enc_live_blob")))
        );
        assert!(deltas.contains(&AiDelta::ToolCallStart {
            index: 0,
            id: "call_live_1".to_string(),
            name: "read_file".to_string(),
        }));
        assert_eq!(
            deltas
                .iter()
                .filter(|d| matches!(d, AiDelta::ToolCallStop { index: 0 }))
                .count(),
            1
        );
    }

    #[tokio::test]
    async fn oauth_client_sends_jwt_headers_omits_max_tokens_and_refreshes_once_on_401() {
        use crate::ai::openai_oauth::{StoredOAuthCredentials, save_credentials_atomic};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        fn fake_jwt(account_id: &str, residency: &str, exp: i64) -> String {
            use sha2::Digest;
            let b64 = |raw: &[u8]| -> String {
                const T: &[u8; 64] =
                    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
                let mut out = String::new();
                let mut i = 0;
                while i + 3 <= raw.len() {
                    let n =
                        ((raw[i] as u32) << 16) | ((raw[i + 1] as u32) << 8) | (raw[i + 2] as u32);
                    out.push(T[((n >> 18) & 63) as usize] as char);
                    out.push(T[((n >> 12) & 63) as usize] as char);
                    out.push(T[((n >> 6) & 63) as usize] as char);
                    out.push(T[(n & 63) as usize] as char);
                    i += 3;
                }
                let rem = raw.len() - i;
                if rem == 1 {
                    let n = (raw[i] as u32) << 16;
                    out.push(T[((n >> 18) & 63) as usize] as char);
                    out.push(T[((n >> 12) & 63) as usize] as char);
                } else if rem == 2 {
                    let n = ((raw[i] as u32) << 16) | ((raw[i + 1] as u32) << 8);
                    out.push(T[((n >> 18) & 63) as usize] as char);
                    out.push(T[((n >> 12) & 63) as usize] as char);
                    out.push(T[((n >> 6) & 63) as usize] as char);
                }
                out
            };
            let hdr = b64(br#"{"alg":"RS256","typ":"JWT"}"#);
            let payload = json!({
                "exp": exp,
                "https://api.openai.com/auth": {
                    "chatgpt_account_id": account_id,
                    "chatgpt_data_residency": residency
                }
            })
            .to_string();
            let sig = b64(&sha2::Sha256::digest(payload.as_bytes()));
            format!("{hdr}.{}.{sig}", b64(payload.as_bytes()))
        }

        let dir = tempfile::tempdir().unwrap();
        let auth_file = dir.path().join("openai-oauth.json");
        let far_future = chrono::Utc::now().timestamp() + 3600;
        let jwt_v1 = fake_jwt("acct_initial", "us", far_future);
        let jwt_v2 = fake_jwt("acct_rotated", "eu", far_future + 3600);

        save_credentials_atomic(
            &auth_file,
            &StoredOAuthCredentials {
                version: 1,
                access_token: jwt_v1.clone(),
                refresh_token: "rt_v1".to_string(),
                expires_at: Some(far_future),
                account_id: Some("acct_initial".to_string()),
                residency: Some("us".to_string()),
                last_refresh: None,
                token_url: None,
            },
        )
        .unwrap();

        // Mock OAuth token server: rotates rt_v1 -> jwt_v2 + rt_v2 once.
        let token_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let token_addr = token_listener.local_addr().unwrap();
        let jwt_v2_for_token = jwt_v2.clone();
        tokio::spawn(async move {
            let (mut sock, _) = token_listener.accept().await.unwrap();
            let mut buf = vec![0u8; 8192];
            let n = sock.read(&mut buf).await.unwrap();
            let req = String::from_utf8_lossy(&buf[..n]);
            assert!(req.contains("\"refresh_token\":\"rt_v1\""), "{req}");
            let body = json!({
                "access_token": jwt_v2_for_token,
                "refresh_token": "rt_v2",
                "expires_in": 3600
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
            sock.shutdown().await.unwrap();
        });

        // Mock Codex Responses server: rejects first call with 401, succeeds on second call.
        let api_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let api_addr = api_listener.local_addr().unwrap();
        let seen_headers = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let seen_bodies = Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
        let hdr_clone = seen_headers.clone();
        let body_clone = seen_bodies.clone();
        let sse_ok = stream_of("response.completed", MESSAGE);
        tokio::spawn(async move {
            for (status, ctype, reply_body) in [
                (
                    401u16,
                    "application/json",
                    r#"{"detail":"token revoked"}"#.to_string(),
                ),
                (200u16, "text/event-stream", sse_ok),
            ] {
                let (mut sock, _) = api_listener.accept().await.unwrap();
                let mut buf = vec![0u8; 65536];
                let mut n = 0;
                let (head, body_str) = loop {
                    n += sock.read(&mut buf[n..]).await.unwrap();
                    let text = String::from_utf8_lossy(&buf[..n]).into_owned();
                    if let Some((head, tail)) = text.split_once("\r\n\r\n") {
                        let len: usize = head
                            .lines()
                            .find_map(|l| {
                                l.to_ascii_lowercase()
                                    .strip_prefix("content-length:")
                                    .and_then(|v| v.trim().parse().ok())
                            })
                            .unwrap_or(0);
                        if tail.len() >= len {
                            break (head.to_ascii_lowercase(), tail[..len].to_string());
                        }
                    }
                };
                hdr_clone.lock().unwrap().push(head);
                body_clone
                    .lock()
                    .unwrap()
                    .push(serde_json::from_str(&body_str).unwrap());
                let resp = format!(
                    "HTTP/1.1 {status} X\r\ncontent-type: {ctype}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{reply_body}",
                    reply_body.len()
                );
                sock.write_all(resp.as_bytes()).await.unwrap();
                sock.shutdown().await.unwrap();
            }
        });

        let manager = Arc::new(
            OpenAiOAuthManager::new_unshared(
                auth_file,
                format!("http://{token_addr}/oauth/token"),
                "app_test_client".to_string(),
            )
            .unwrap(),
        );
        let client = OpenAiResponsesClient::with_oauth(
            format!("http://{api_addr}/backend-api/codex"),
            "gpt-5.4".to_string(),
            400_000,
            Some(16_000),
            30,
            Some("medium".to_string()),
            None,
            manager,
        )
        .unwrap()
        .with_extra_headers(&std::collections::BTreeMap::from([(
            "originator".to_string(),
            "chassis".to_string(),
        )]))
        .unwrap();

        let (resp, delivery) = client
            .generate_content_stream(sample_request(), &|_| {})
            .await
            .unwrap();
        assert_eq!(delivery, Delivery::Streamed);
        assert!(resp.content.is_some());

        let headers = seen_headers.lock().unwrap();
        assert_eq!(headers.len(), 2);
        assert!(headers[0].contains(&format!(
            "authorization: bearer {}",
            jwt_v1.to_ascii_lowercase()
        )));
        assert!(headers[0].contains("chatgpt-account-id: acct_initial"));
        assert!(headers[0].contains("x-openai-internal-codex-residency: us"));
        assert!(headers[0].contains("originator: chassis"));
        assert!(headers[0].contains("user-agent: sashiko/"));

        assert!(headers[1].contains(&format!(
            "authorization: bearer {}",
            jwt_v2.to_ascii_lowercase()
        )));
        assert!(headers[1].contains("chatgpt-account-id: acct_rotated"));
        assert!(headers[1].contains("x-openai-internal-codex-residency: eu"));

        let bodies = seen_bodies.lock().unwrap();
        assert!(bodies[0].get("max_output_tokens").is_none());
        assert_eq!(bodies[0]["stream"], true);
        assert_eq!(bodies[0]["store"], false);
    }

    /// B-1: Terminal `response.completed` events from the ChatGPT / Codex
    /// backend frequently carry `"output": []`, `"output": null`, or omit
    /// `"output"` altogether after streaming `response.output_item.done`.
    /// Every shape must reconstruct reasoning, encrypted thought signatures,
    /// assistant text, and tool calls without loss or duplicate deltas.
    #[tokio::test]
    async fn terminal_completed_with_empty_null_or_absent_output_reconstructs_from_item_done() {
        let terminal_shapes = [
            (
                "empty_array",
                json!({
                    "type": "response.completed",
                    "response": {
                        "status": "completed",
                        "output": [],
                        "usage": {"input_tokens": 25, "output_tokens": 12, "total_tokens": 37}
                    }
                }),
            ),
            (
                "null_output",
                json!({
                    "type": "response.completed",
                    "response": {
                        "status": "completed",
                        "output": null,
                        "usage": {"input_tokens": 25, "output_tokens": 12, "total_tokens": 37}
                    }
                }),
            ),
            (
                "absent_output",
                json!({
                    "type": "response.completed",
                    "response": {
                        "status": "completed",
                        "usage": {"input_tokens": 25, "output_tokens": 12, "total_tokens": 37}
                    }
                }),
            ),
        ];

        for (shape_name, terminal_event) in terminal_shapes {
            let events = [
                json!({
                    "type": "response.reasoning_text.delta",
                    "delta": "checking patch"
                }),
                json!({
                    "type": "response.output_item.done",
                    "output_index": 0,
                    "item": {
                        "type": "reasoning",
                        "id": "rs_b1",
                        "encrypted_content": "enc_sig_msg",
                        "summary": [{"type": "summary_text", "text": "checking patch"}]
                    }
                }),
                json!({
                    "type": "response.output_text.delta",
                    "delta": "Hello "
                }),
                json!({
                    "type": "response.output_text.delta",
                    "delta": "Codex!"
                }),
                json!({
                    "type": "response.output_item.done",
                    "output_index": 1,
                    "item": {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Hello Codex!"}]
                    }
                }),
                json!({
                    "type": "response.output_item.done",
                    "output_index": 2,
                    "item": {
                        "type": "reasoning",
                        "id": "rs_tool",
                        "encrypted_content": "enc_sig_tool",
                        "summary": []
                    }
                }),
                json!({
                    "type": "response.output_item.added",
                    "output_index": 3,
                    "item": {
                        "type": "function_call",
                        "id": "fc_1",
                        "call_id": "call_b1",
                        "name": "read_file",
                        "arguments": ""
                    }
                }),
                json!({
                    "type": "response.function_call_arguments.delta",
                    "output_index": 3,
                    "item_id": "fc_1",
                    "delta": "{\"path\":\"src/lib.rs\"}"
                }),
                json!({
                    "type": "response.output_item.done",
                    "output_index": 3,
                    "item": {
                        "type": "function_call",
                        "id": "fc_1",
                        "call_id": "call_b1",
                        "name": "read_file",
                        "arguments": "{\"path\":\"src/lib.rs\"}"
                    }
                }),
                terminal_event,
            ];
            let mut sse = String::new();
            for ev in &events {
                sse.push_str("data: ");
                sse.push_str(&ev.to_string());
                sse.push_str("\n\n");
            }

            let (url, _) = crate::ai::openai_common::tests::serve_typed_replies(vec![
                (200, "text/event-stream", sse.clone()),
                (200, "text/event-stream", sse),
            ])
            .await;
            let client = test_client(&url, "gpt-5.4", None).with_stream(true);

            // 1. Verify generate_content_stream
            let streamed_deltas = std::sync::Mutex::new(Vec::new());
            let (resp, delivery) = client
                .generate_content_stream(sample_request(), &|d| {
                    streamed_deltas.lock().unwrap().push(d);
                })
                .await
                .unwrap_or_else(|e| panic!("stream shape {shape_name} failed: {e:#}"));
            assert_eq!(delivery, Delivery::Streamed, "{shape_name}");
            assert_eq!(
                resp.content.as_deref(),
                Some("Hello Codex!"),
                "{shape_name}"
            );
            assert_eq!(
                resp.thought.as_deref(),
                Some("checking patch"),
                "{shape_name}"
            );
            assert!(
                resp.thought_signature
                    .as_deref()
                    .is_some_and(|s| s.contains("enc_sig_msg")),
                "{shape_name}"
            );
            let calls = resp.tool_calls.expect("reconstructed tool_calls");
            assert_eq!(calls.len(), 1, "{shape_name}");
            assert_eq!(calls[0].id, "call_b1");
            assert_eq!(calls[0].function_name, "read_file");
            assert_eq!(calls[0].arguments, json!({"path": "src/lib.rs"}));
            assert!(
                calls[0]
                    .thought_signature
                    .as_deref()
                    .is_some_and(|s| s.contains("enc_sig_tool")),
                "{shape_name}"
            );

            // Deltas must not duplicate already-streamed text or tool args.
            let recorded = streamed_deltas.into_inner().unwrap();
            let text_joined: String = recorded
                .iter()
                .filter_map(|d| match d {
                    AiDelta::Text { text } => Some(text.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(text_joined, "Hello Codex!", "{shape_name}");

            // 2. Verify non-delta generate_content over the same SSE stream
            let plain_resp = client
                .generate_content(sample_request())
                .await
                .unwrap_or_else(|e| panic!("generate_content shape {shape_name} failed: {e:#}"));
            assert_eq!(plain_resp.content.as_deref(), Some("Hello Codex!"));
            assert_eq!(plain_resp.tool_calls.as_ref().map(Vec::len), Some(1));
        }

        // Fallback synthesis when output_item.done is omitted and output is null.
        let delta_only_sse = [
            json!({"type": "response.output_text.delta", "delta": "synthesized text"}),
            json!({
                "type": "response.completed",
                "response": {
                    "status": "completed",
                    "output": null,
                    "usage": {"input_tokens": 5, "output_tokens": 3, "total_tokens": 8}
                }
            }),
        ]
        .iter()
        .map(|ev| format!("data: {ev}\n\n"))
        .collect::<String>();

        let (url, _) = crate::ai::openai_common::tests::serve_typed_replies(vec![(
            200,
            "text/event-stream",
            delta_only_sse,
        )])
        .await;
        let client = test_client(&url, "gpt-5.4", None).with_stream(true);
        let (resp, _) = client
            .generate_content_stream(sample_request(), &|_| {})
            .await
            .expect("delta-only synthesis succeeds when output_item.done is omitted");
        assert_eq!(resp.content.as_deref(), Some("synthesized text"));
    }

    /// A streamed reply with what a caller watching it was shown.
    async fn generate_shown(events: &[Value]) -> (Result<AiResponse>, Vec<AiDelta>) {
        use crate::ai::openai_common::tests::serve_typed_replies;
        let (url, _) =
            serve_typed_replies(vec![(200, "text/event-stream", event_stream(events))]).await;
        let client = test_client(&url, "gpt-5.4", None).with_stream(true);
        let shown = std::sync::Mutex::new(Vec::new());
        let reply = client
            .generate_content_stream(sample_request(), &|d| shown.lock().unwrap().push(d))
            .await
            .map(|(reply, _)| reply);
        (reply, shown.into_inner().unwrap())
    }

    /// r-4: Text that was shown is part of the reply, whichever of the events
    /// that should repeat it leave it out.
    #[tokio::test]
    async fn text_shown_is_in_the_reply_when_later_events_leave_it_out() {
        let reasoning = json!({"type": "reasoning", "id": "rs_1", "summary": [],
                               "encrypted_content": "enc_blob"});
        let message = |text: &str| {
            json!({"type": "message", "role": "assistant",
                   "content": [{"type": "output_text", "text": text}]})
        };
        let text = |text: &str| json!({"type": "response.output_text.delta", "delta": text});
        let done = |index: u64, item: &Value| json!({"type": "response.output_item.done", "output_index": index, "item": item});

        for (case, events, output) in [
            (
                "the terminal output has the reasoning only",
                vec![
                    done(0, &reasoning),
                    text("Hello "),
                    text("world"),
                    done(1, &message("Hello world")),
                ],
                json!([reasoning]),
            ),
            (
                "only the reasoning item was finished",
                vec![done(0, &reasoning), text("Hello "), text("world")],
                json!([]),
            ),
            (
                "neither has more than the reasoning",
                vec![done(0, &reasoning), text("Hello "), text("world")],
                json!([reasoning]),
            ),
            (
                "the second message was not finished",
                vec![
                    done(0, &reasoning),
                    text("Hello "),
                    done(1, &message("Hello ")),
                    text("world"),
                ],
                json!(null),
            ),
        ] {
            for status in ["completed", "incomplete"] {
                let mut events = events.clone();
                events.push(json!({"type": format!("response.{status}"),
                                   "response": {"status": status, "output": output}}));
                let (reply, shown) = generate_shown(&events).await;
                let reply = reply.unwrap_or_else(|e| panic!("{case}, {status}: {e:#}"));
                assert_eq!(
                    reply.content.as_deref(),
                    Some("Hello world"),
                    "{case}, {status}"
                );
                assert!(
                    reply
                        .thought_signature
                        .is_some_and(|s| s.contains("enc_blob")),
                    "{case}, {status}"
                );
                assert_eq!(reply.truncated, status == "incomplete", "{case}");
                let shown: String = shown
                    .iter()
                    .filter_map(|d| match d {
                        AiDelta::Text { text } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect();
                assert_eq!(shown, "Hello world", "{case}, {status}");
            }
        }
    }

    /// r-4: A call the reply was cut off in is neither returned nor shown as
    /// complete, while one that was finished before it is.
    #[tokio::test]
    async fn a_call_the_reply_was_cut_off_in_is_not_returned() {
        let call = |n: u64, arguments: &str, status: &str| {
            json!({"type": "function_call", "id": format!("fc_{n}"), "call_id": format!("call_{n}"),
                   "name": "bash", "arguments": arguments, "status": status})
        };
        let item = |event: &str, n: u64, item: Value| json!({"type": format!("response.output_item.{event}"), "output_index": n, "item": item});
        let args = |event: &str, field: &str| json!({"type": format!("response.function_call_arguments.{event}"), "output_index": 1, "item_id": "fc_1", field: "{\"command\":\"rm"});
        let finished = call(0, "{\"command\":\"ls\"}", "completed");
        let cut_off = call(1, "{\"command\":\"rm", "incomplete");

        for (case, events, output) in [
            ("no arguments arrived", vec![], json!([])),
            (
                "some arguments arrived",
                vec![args("delta", "delta")],
                json!(null),
            ),
            (
                "the cut-off item was reported",
                vec![
                    args("delta", "delta"),
                    args("done", "arguments"),
                    item("done", 1, cut_off.clone()),
                ],
                json!([finished, cut_off]),
            ),
        ] {
            let mut all = vec![
                item("added", 0, call(0, "", "in_progress")),
                item("done", 0, finished.clone()),
                item("added", 1, call(1, "", "in_progress")),
            ];
            all.extend(events);
            all.push(json!({"type": "response.incomplete", "response": {
                "status": "incomplete", "output": output,
                "incomplete_details": {"reason": "max_output_tokens"}}}));
            let (reply, shown) = generate_shown(&all).await;
            let reply = reply.unwrap_or_else(|e| panic!("{case}: {e:#}"));
            assert!(reply.truncated, "{case}");
            let calls = reply.tool_calls.unwrap_or_default();
            assert_eq!(calls.len(), 1, "{case}: {calls:?}");
            assert_eq!(calls[0].id, "call_0", "{case}");
            assert_eq!(calls[0].arguments, json!({"command": "ls"}), "{case}");
            let stops: Vec<_> = shown
                .iter()
                .filter(|d| matches!(d, AiDelta::ToolCallStop { .. }))
                .collect();
            assert_eq!(stops, [&AiDelta::ToolCallStop { index: 0 }], "{case}");
        }
    }

    /// A completed reply finished every call in it, so one whose item event
    /// never came is still returned once its arguments did.
    #[tokio::test]
    async fn a_completed_reply_keeps_calls_known_from_their_arguments() {
        let added = |n: u64| {
            json!({"type": "response.output_item.added", "output_index": n, "item": {
                "type": "function_call", "id": format!("fc_{n}"),
                "call_id": format!("call_{n}"), "name": "tool", "arguments": ""}})
        };
        let (reply, shown) = generate_shown(&[
            added(0),
            json!({"type": "response.function_call_arguments.delta", "output_index": 0,
                   "item_id": "fc_0", "delta": "{\"a\":1}"}),
            added(1),
            json!({"type": "response.function_call_arguments.done", "output_index": 1,
                   "item_id": "fc_1", "arguments": ""}),
            added(2),
            json!({"type": "response.completed", "response": {"status": "completed"}}),
        ])
        .await;
        let calls = reply.unwrap().tool_calls.unwrap();
        let returned: Vec<_> = calls
            .iter()
            .map(|c| (c.id.as_str(), c.arguments.clone()))
            .collect();
        assert_eq!(
            returned,
            [("call_0", json!({"a": 1})), ("call_1", json!({}))],
            "call_2 got no arguments at all"
        );
        for index in 0..3 {
            assert_eq!(
                shown.contains(&AiDelta::ToolCallStop { index }),
                index < 2,
                "call {index}"
            );
        }
    }

    /// J-2 / m-1, M-2, i-1: OAuth client must NOT refresh on HTTP 403, sends
    /// `prompt_cache_key` when `conversation_id` is set in Codex mode, and
    /// surfaces SSE `usage_limit_reached` as `OpenAiCompatError::UsageLimitReached`.
    #[tokio::test]
    async fn oauth_403_skips_token_rotation_and_codex_sets_prompt_cache_key_and_usage_limit() {
        use crate::ai::openai_oauth::{StoredOAuthCredentials, save_credentials_atomic};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let dir = tempfile::tempdir().unwrap();
        let auth_file = dir.path().join("oauth-403.json");
        let far_future = chrono::Utc::now().timestamp() + 3600;
        save_credentials_atomic(
            &auth_file,
            &StoredOAuthCredentials {
                version: 1,
                access_token: "tok_valid".to_string(),
                refresh_token: "rt_must_not_rotate".to_string(),
                expires_at: Some(far_future),
                account_id: Some("acct_403".to_string()),
                residency: None,
                last_refresh: None,
                token_url: None,
            },
        )
        .unwrap();

        let token_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let token_addr = token_listener.local_addr().unwrap();
        let refresh_hits = Arc::new(AtomicUsize::new(0));
        let hits_srv = refresh_hits.clone();
        tokio::spawn(async move {
            while let Ok((mut sock, _)) = token_listener.accept().await {
                hits_srv.fetch_add(1, Ordering::SeqCst);
                let _ = sock.shutdown().await;
            }
        });

        let reset_ts = chrono::Utc::now().timestamp() + 900;
        let sse_usage_limit = format!(
            "data: {}\n\n",
            json!({
                "type": "error",
                "error": {
                    "type": "usage_limit_reached",
                    "message": "Subscription window exhausted",
                    "plan_type": "plus",
                    "resets_at": reset_ts,
                    "limit_window_minutes": 300,
                }
            })
        );

        let api_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let api_addr = api_listener.local_addr().unwrap();
        let captured_bodies = Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
        let bodies_srv = captured_bodies.clone();
        tokio::spawn(async move {
            for (status, ctype, body) in [
                (
                    403u16,
                    "application/json",
                    r#"{"error":{"code":"codex_workspace_access_denied","message":"denied"}}"#
                        .to_string(),
                ),
                (200u16, "text/event-stream", sse_usage_limit),
            ] {
                let (mut sock, _) = api_listener.accept().await.unwrap();
                let mut buf = vec![0u8; 65536];
                let mut n = 0;
                let req_body = loop {
                    n += sock.read(&mut buf[n..]).await.unwrap();
                    let text = String::from_utf8_lossy(&buf[..n]).into_owned();
                    if let Some((head, tail)) = text.split_once("\r\n\r\n") {
                        let len: usize = head
                            .lines()
                            .find_map(|l| {
                                l.to_ascii_lowercase()
                                    .strip_prefix("content-length:")
                                    .and_then(|v| v.trim().parse().ok())
                            })
                            .unwrap_or(0);
                        if tail.len() >= len {
                            break tail[..len].to_string();
                        }
                    }
                };
                bodies_srv
                    .lock()
                    .unwrap()
                    .push(serde_json::from_str(&req_body).unwrap());
                let resp = format!(
                    "HTTP/1.1 {status} X\r\ncontent-type: {ctype}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                sock.write_all(resp.as_bytes()).await.unwrap();
                sock.shutdown().await.unwrap();
            }
        });

        let manager = Arc::new(
            OpenAiOAuthManager::new_unshared(
                auth_file,
                format!("http://{token_addr}/oauth/token"),
                "app_test_client".to_string(),
            )
            .unwrap(),
        );
        let client = OpenAiResponsesClient::with_oauth(
            format!("http://{api_addr}/backend-api/codex"),
            "gpt-5.4".to_string(),
            400_000,
            None,
            30,
            None,
            None,
            manager,
        )
        .unwrap();

        let conv_id = uuid::Uuid::new_v4();
        let mut req = sample_request();
        req.conversation_id = Some(conv_id);

        // 1. HTTP 403 fails immediately without hitting /oauth/token.
        let err_403 = client
            .generate_content_stream(req.clone(), &|_| {})
            .await
            .unwrap_err();
        assert!(matches!(
            err_403.downcast_ref::<OpenAiCompatError>(),
            Some(OpenAiCompatError::ApiError(
                reqwest::StatusCode::FORBIDDEN,
                _
            ))
        ));
        assert_eq!(
            refresh_hits.load(Ordering::SeqCst),
            0,
            "HTTP 403 on /responses must never spend a single-use refresh token"
        );

        // i-1: prompt_cache_key carries conversation_id in Codex mode only.
        {
            let seen = captured_bodies.lock().unwrap();
            assert_eq!(
                seen[0]["prompt_cache_key"].as_str(),
                Some(conv_id.to_string().as_str())
            );
        }
        let api_key_translated = translate_ai_request(req.clone(), 4096).unwrap();
        assert!(api_key_translated.prompt_cache_key.is_none());

        // 2. SSE usage_limit_reached surfaces as UsageLimitReached with resets_at.
        let err_limit = client
            .generate_content_stream(req, &|_| {})
            .await
            .unwrap_err();
        match err_limit.downcast_ref::<OpenAiCompatError>() {
            Some(OpenAiCompatError::UsageLimitReached {
                resets_at,
                plan_type,
                limit_window_minutes,
                ..
            }) => {
                assert_eq!(*resets_at, Some(reset_ts));
                assert_eq!(plan_type.as_deref(), Some("plus"));
                assert_eq!(*limit_window_minutes, Some(300));
            }
            other => panic!("expected UsageLimitReached, got {other:?}"),
        }
    }
}
