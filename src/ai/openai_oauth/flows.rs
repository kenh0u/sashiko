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

//! Interactive OAuth 2.0 login (Device Code and Loopback PKCE S256), read-only
//! status inspection, and logout helpers for OpenAI subscription access.

use super::{
    CODEX_OAUTH_CLIENT_ID, DEFAULT_OAUTH_ISSUER, DEFAULT_OAUTH_TOKEN_URL, LOCK_ACQUIRE_TIMEOUT,
    MAX_OAUTH_RESPONSE_BYTES, StoredOAuthCredentials, acquire_lock_file_blocking,
    build_oauth_http_client, encode_b64url, form_urlencode, lock_path_for, mask_identifier,
    now_unix, random_bytes, read_bounded_body, read_credentials_blocking,
    resolve_canonical_auth_path, summarize_oauth_error, validate_oauth_endpoint_url,
    write_credentials_atomic_blocking,
};
use anyhow::{Context, Result, bail};
use reqwest::{Client, StatusCode};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use subtle::ConstantTimeEq;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

const BROWSER_SCOPE: &str = "openid profile email offline_access";
const BROWSER_CALLBACK_PORTS: [u16; 2] = [1455, 1457];
const BROWSER_CALLBACK_PATH: &str = "/auth/callback";
const DEFAULT_LOGIN_TIMEOUT: Duration = Duration::from_secs(15 * 60);
const HTTP_REQUEST_TIMEOUT_SECS: u64 = 20;

/// Interactive login method selection.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum LoginMethod {
    /// Device code first; falls back to browser PKCE if device auth returns 404.
    #[default]
    AutoDeviceFirst,
    /// Strictly device code (`https://auth.openai.com/codex/device`).
    DeviceCode,
    /// Browser loopback PKCE (`http://127.0.0.1:1455/auth/callback`), falling
    /// back to device code if both registered loopback ports are busy.
    BrowserPkce,
}

/// Prompt displayed to the operator during a device-code sign-in.
pub struct DeviceCodePrompt {
    pub verification_url: String,
    pub user_code: String,
}

impl fmt::Debug for DeviceCodePrompt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceCodePrompt")
            .field("verification_url", &self.verification_url)
            .finish_non_exhaustive()
    }
}

/// Options controlling a device-code login flow.
#[derive(Debug, Clone)]
pub struct DeviceLoginOptions {
    pub auth_file: PathBuf,
    pub issuer: String,
    pub client_id: String,
    pub max_wait: Duration,
    pub poll_interval_override: Option<Duration>,
}

impl DeviceLoginOptions {
    pub fn new(auth_file: PathBuf) -> Self {
        Self {
            auth_file,
            issuer: DEFAULT_OAUTH_ISSUER.to_string(),
            client_id: CODEX_OAUTH_CLIENT_ID.to_string(),
            max_wait: DEFAULT_LOGIN_TIMEOUT,
            poll_interval_override: None,
        }
    }
}

/// Options controlling a browser loopback PKCE login flow.
#[derive(Debug, Clone)]
pub struct BrowserLoginOptions {
    pub auth_file: PathBuf,
    pub issuer: String,
    pub client_id: String,
    pub open_browser: bool,
    pub originator: String,
    pub timeout: Duration,
    /// Optional explicit port list (defaults to Codex's registered `[1455, 1457]`).
    pub ports: Vec<u16>,
}

impl BrowserLoginOptions {
    pub fn new(auth_file: PathBuf) -> Self {
        Self {
            auth_file,
            issuer: DEFAULT_OAUTH_ISSUER.to_string(),
            client_id: CODEX_OAUTH_CLIENT_ID.to_string(),
            open_browser: true,
            originator: "sashiko".to_string(),
            timeout: Duration::from_secs(300),
            ports: BROWSER_CALLBACK_PORTS.to_vec(),
        }
    }
}

/// Result summary returned after persisting a fresh OAuth grant.
#[derive(Debug, Clone, Serialize)]
pub struct OAuthLoginOutcome {
    pub auth_file: PathBuf,
    pub flow: &'static str,
    pub account_id_masked: Option<String>,
    pub expires_at: Option<i64>,
}

/// Read-only inspection report for `auth status` commands.
#[derive(Debug, Clone, Serialize)]
pub struct OAuthStatusReport {
    pub auth_file: PathBuf,
    pub exists: bool,
    pub valid: bool,
    pub expired: bool,
    pub expires_at: Option<i64>,
    pub expires_in_secs: Option<i64>,
    pub account_id_masked: Option<String>,
    pub residency: Option<String>,
    pub last_refresh: Option<String>,
    pub error: Option<String>,
}

#[derive(Debug)]
pub(crate) enum FlowStartError {
    DeviceAuthDisabled,
    CallbackPortsBusy,
    Fatal(anyhow::Error),
}

impl From<anyhow::Error> for FlowStartError {
    fn from(err: anyhow::Error) -> Self {
        Self::Fatal(err)
    }
}

/// Runs the selected login flow with automatic fallback when a corporate policy
/// disables device-code grants or another process holds port 1455/1457.
pub async fn login_auto(
    method: LoginMethod,
    auth_file: PathBuf,
    issuer: Option<String>,
    open_browser: bool,
    originator: &str,
) -> Result<OAuthLoginOutcome> {
    let issuer = issuer
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_OAUTH_ISSUER.to_string());

    let mut device_opts = DeviceLoginOptions::new(auth_file.clone());
    device_opts.issuer = issuer.clone();

    let mut browser_opts = BrowserLoginOptions::new(auth_file);
    browser_opts.issuer = issuer;
    browser_opts.open_browser = open_browser;
    browser_opts.originator = originator.to_string();

    match method {
        LoginMethod::DeviceCode => login_device_code(&device_opts, print_device_prompt).await,
        LoginMethod::AutoDeviceFirst => {
            match run_device_code_inner(&device_opts, print_device_prompt).await {
                Ok(outcome) => Ok(outcome),
                Err(FlowStartError::DeviceAuthDisabled) => {
                    eprintln!(
                        "Device-code sign-in is disabled on this server; \
                         falling back to browser PKCE login."
                    );
                    login_browser_pkce(&browser_opts, print_browser_prompt).await
                }
                Err(FlowStartError::CallbackPortsBusy) => {
                    bail!("Unexpected callback port error during device-code login")
                }
                Err(FlowStartError::Fatal(err)) => Err(err),
            }
        }
        LoginMethod::BrowserPkce => {
            match run_browser_pkce_inner(&browser_opts, print_browser_prompt).await {
                Ok(outcome) => Ok(outcome),
                Err(FlowStartError::CallbackPortsBusy) => {
                    eprintln!(
                        "Loopback callback ports 1455/1457 are busy; \
                         falling back to device-code login."
                    );
                    login_device_code(&device_opts, print_device_prompt).await
                }
                Err(FlowStartError::DeviceAuthDisabled) => {
                    bail!("Unexpected device-code error during browser login")
                }
                Err(FlowStartError::Fatal(err)) => Err(err),
            }
        }
    }
}

fn print_device_prompt(prompt: &DeviceCodePrompt) {
    eprintln!("\nSign in to OpenAI Codex (device authorization):");
    eprintln!("  1. Open:  {}", prompt.verification_url);
    eprintln!("  2. Code:  {}\n", prompt.user_code);
    eprintln!("Waiting for authorization (Ctrl+C to cancel)...");
}

fn print_browser_prompt(authorize_url: &str, redirect_uri: &str, opened: bool) {
    eprintln!("\nSign in to OpenAI Codex (browser PKCE authorization):");
    eprintln!("  Open this URL in your browser:\n    {authorize_url}\n");
    if opened {
        eprintln!("Browser launch requested.");
    }
    eprintln!("Waiting for callback on {redirect_uri} (Ctrl+C to cancel)...");
}

/// Executes the OpenAI device-code grant and persists the resulting token pair.
pub async fn login_device_code(
    opts: &DeviceLoginOptions,
    present: impl FnOnce(&DeviceCodePrompt),
) -> Result<OAuthLoginOutcome> {
    match run_device_code_inner(opts, present).await {
        Ok(outcome) => Ok(outcome),
        Err(FlowStartError::DeviceAuthDisabled) => {
            bail!(
                "Device-code sign-in returned 404 (disabled for this server/organization); \
                 retry with --browser."
            )
        }
        Err(FlowStartError::CallbackPortsBusy) => bail!("Unexpected callback port error"),
        Err(FlowStartError::Fatal(err)) => Err(err),
    }
}

async fn run_device_code_inner(
    opts: &DeviceLoginOptions,
    present: impl FnOnce(&DeviceCodePrompt),
) -> std::result::Result<OAuthLoginOutcome, FlowStartError> {
    let issuer = opts.issuer.trim_end_matches('/');
    validate_oauth_endpoint_url(issuer, "OpenAI OAuth issuer")?;
    let http = build_oauth_http_client(HTTP_REQUEST_TIMEOUT_SECS)?;
    let usercode_resp = request_device_usercode(&http, issuer, &opts.client_id).await?;
    if usercode_resp.user_code.chars().any(char::is_control) {
        return Err(anyhow::anyhow!(
            "Authorization server returned control characters in user_code"
        )
        .into());
    }

    let prompt = DeviceCodePrompt {
        verification_url: format!("{issuer}/codex/device"),
        user_code: usercode_resp.user_code.clone(),
    };
    present(&prompt);

    let poll_interval = opts
        .poll_interval_override
        .unwrap_or_else(|| Duration::from_secs(usercode_resp.interval.max(1)));
    let code_grant = poll_device_token(
        &http,
        issuer,
        &usercode_resp.device_auth_id,
        &usercode_resp.user_code,
        poll_interval,
        opts.max_wait,
    )
    .await?;

    let token_url = format!("{issuer}/oauth/token");
    let redirect_uri = format!("{issuer}/deviceauth/callback");
    let mut creds = exchange_authorization_code(
        &http,
        &token_url,
        &opts.client_id,
        &code_grant.authorization_code,
        &redirect_uri,
        &code_grant.code_verifier,
    )
    .await?;
    if token_url != DEFAULT_OAUTH_TOKEN_URL {
        creds.token_url = Some(token_url);
    }

    persist_under_lock(&opts.auth_file, &creds).await?;
    Ok(OAuthLoginOutcome {
        auth_file: opts.auth_file.clone(),
        flow: "device_code",
        account_id_masked: creds.effective_account_id().as_deref().map(mask_identifier),
        expires_at: creds.effective_expires_at(),
    })
}

#[derive(Deserialize)]
struct DeviceUserCodeResponse {
    device_auth_id: String,
    #[serde(alias = "usercode")]
    user_code: String,
    #[serde(
        default = "default_poll_secs",
        deserialize_with = "deserialize_u64_lenient"
    )]
    interval: u64,
}

fn default_poll_secs() -> u64 {
    5
}

fn deserialize_u64_lenient<'de, D>(deserializer: D) -> std::result::Result<u64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let val = Value::deserialize(deserializer)?;
    if let Some(n) = val.as_u64() {
        return Ok(n);
    }
    if let Some(s) = val.as_str()
        && let Ok(n) = s.trim().parse::<u64>()
    {
        return Ok(n);
    }
    Ok(default_poll_secs())
}

#[derive(Deserialize)]
struct DeviceTokenSuccess {
    authorization_code: String,
    code_verifier: String,
}

async fn request_device_usercode(
    http: &Client,
    issuer: &str,
    client_id: &str,
) -> std::result::Result<DeviceUserCodeResponse, FlowStartError> {
    let url = format!("{issuer}/api/accounts/deviceauth/usercode");
    let res = http
        .post(&url)
        .header("Content-Type", "application/json")
        .header("Accept", "application/json")
        .json(&json!({ "client_id": client_id }))
        .send()
        .await
        .context("Device-code initiation request failed")?;
    let status = res.status();
    let raw = read_bounded_body(res, MAX_OAUTH_RESPONSE_BYTES)
        .await
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    if status == StatusCode::NOT_FOUND {
        return Err(FlowStartError::DeviceAuthDisabled);
    }
    if !status.is_success() {
        let summary = summarize_oauth_error(&raw);
        return Err(anyhow::anyhow!(
            "Device-code request failed with HTTP {}: {summary}",
            status.as_u16()
        )
        .into());
    }
    serde_json::from_slice(&raw)
        .context("Malformed device-code usercode response")
        .map_err(FlowStartError::from)
}

async fn poll_device_token(
    http: &Client,
    issuer: &str,
    device_auth_id: &str,
    user_code: &str,
    poll_interval: Duration,
    max_wait: Duration,
) -> Result<DeviceTokenSuccess> {
    let url = format!("{issuer}/api/accounts/deviceauth/token");
    let start = Instant::now();
    loop {
        if start.elapsed() >= max_wait {
            bail!(
                "Device-code authorization timed out after {}s",
                max_wait.as_secs()
            );
        }
        let sleep_dur = poll_interval.min(max_wait.saturating_sub(start.elapsed()));
        tokio::time::sleep(sleep_dur).await;

        let res = http
            .post(&url)
            .header("Content-Type", "application/json")
            .header("Accept", "application/json")
            .json(&json!({
                "device_auth_id": device_auth_id,
                "user_code": user_code,
            }))
            .send()
            .await
            .context("Device-code poll request failed")?;
        let status = res.status();
        let raw = read_bounded_body(res, MAX_OAUTH_RESPONSE_BYTES)
            .await
            .map_err(|e| anyhow::anyhow!("{e}"))?;

        if status.is_success() {
            let parsed: DeviceTokenSuccess =
                serde_json::from_slice(&raw).context("Malformed device-code approval payload")?;
            if parsed.authorization_code.trim().is_empty() || parsed.code_verifier.trim().is_empty()
            {
                bail!("Device-code approval payload lacked authorization_code or code_verifier");
            }
            return Ok(parsed);
        }
        if matches!(status, StatusCode::FORBIDDEN | StatusCode::NOT_FOUND) {
            continue;
        }
        let summary = summarize_oauth_error(&raw);
        bail!(
            "Device-code polling failed with HTTP {}: {summary}",
            status.as_u16()
        );
    }
}

/// Executes the browser loopback PKCE (`S256`) grant and persists tokens.
pub async fn login_browser_pkce(
    opts: &BrowserLoginOptions,
    present: impl FnOnce(&str, &str, bool),
) -> Result<OAuthLoginOutcome> {
    match run_browser_pkce_inner(opts, present).await {
        Ok(outcome) => Ok(outcome),
        Err(FlowStartError::CallbackPortsBusy) => {
            bail!("Could not bind loopback callback port (1455/1457 already in use)")
        }
        Err(FlowStartError::DeviceAuthDisabled) => bail!("Unexpected device-code error"),
        Err(FlowStartError::Fatal(err)) => Err(err),
    }
}

pub(crate) struct PkcePair {
    pub verifier: String,
    pub challenge: String,
}

pub(crate) fn generate_pkce_s256() -> PkcePair {
    let verifier = encode_b64url(&random_bytes(32));
    let challenge = encode_b64url(&Sha256::digest(verifier.as_bytes()));
    PkcePair {
        verifier,
        challenge,
    }
}

async fn bind_callback_listener(
    ports: &[u16],
) -> std::result::Result<(TcpListener, u16), FlowStartError> {
    let candidates = if ports.is_empty() {
        &BROWSER_CALLBACK_PORTS[..]
    } else {
        ports
    };
    for &port in candidates {
        if let Ok(listener) = TcpListener::bind(("127.0.0.1", port)).await {
            let bound_port = listener.local_addr().map(|a| a.port()).unwrap_or(port);
            return Ok((listener, bound_port));
        }
    }
    Err(FlowStartError::CallbackPortsBusy)
}

const CALLBACK_CONN_READ_TIMEOUT: Duration = Duration::from_secs(5);

async fn run_browser_pkce_inner(
    opts: &BrowserLoginOptions,
    present: impl FnOnce(&str, &str, bool),
) -> std::result::Result<OAuthLoginOutcome, FlowStartError> {
    let issuer = opts.issuer.trim_end_matches('/');
    validate_oauth_endpoint_url(issuer, "OpenAI OAuth issuer")?;
    let (listener, port) = bind_callback_listener(&opts.ports).await?;
    let pkce = generate_pkce_s256();
    let state = encode_b64url(&random_bytes(32));
    let redirect_uri = format!("http://127.0.0.1:{port}{BROWSER_CALLBACK_PATH}");
    let query = form_urlencode(&[
        ("response_type", "code"),
        ("client_id", &opts.client_id),
        ("redirect_uri", &redirect_uri),
        ("scope", BROWSER_SCOPE),
        ("code_challenge", &pkce.challenge),
        ("code_challenge_method", "S256"),
        ("id_token_add_organizations", "true"),
        ("codex_cli_simplified_flow", "true"),
        ("originator", &opts.originator),
        ("state", &state),
    ]);
    let authorize_url = format!("{issuer}/oauth/authorize?{query}");
    let opened = opts.open_browser && try_open_browser(&authorize_url);
    present(&authorize_url, &redirect_uri, opened);

    let code = tokio::time::timeout(opts.timeout, accept_oauth_callback(&listener, &state))
        .await
        .map_err(|_| {
            anyhow::anyhow!(
                "Timed out after {}s waiting for OAuth callback on {redirect_uri}",
                opts.timeout.as_secs()
            )
        })??;

    let http = build_oauth_http_client(HTTP_REQUEST_TIMEOUT_SECS)?;
    let token_url = format!("{issuer}/oauth/token");
    let mut creds = exchange_authorization_code(
        &http,
        &token_url,
        &opts.client_id,
        &code,
        &redirect_uri,
        &pkce.verifier,
    )
    .await?;
    if token_url != DEFAULT_OAUTH_TOKEN_URL {
        creds.token_url = Some(token_url);
    }

    persist_under_lock(&opts.auth_file, &creds).await?;
    Ok(OAuthLoginOutcome {
        auth_file: opts.auth_file.clone(),
        flow: "browser_pkce",
        account_id_masked: creds.effective_account_id().as_deref().map(mask_identifier),
        expires_at: creds.effective_expires_at(),
    })
}

#[derive(Debug)]
enum CallbackQueryVerdict {
    Authorized(String),
    Denied(anyhow::Error),
    IgnoreProbe,
}

fn classify_callback_query(query: &str, expected_state: &str) -> CallbackQueryVerdict {
    let params = parse_query_params(query);
    let got_state = params.get("state").map(String::as_str).unwrap_or("");
    if !constant_time_str_eq(got_state, expected_state) {
        return CallbackQueryVerdict::IgnoreProbe;
    }
    if let Some(err_code) = params.get("error").filter(|s| !s.is_empty()) {
        let desc = params
            .get("error_description")
            .map(String::as_str)
            .unwrap_or(err_code.as_str());
        return CallbackQueryVerdict::Denied(anyhow::anyhow!(
            "OpenAI authorization denied: {desc}"
        ));
    }
    match params
        .get("code")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    {
        Some(code) => CallbackQueryVerdict::Authorized(code),
        None => CallbackQueryVerdict::IgnoreProbe,
    }
}

async fn accept_oauth_callback(listener: &TcpListener, expected_state: &str) -> Result<String> {
    let (tx, mut rx) = tokio::sync::mpsc::channel::<Result<String>>(1);
    let expected = expected_state.to_string();
    loop {
        tokio::select! {
            Some(done) = rx.recv() => return done,
            accepted = listener.accept() => {
                let (mut stream, _) = accepted.context("Failed accepting loopback OAuth callback")?;
                let tx_conn = tx.clone();
                let expected_conn = expected.clone();
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 16 * 1024];
                    let Ok(Ok(n)) = tokio::time::timeout(
                        CALLBACK_CONN_READ_TIMEOUT,
                        stream.read(&mut buf),
                    )
                    .await
                    else {
                        return;
                    };
                    if n == 0 {
                        return;
                    }
                    let req_text = String::from_utf8_lossy(&buf[..n]);
                    let Some(first_line) = req_text.lines().next() else {
                        return;
                    };
                    let Some(target) = first_line.split_whitespace().nth(1) else {
                        return;
                    };
                    let (path, query) = target.split_once('?').unwrap_or((target, ""));
                    if path != BROWSER_CALLBACK_PATH {
                        let _ = write_callback_http(&mut stream, 404, "Not Found").await;
                        return;
                    }
                    match classify_callback_query(query, &expected_conn) {
                        CallbackQueryVerdict::Authorized(code) => {
                            let _ = write_callback_http(
                                &mut stream,
                                200,
                                "Sign-in complete. You may close this browser tab and return to the terminal.",
                            )
                            .await;
                            let _ = tx_conn.send(Ok(code)).await;
                        }
                        CallbackQueryVerdict::Denied(err) => {
                            let _ = write_callback_http(
                                &mut stream,
                                400,
                                "Sign-in failed. Check the terminal output for details.",
                            )
                            .await;
                            let _ = tx_conn.send(Err(err)).await;
                        }
                        CallbackQueryVerdict::IgnoreProbe => {
                            let _ = write_callback_http(
                                &mut stream,
                                400,
                                "Invalid or stale OAuth callback request.",
                            )
                            .await;
                        }
                    }
                });
            }
        }
    }
}

#[cfg(test)]
pub(crate) fn validate_callback_query(query: &str, expected_state: &str) -> Result<String> {
    let params = parse_query_params(query);
    let got_state = params.get("state").map(String::as_str).unwrap_or("");
    if !constant_time_str_eq(got_state, expected_state) {
        bail!("OAuth callback state mismatch; rejecting authorization response");
    }
    match classify_callback_query(query, expected_state) {
        CallbackQueryVerdict::Authorized(code) => Ok(code),
        CallbackQueryVerdict::Denied(err) => Err(err),
        CallbackQueryVerdict::IgnoreProbe => {
            bail!("OAuth callback did not carry an authorization code")
        }
    }
}

fn constant_time_str_eq(a: &str, b: &str) -> bool {
    a.len() == b.len() && bool::from(a.as_bytes().ct_eq(b.as_bytes()))
}

fn parse_query_params(query: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for pair in query.split('&').filter(|p| !p.is_empty()) {
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        map.insert(percent_decode(k), percent_decode(v));
    }
    map
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut idx = 0;
    while idx < bytes.len() {
        match bytes[idx] {
            b'+' => {
                out.push(b' ');
                idx += 1;
            }
            b'%' if idx + 2 < bytes.len() => {
                if let (Some(hi), Some(lo)) = (hex_val(bytes[idx + 1]), hex_val(bytes[idx + 2])) {
                    out.push((hi << 4) | lo);
                    idx += 3;
                } else {
                    out.push(b'%');
                    idx += 1;
                }
            }
            b => {
                out.push(b);
                idx += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

async fn write_callback_http(
    stream: &mut tokio::net::TcpStream,
    status: u16,
    message: &str,
) -> std::io::Result<()> {
    let reason = if status == 200 { "OK" } else { "Bad Request" };
    let html = format!(
        "<!doctype html><html><head><meta charset=\"utf-8\">\
         <title>OpenAI OAuth</title>\
         <style>body{{font-family:system-ui,sans-serif;margin:3rem;}}</style>\
         </head><body><p>{message}</p></body></html>"
    );
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: text/html; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-store\r\n\
         Referrer-Policy: no-referrer\r\n\
         X-Content-Type-Options: nosniff\r\n\
         X-Frame-Options: DENY\r\n\
         Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline'\r\n\
         Connection: close\r\n\r\n{html}",
        html.len()
    );
    stream.write_all(resp.as_bytes()).await?;
    stream.shutdown().await
}

fn try_open_browser(url: &str) -> bool {
    let has_display = std::env::var_os("DISPLAY").is_some_and(|v| !v.is_empty())
        || std::env::var_os("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty())
        || cfg!(target_os = "macos");
    if !has_display {
        return false;
    }
    let opener = if cfg!(target_os = "macos") {
        "open"
    } else {
        "xdg-open"
    };
    std::process::Command::new(opener)
        .arg(url)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .is_ok()
}

async fn exchange_authorization_code(
    http: &Client,
    token_url: &str,
    client_id: &str,
    code: &str,
    redirect_uri: &str,
    code_verifier: &str,
) -> Result<StoredOAuthCredentials> {
    let body = form_urlencode(&[
        ("grant_type", "authorization_code"),
        ("client_id", client_id),
        ("code", code),
        ("redirect_uri", redirect_uri),
        ("code_verifier", code_verifier),
    ]);
    let res = http
        .post(token_url)
        .header("Content-Type", "application/x-www-form-urlencoded")
        .header("Accept", "application/json")
        .body(body)
        .send()
        .await
        .context("OAuth code exchange request failed")?;
    let status = res.status();
    let raw = read_bounded_body(res, MAX_OAUTH_RESPONSE_BYTES)
        .await
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    if !status.is_success() {
        let summary = summarize_oauth_error(&raw);
        bail!(
            "OAuth token exchange failed with HTTP {}: {summary}",
            status.as_u16()
        );
    }
    let payload: Value =
        serde_json::from_slice(&raw).context("Malformed JSON from OAuth token exchange")?;
    StoredOAuthCredentials::from_token_payload(&payload, None, now_unix())
}

async fn persist_under_lock(auth_file: &Path, creds: &StoredOAuthCredentials) -> Result<()> {
    let auth_file = auth_file.to_path_buf();
    let lock_path = lock_path_for(&auth_file);
    let creds = creds.clone();
    tokio::task::spawn_blocking(move || {
        let _lock = acquire_lock_file_blocking(&lock_path, LOCK_ACQUIRE_TIMEOUT)?;
        write_credentials_atomic_blocking(&auth_file, &creds)?;
        Ok::<_, anyhow::Error>(())
    })
    .await
    .context("OAuth persistence worker panicked")?
}

/// Inspects `auth_file` without creating directories, acquiring locks, or
/// spending/rotating any stored refresh token.
pub fn inspect_status(auth_file: &Path) -> OAuthStatusReport {
    let now = now_unix();
    if !auth_file.exists() {
        return OAuthStatusReport {
            auth_file: auth_file.to_path_buf(),
            exists: false,
            valid: false,
            expired: false,
            expires_at: None,
            expires_in_secs: None,
            account_id_masked: None,
            residency: None,
            last_refresh: None,
            error: None,
        };
    }
    match read_credentials_blocking(auth_file) {
        Ok(Some((creds, _))) => {
            let expires_at = creds.effective_expires_at();
            let expires_in_secs = expires_at.map(|exp| exp - now);
            let expired = creds.is_expiring(now, 0);
            OAuthStatusReport {
                auth_file: auth_file.to_path_buf(),
                exists: true,
                valid: true,
                expired,
                expires_at,
                expires_in_secs,
                account_id_masked: creds.effective_account_id().as_deref().map(mask_identifier),
                residency: creds.effective_residency(),
                last_refresh: creds.last_refresh,
                error: None,
            }
        }
        Ok(None) => OAuthStatusReport {
            auth_file: auth_file.to_path_buf(),
            exists: false,
            valid: false,
            expired: false,
            expires_at: None,
            expires_in_secs: None,
            account_id_masked: None,
            residency: None,
            last_refresh: None,
            error: None,
        },
        Err(err) => OAuthStatusReport {
            auth_file: auth_file.to_path_buf(),
            exists: true,
            valid: false,
            expired: false,
            expires_at: None,
            expires_in_secs: None,
            account_id_masked: None,
            residency: None,
            last_refresh: None,
            error: Some(format!("{err:#}")),
        },
    }
}

/// Removes the underlying credential file for `auth_file` under its sibling
/// advisory lock if present (preserving any symlink at `auth_file`). Returns
/// `true` when a stored credential file was deleted.
pub async fn logout(auth_file: &Path) -> Result<bool> {
    let target = resolve_canonical_auth_path(auth_file);
    tokio::task::spawn_blocking(move || {
        if !target.exists() {
            return Ok(false);
        }
        let lock_path = lock_path_for(&target);
        let _lock = acquire_lock_file_blocking(&lock_path, LOCK_ACQUIRE_TIMEOUT)?;
        match std::fs::remove_file(&target) {
            Ok(()) => Ok(true),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(err) => Err(err).with_context(|| format!("Failed to remove {}", target.display())),
        }
    })
    .await
    .context("OAuth logout task panicked")?
}
