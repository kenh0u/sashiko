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

//! OpenAI subscription (ChatGPT / Codex) OAuth 2.0 credential storage, JWT
//! claim extraction, and two-level serialized single-use token refresh.
//!
//! OpenAI's token endpoint rotates refresh tokens on every use and revokes a
//! grant family when a consumed refresh token is replayed. Credentials
//! therefore live in an isolated XDG state file (`0600`, never `~/.codex/`),
//! and refreshes serialize across both in-process tasks (`tokio::sync::Mutex`)
//! and OS processes (`flock` on `<oauth_file>.lock`) with a compare-and-adopt
//! re-read before issuing `POST /oauth/token`.

pub mod flows;
#[cfg(test)]
mod tests;

use crate::ai::openai_common::OpenAiCompatError;
use crate::utils::{redact_secret, state_home, utf8_prefix};
use anyhow::{Context, Result, bail};
use reqwest::Client;
use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderName, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs::{File, OpenOptions};
use std::future::Future;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant, SystemTime};
use tokio::sync::OwnedMutexGuard;

pub use flows::{
    BrowserLoginOptions, DeviceCodePrompt, DeviceLoginOptions, LoginMethod, OAuthLoginOutcome,
    OAuthStatusReport, inspect_status, login_auto, login_browser_pkce, login_device_code, logout,
};

/// Default OpenAI OAuth issuer.
pub const DEFAULT_OAUTH_ISSUER: &str = "https://auth.openai.com";
/// Public OAuth client ID registered for OpenAI Codex CLI / harness sign-in.
pub const CODEX_OAUTH_CLIENT_ID: &str = "app_EMoamEEZ73f0CkXaXp7hrann";
/// Default token exchange and refresh endpoint.
pub const DEFAULT_OAUTH_TOKEN_URL: &str = "https://auth.openai.com/oauth/token";
/// Default Responses endpoint for ChatGPT / Codex subscription inference.
pub const CODEX_RESPONSES_BASE_URL: &str = "https://chatgpt.com/backend-api/codex/responses";
/// Environment variable overriding the OAuth token file path.
pub const OPENAI_OAUTH_FILE_ENV: &str = "OPENAI_OAUTH_FILE";
/// Proactive refresh window ahead of JWT expiry, in seconds.
pub const ACCESS_TOKEN_REFRESH_SKEW_SECS: i64 = 120;

const STORE_VERSION: u32 = 1;
const MAX_OAUTH_RESPONSE_BYTES: usize = 64 * 1024;
const REFRESH_HTTP_TIMEOUT_SECS: u64 = 20;
const LOCK_ACQUIRE_TIMEOUT: Duration = Duration::from_secs(30);
const LOCK_POLL_INTERVAL: Duration = Duration::from_millis(15);
const MAX_ERROR_SUMMARY_BYTES: usize = 400;

const CHATGPT_ACCOUNT_ID_HEADER: &str = "chatgpt-account-id";
const CODEX_RESIDENCY_HEADER: &str = "x-openai-internal-codex-residency";

fn default_store_version() -> u32 {
    STORE_VERSION
}

/// Persisted OAuth token pair and metadata derived from the latest token response.
#[derive(Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StoredOAuthCredentials {
    #[serde(default = "default_store_version")]
    pub version: u32,
    pub access_token: String,
    pub refresh_token: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub account_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residency: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_refresh: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_url: Option<String>,
}

impl fmt::Debug for StoredOAuthCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StoredOAuthCredentials")
            .field("version", &self.version)
            .field("access_token", &"***")
            .field("refresh_token", &"***")
            .field("expires_at", &self.expires_at)
            .field(
                "account_id",
                &self.account_id.as_deref().map(mask_identifier),
            )
            .field("residency", &self.residency)
            .field("last_refresh", &self.last_refresh)
            .field("token_url", &self.token_url)
            .finish()
    }
}

/// Headers and bearer token bound to one outbound API request.
#[derive(Clone)]
pub struct ResolvedOAuthAuth {
    pub(crate) access_token: String,
    pub headers: HeaderMap,
}

impl ResolvedOAuthAuth {
    pub fn access_token(&self) -> &str {
        &self.access_token
    }
}

impl fmt::Debug for ResolvedOAuthAuth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResolvedOAuthAuth")
            .field("access_token", &"***")
            .field("header_count", &self.headers.len())
            .finish()
    }
}

/// Claims extracted from an OpenAI OAuth JWT payload without requiring external
/// signature verification (the backend verifies the bearer token on every call).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct JwtAuthClaims {
    pub exp: Option<i64>,
    pub account_id: Option<String>,
    pub residency: Option<String>,
}

/// Parses expiry, workspace account ID, and residency hints from a JWT access
/// token. Opaque or malformed tokens yield empty claims rather than failing.
pub fn parse_jwt_claims(token: &str) -> JwtAuthClaims {
    let mut parts = token.trim().split('.');
    let (_header, Some(payload_b64), Some(_sig), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return JwtAuthClaims::default();
    };
    let Ok(raw) = decode_b64url(payload_b64) else {
        return JwtAuthClaims::default();
    };
    let Ok(claims) = serde_json::from_slice::<Value>(&raw) else {
        return JwtAuthClaims::default();
    };
    let exp = claims["exp"].as_i64().or_else(|| {
        claims["exp"]
            .as_f64()
            .filter(|v| v.is_finite())
            .map(|v| v as i64)
    });
    let auth = &claims["https://api.openai.com/auth"];
    let account_id = non_empty_json_str(&auth["chatgpt_account_id"]);
    let residency = non_empty_json_str(&auth["chatgpt_data_residency"])
        .or_else(|| non_empty_json_str(&auth["chatgpt_compute_residency"]));
    JwtAuthClaims {
        exp,
        account_id,
        residency,
    }
}

fn non_empty_json_str(value: &Value) -> Option<String> {
    value
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

impl StoredOAuthCredentials {
    pub fn from_token_payload(
        payload: &Value,
        fallback_refresh_token: Option<&str>,
        now_unix: i64,
    ) -> Result<Self> {
        let access_token = non_empty_json_str(&payload["access_token"])
            .context("OAuth token response is missing access_token")?;
        let refresh_token = non_empty_json_str(&payload["refresh_token"])
            .or_else(|| {
                fallback_refresh_token
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
            })
            .context("OAuth token response is missing refresh_token")?;
        let jwt = parse_jwt_claims(&access_token);
        let expires_at = payload["expires_in"]
            .as_i64()
            .filter(|&secs| secs > 0)
            .map(|secs| now_unix.saturating_add(secs))
            .or(jwt.exp);
        Ok(Self {
            version: STORE_VERSION,
            access_token,
            refresh_token,
            expires_at,
            account_id: jwt.account_id,
            residency: jwt.residency,
            last_refresh: Some(chrono::Utc::now().to_rfc3339()),
            token_url: None,
        })
    }

    pub fn effective_expires_at(&self) -> Option<i64> {
        self.expires_at
            .or_else(|| parse_jwt_claims(&self.access_token).exp)
    }

    pub fn effective_account_id(&self) -> Option<String> {
        parse_jwt_claims(&self.access_token)
            .account_id
            .or_else(|| self.account_id.clone().filter(|s| !s.trim().is_empty()))
    }

    pub fn effective_residency(&self) -> Option<String> {
        parse_jwt_claims(&self.access_token)
            .residency
            .or_else(|| self.residency.clone().filter(|s| !s.trim().is_empty()))
    }

    pub fn is_expiring(&self, now_unix: i64, skew_secs: i64) -> bool {
        self.effective_expires_at()
            .is_some_and(|exp| exp <= now_unix.saturating_add(skew_secs.max(0)))
    }

    pub fn to_request_headers(&self) -> Result<ResolvedOAuthAuth, OpenAiCompatError> {
        let token = self.access_token.trim();
        if token.is_empty() {
            return Err(OpenAiCompatError::AuthenticationError(
                "Stored OpenAI OAuth access_token is empty; run auth login again".to_string(),
            ));
        }
        let mut headers = HeaderMap::new();
        let bearer = HeaderValue::from_str(&format!("Bearer {token}")).map_err(|_| {
            OpenAiCompatError::AuthenticationError(
                "Stored OpenAI OAuth access_token contains invalid HTTP header bytes".to_string(),
            )
        })?;
        headers.insert(AUTHORIZATION, bearer);
        if let Some(account_id) = self.effective_account_id()
            && let Ok(val) = HeaderValue::from_str(&account_id)
        {
            headers.insert(HeaderName::from_static(CHATGPT_ACCOUNT_ID_HEADER), val);
        }
        if let Some(residency) = self.effective_residency()
            && let Ok(val) = HeaderValue::from_str(&residency)
        {
            headers.insert(HeaderName::from_static(CODEX_RESIDENCY_HEADER), val);
        }
        Ok(ResolvedOAuthAuth {
            access_token: token.to_string(),
            headers,
        })
    }
}

/// Resolves the OAuth credential file path using `configured`, then
/// `OPENAI_OAUTH_FILE`, then `$XDG_STATE_HOME/<default_app>/openai-oauth.json`.
pub fn resolve_oauth_file(configured: Option<&Path>, default_app: &str) -> Result<PathBuf> {
    if let Some(path) = configured.filter(|p| !p.as_os_str().is_empty()) {
        return Ok(expand_tilde(path));
    }
    if let Some(env_path) = std::env::var_os(OPENAI_OAUTH_FILE_ENV) {
        let trimmed = env_path.to_string_lossy();
        if !trimmed.trim().is_empty() {
            return Ok(expand_tilde(Path::new(trimmed.trim())));
        }
    }
    Ok(state_home()?.join(default_app).join("openai-oauth.json"))
}

pub fn expand_tilde(path: &Path) -> PathBuf {
    let home = std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(PathBuf::from);
    expand_tilde_with(path, home.as_deref())
}

pub fn expand_tilde_with(path: &Path, home: Option<&Path>) -> PathBuf {
    let raw = path.to_string_lossy();
    if raw == "~"
        && let Some(home) = home.filter(|h| !h.as_os_str().is_empty())
    {
        return home.to_path_buf();
    }
    if let Some(rest) = raw.strip_prefix("~/")
        && let Some(home) = home.filter(|h| !h.as_os_str().is_empty())
    {
        return home.join(rest);
    }
    path.to_path_buf()
}

const MAX_SYMLINK_HOPS: usize = 32;

/// Resolves `~`, relative components, and symlink chains (including dangling
/// leaf symlinks whose target file has not been created yet) so that in-process
/// manager deduplication, `.lock` files, and atomic sibling `rename` operations
/// all target the real underlying credential file while preserving symlinks.
pub fn resolve_canonical_auth_path(path: &Path) -> PathBuf {
    let mut current = expand_tilde(path);
    if !current.is_absolute()
        && let Ok(cwd) = std::env::current_dir()
    {
        current = cwd.join(current);
    }
    for _ in 0..MAX_SYMLINK_HOPS {
        let Ok(meta) = std::fs::symlink_metadata(&current) else {
            break;
        };
        if !meta.file_type().is_symlink() {
            break;
        }
        let Ok(target) = std::fs::read_link(&current) else {
            break;
        };
        current = if target.is_absolute() {
            target
        } else {
            current
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join(target)
        };
    }
    if let Ok(canon) = std::fs::canonicalize(&current) {
        return canon;
    }
    let mut tail = Vec::new();
    let mut probe = current.as_path();
    while let Some(name) = probe.file_name() {
        tail.push(name.to_os_string());
        let Some(parent) = probe.parent() else {
            break;
        };
        if parent.as_os_str().is_empty() {
            break;
        }
        if let Ok(canon_parent) = std::fs::canonicalize(parent) {
            let mut rebuilt = canon_parent;
            for part in tail.into_iter().rev() {
                rebuilt.push(part);
            }
            return rebuilt;
        }
        probe = parent;
    }
    current
}

/// Ensures an OAuth token or inference endpoint uses `https://`, allowing
/// cleartext `http://` strictly for loopback test/proxy addresses.
pub fn validate_oauth_endpoint_url(raw_url: &str, label: &str) -> Result<()> {
    let trimmed = raw_url.trim();
    let parsed = reqwest::Url::parse(trimmed)
        .with_context(|| format!("Invalid {label} '{trimmed}': malformed URL"))?;
    match parsed.scheme() {
        "https" => Ok(()),
        "http" => {
            let host = parsed.host_str().unwrap_or("");
            if host.eq_ignore_ascii_case("localhost")
                || host == "127.0.0.1"
                || host == "[::1]"
                || host == "::1"
            {
                Ok(())
            } else {
                bail!(
                    "{label} refuses cleartext http:// for non-loopback host '{host}'; \
                     use https:// (or loopback 127.0.0.1 / localhost / [::1])"
                )
            }
        }
        other => bail!("{label} must use https:// (got '{other}://')"),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FileStamp {
    modified: Option<SystemTime>,
    len: u64,
}

fn file_stamp(path: &Path) -> Option<FileStamp> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    Some(FileStamp {
        modified: meta.modified().ok(),
        len: meta.len(),
    })
}

pub(crate) fn lock_path_for(auth_file: &Path) -> PathBuf {
    let target = resolve_canonical_auth_path(auth_file);
    let mut os = target.into_os_string();
    os.push(".lock");
    PathBuf::from(os)
}

#[cfg(unix)]
fn set_mode(path: &Path, mode: u32) {
    use std::os::unix::fs::PermissionsExt;
    let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode));
}

#[cfg(not(unix))]
fn set_mode(_path: &Path, _mode: u32) {}

pub(crate) fn ensure_private_parent(path: &Path) -> Result<()> {
    let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) else {
        return Ok(());
    };
    if parent.exists() {
        return Ok(());
    }
    let mut missing = Vec::new();
    let mut cur = Some(parent);
    while let Some(dir) = cur {
        if dir.as_os_str().is_empty() || dir.exists() {
            break;
        }
        missing.push(dir);
        cur = dir.parent();
    }
    for dir in missing.into_iter().rev() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            let mut builder = std::fs::DirBuilder::new();
            builder.mode(0o700);
            match builder.create(dir) {
                Ok(()) => set_mode(dir, 0o700),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(err) => {
                    return Err(err)
                        .with_context(|| format!("Failed to create directory {}", dir.display()));
                }
            }
        }
        #[cfg(not(unix))]
        {
            match std::fs::create_dir(dir) {
                Ok(()) => {}
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(err) => {
                    return Err(err)
                        .with_context(|| format!("Failed to create directory {}", dir.display()));
                }
            }
        }
    }
    Ok(())
}

/// Why the cross-process lock is not held.
#[derive(Debug, thiserror::Error)]
pub(crate) enum LockError {
    /// No lock file exists and the directory does not let this process create
    /// one, so no peer sharing the directory can be holding it either.
    #[error("{0:#}")]
    Uncreatable(anyhow::Error),
    /// A peer may hold the lock: the wait timed out, or the lock file could
    /// not be opened or locked.  Spending the single-use refresh token now
    /// could replay one the peer is already exchanging.
    #[error("{0:#}")]
    NotAcquired(anyhow::Error),
}

impl LockError {
    fn from_create_failure(err: anyhow::Error) -> Self {
        let unwritable = err
            .root_cause()
            .downcast_ref::<std::io::Error>()
            .is_some_and(|io| {
                matches!(
                    io.kind(),
                    std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::ReadOnlyFilesystem
                )
            });
        if unwritable {
            Self::Uncreatable(err)
        } else {
            Self::NotAcquired(err)
        }
    }
}

fn create_lock_file(lock_path: &Path) -> Result<File> {
    ensure_private_parent(lock_path)?;
    let mut opts = OpenOptions::new();
    opts.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let created = opts
        .open(lock_path)
        .with_context(|| format!("Failed to create OAuth lock file {}", lock_path.display()))?;
    set_mode(lock_path, 0o600);
    Ok(created)
}

pub(crate) fn acquire_lock_file_blocking(
    lock_path: &Path,
    timeout: Duration,
) -> std::result::Result<File, LockError> {
    let file = match OpenOptions::new().read(true).write(true).open(lock_path) {
        Ok(file) => file,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            create_lock_file(lock_path).map_err(LockError::from_create_failure)?
        }
        Err(err) => {
            return Err(LockError::NotAcquired(anyhow::Error::new(err).context(
                format!("Failed to open OAuth lock file {}", lock_path.display()),
            )));
        }
    };
    let deadline = Instant::now() + timeout;
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(file),
            Err(std::fs::TryLockError::WouldBlock) if Instant::now() < deadline => {
                std::thread::sleep(LOCK_POLL_INTERVAL);
            }
            Err(std::fs::TryLockError::WouldBlock) => {
                return Err(LockError::NotAcquired(anyhow::anyhow!(
                    "Timed out after {}s waiting for OAuth lock {}",
                    timeout.as_secs(),
                    lock_path.display()
                )));
            }
            Err(std::fs::TryLockError::Error(err)) => {
                return Err(LockError::NotAcquired(anyhow::Error::new(err).context(
                    format!("Failed to lock OAuth lock file {}", lock_path.display()),
                )));
            }
        }
    }
}

/// Takes the cross-process lock for a section that may spend or replace the
/// stored grant.  `Ok(None)` allows going on under the in-process mutex alone,
/// which is safe only when the lock file cannot exist.
fn acquire_refresh_lock_blocking(
    lock_path: &Path,
    timeout: Duration,
) -> std::result::Result<Option<File>, LockError> {
    match acquire_lock_file_blocking(lock_path, timeout) {
        Ok(file) => Ok(Some(file)),
        Err(LockError::Uncreatable(err)) => {
            tracing::debug!(
                "{}Continuing without the OAuth lock file: {err:#}",
                crate::ai::get_log_prefix()
            );
            Ok(None)
        }
        Err(err @ LockError::NotAcquired(_)) => Err(err),
    }
}

pub(crate) fn write_credentials_atomic_blocking(
    path: &Path,
    creds: &StoredOAuthCredentials,
) -> Result<FileStamp> {
    let target = resolve_canonical_auth_path(path);
    ensure_private_parent(&target)?;
    let mut payload = serde_json::to_vec_pretty(creds)?;
    payload.push(b'\n');

    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("openai-oauth.json");
    let nonce = encode_b64url(&random_bytes(8));
    let tmp_path = target.with_file_name(format!(".{file_name}.tmp.{nonce}"));

    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let write_result = (|| -> Result<()> {
        let mut tmp_file = opts
            .open(&tmp_path)
            .with_context(|| format!("Failed to create temporary file {}", tmp_path.display()))?;
        set_mode(&tmp_path, 0o600);
        tmp_file.write_all(&payload)?;
        tmp_file.sync_all()?;
        drop(tmp_file);
        std::fs::rename(&tmp_path, &target).with_context(|| {
            format!(
                "Failed to atomically replace OAuth file {}",
                target.display()
            )
        })?;
        set_mode(&target, 0o600);
        Ok(())
    })();
    if write_result.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
    write_result?;
    file_stamp(&target).context("OAuth credential file disappeared immediately after write")
}

/// Atomically writes `creds` to `path` with `0600` permissions (`fsync` +
/// sibling rename), following any symlink at `path` so the link itself is
/// preserved.
pub fn save_credentials_atomic(path: &Path, creds: &StoredOAuthCredentials) -> Result<()> {
    write_credentials_atomic_blocking(path, creds).map(|_| ())
}

pub(crate) fn read_credentials_blocking(
    path: &Path,
) -> Result<Option<(StoredOAuthCredentials, FileStamp)>> {
    use std::io::Read;
    let target = resolve_canonical_auth_path(path);
    let mut file = match File::open(&target) {
        Ok(file) => file,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err)
                .with_context(|| format!("Failed to read OAuth file {}", path.display()));
        }
    };
    let meta = file.metadata().ok();
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)
        .with_context(|| format!("Failed to read OAuth file {}", path.display()))?;
    let stamp = FileStamp {
        modified: meta.as_ref().and_then(|m| m.modified().ok()),
        len: meta.map(|m| m.len()).unwrap_or(bytes.len() as u64),
    };
    let creds: StoredOAuthCredentials = serde_json::from_slice(&bytes)
        .with_context(|| format!("Malformed OAuth JSON in {}", path.display()))?;
    if creds.access_token.trim().is_empty() || creds.refresh_token.trim().is_empty() {
        bail!(
            "OAuth file {} is missing access_token or refresh_token",
            path.display()
        );
    }
    Ok(Some((creds, stamp)))
}

type ManagerKey = (PathBuf, String, String);
/// Shared managers, kept for the life of the process.  An embedder may build a
/// provider for one request and drop it (chassis does), and a manager going
/// away with it would take along a rotated grant that is not saved yet and the
/// mutex that keeps a refresh still in flight from being repeated.
static MANAGERS: LazyLock<Mutex<HashMap<ManagerKey, Arc<OpenAiOAuthManager>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Runtime that owns every section which spends or persists a single-use
/// refresh token.  Embedders may drive a request from a runtime they drop as
/// soon as the caller is cancelled (chassis builds one per call), and dropping
/// a runtime aborts the tasks spawned on it, so this one lives as long as the
/// process.
static REFRESH_RUNTIME: LazyLock<std::io::Result<tokio::runtime::Runtime>> = LazyLock::new(|| {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .thread_name("openai-oauth-refresh")
        .enable_all()
        .build()
});

/// Runs `task` to completion on [`REFRESH_RUNTIME`], even when the caller
/// future or the caller's whole runtime is dropped while waiting for it.
async fn run_detached<T, F>(task: F) -> Result<T, OpenAiCompatError>
where
    T: Send + 'static,
    F: Future<Output = T> + Send + 'static,
{
    let transient =
        |detail: String| OpenAiCompatError::TransientError(Duration::from_secs(1), detail);
    let runtime = REFRESH_RUNTIME
        .as_ref()
        .map_err(|e| transient(format!("Failed to start the OAuth refresh runtime: {e}")))?;
    runtime
        .spawn(task)
        .await
        .map_err(|e| transient(format!("OAuth refresh background task failed: {e}")))
}

#[derive(Clone)]
struct CachedCredentials {
    creds: StoredOAuthCredentials,
    stamp: Option<FileStamp>,
    dirty: bool,
    /// For a dirty entry, the refresh token last read from the credential
    /// file.  Several rotations can pass before a write succeeds, and the file
    /// keeps this consumed token all the while.
    last_disk_refresh_token: Option<String>,
}

impl CachedCredentials {
    /// Whether the credential file holds a grant somebody else put there, such
    /// as a new login, rather than the one this unsaved grant descends from.
    fn is_superseded_by(&self, disk: &StoredOAuthCredentials) -> bool {
        disk.refresh_token != self.creds.refresh_token
            && self.last_disk_refresh_token.as_deref() != Some(disk.refresh_token.as_str())
    }
}

/// Whether the directory of `auth_file` is there.  A credential file missing
/// from an existing directory was removed by a logout, while a missing
/// directory may be an unmounted one and says nothing about the grant.  Has to
/// be read before the lock is taken, which creates the directory.
fn state_dir_exists(auth_file: &Path) -> bool {
    auth_file.parent().is_some_and(Path::is_dir)
}

struct RefreshCore {
    auth_file: PathBuf,
    token_url: String,
    client_id: String,
    http: Client,
    cached: Mutex<Option<CachedCredentials>>,
    dead_refresh_fingerprints: Mutex<HashSet<String>>,
    /// Held by whoever refreshes or saves the grant.  Callers queue for it
    /// themselves and move the guard into the detached section, so one that is
    /// cancelled while queueing leaves the queue.
    refresh_mutex: Arc<tokio::sync::Mutex<()>>,
    lock_timeout: Duration,
}

/// Manages an OpenAI OAuth token store with in-process caching, detached
/// cancellation-safe single-use refresh rotation, and cross-process advisory
/// file locking.
pub struct OpenAiOAuthManager {
    core: Arc<RefreshCore>,
}

impl fmt::Debug for OpenAiOAuthManager {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAiOAuthManager")
            .field("auth_file", &self.core.auth_file)
            .field("token_url", &self.core.token_url)
            .field("client_id", &self.core.client_id)
            .finish()
    }
}

impl OpenAiOAuthManager {
    /// Returns a process-shared manager for `auth_file` using the default
    /// OpenAI token endpoint and Codex client ID.
    pub fn shared(auth_file: PathBuf) -> Result<Arc<Self>> {
        Self::shared_with_endpoint(
            auth_file,
            DEFAULT_OAUTH_TOKEN_URL.to_string(),
            CODEX_OAUTH_CLIENT_ID.to_string(),
        )
    }

    /// Returns a process-shared manager for `(canonical(auth_file), token_url, client_id)`.
    pub fn shared_with_endpoint(
        auth_file: PathBuf,
        token_url: String,
        client_id: String,
    ) -> Result<Arc<Self>> {
        let canonical = resolve_canonical_auth_path(&auth_file);
        let key = (canonical.clone(), token_url.clone(), client_id.clone());
        let mut map = MANAGERS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = map.get(&key) {
            return Ok(existing.clone());
        }
        let manager = Arc::new(Self::new_unshared(canonical, token_url, client_id)?);
        map.insert(key, manager.clone());
        Ok(manager)
    }

    /// Builds an isolated manager instance (used internally and by multi-peer
    /// concurrency tests simulating separate processes in one test binary).
    pub fn new_unshared(auth_file: PathBuf, token_url: String, client_id: String) -> Result<Self> {
        Self::with_lock_timeout(auth_file, token_url, client_id, LOCK_ACQUIRE_TIMEOUT)
    }

    fn with_lock_timeout(
        auth_file: PathBuf,
        token_url: String,
        client_id: String,
        lock_timeout: Duration,
    ) -> Result<Self> {
        validate_oauth_endpoint_url(&token_url, "OpenAI OAuth token URL")?;
        let auth_file = resolve_canonical_auth_path(&auth_file);
        let http = build_oauth_http_client(REFRESH_HTTP_TIMEOUT_SECS)?;
        Ok(Self {
            core: Arc::new(RefreshCore {
                auth_file,
                token_url,
                client_id,
                http,
                cached: Mutex::new(None),
                dead_refresh_fingerprints: Mutex::new(HashSet::new()),
                refresh_mutex: Arc::new(tokio::sync::Mutex::new(())),
                lock_timeout,
            }),
        })
    }

    pub fn auth_file(&self) -> &Path {
        &self.core.auth_file
    }

    /// Resolves valid request headers, refreshing proactively when within
    /// [`ACCESS_TOKEN_REFRESH_SKEW_SECS`] of expiry and hot-reloading when the
    /// on-disk file changed externally.
    pub async fn resolve_auth(&self) -> Result<ResolvedOAuthAuth, OpenAiCompatError> {
        let now = now_unix();

        // If an earlier rotation succeeded over HTTP but failed to flush to
        // disk, preserve the rotated in-memory grant and retry flushing rather
        // than re-reading the consumed token still sitting on disk.
        if self.core.dirty_snapshot().is_some() {
            let core = self.core.clone();
            let in_proc = core.refresh_mutex.clone().lock_owned().await;
            let flushed =
                run_detached(async move { core.resolve_dirty_if_active(in_proc).await }).await?;
            if let Some(creds) = flushed
                && !creds.is_expiring(now, ACCESS_TOKEN_REFRESH_SKEW_SECS)
            {
                return creds.to_request_headers();
            }
        }

        let disk_stamp = file_stamp(&self.core.auth_file);
        if let Some(creds) =
            self.core
                .cached_if_fresh(disk_stamp, now, ACCESS_TOKEN_REFRESH_SKEW_SECS)
        {
            return creds.to_request_headers();
        }

        let loaded = match self.core.dirty_snapshot() {
            Some(dirty) => dirty.creds,
            None => self.core.load_from_disk().await?,
        };
        if !loaded.is_expiring(now, ACCESS_TOKEN_REFRESH_SKEW_SECS) {
            return loaded.to_request_headers();
        }
        match self
            .refresh_serialized(
                Some(&loaded.access_token),
                Some(&loaded.refresh_token),
                false,
            )
            .await
        {
            Ok(refreshed) => refreshed.to_request_headers(),
            Err(
                err @ (OpenAiCompatError::TransientError(_, _)
                | OpenAiCompatError::RateLimitExceeded(_)),
            ) if !loaded.is_expiring(now_unix(), 0) => {
                tracing::warn!(
                    "{}Proactive OpenAI OAuth refresh failed transiently ({err}); \
                     continuing with current unexpired access token",
                    crate::ai::get_log_prefix()
                );
                loaded.to_request_headers()
            }
            Err(err) => Err(err),
        }
    }

    /// Forces a serialized refresh after an explicit HTTP 401 from `/responses`.
    pub async fn refresh_after_unauthorized(
        &self,
        rejected_access_token: &str,
    ) -> Result<ResolvedOAuthAuth, OpenAiCompatError> {
        let refreshed = self
            .refresh_serialized(Some(rejected_access_token), None, true)
            .await?;
        refreshed.to_request_headers()
    }

    /// Runs the critical refresh section on [`REFRESH_RUNTIME`] so that
    /// dropping the caller future or its runtime (e.g. interactive `Esc`
    /// cancellation) never aborts an in-flight single-use token rotation
    /// before its response is captured in memory and persisted to disk.
    /// Waiting for the turn to refresh stays with the caller: a queued refresh
    /// has spent nothing yet, and one left behind by every cancelled caller
    /// would keep the next one waiting for all of them.
    async fn refresh_serialized(
        &self,
        observed_access: Option<&str>,
        observed_refresh: Option<&str>,
        force_unauthorized: bool,
    ) -> Result<StoredOAuthCredentials, OpenAiCompatError> {
        let core = self.core.clone();
        let observed_access = observed_access.map(str::to_string);
        let observed_refresh = observed_refresh.map(str::to_string);
        let in_proc = core.refresh_mutex.clone().lock_owned().await;
        run_detached(async move {
            core.refresh_inner(
                in_proc,
                observed_access.as_deref(),
                observed_refresh.as_deref(),
                force_unauthorized,
            )
            .await
        })
        .await?
    }
}

impl RefreshCore {
    fn dirty_snapshot(&self) -> Option<CachedCredentials> {
        let guard = self.cached.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_ref().filter(|c| c.dirty).cloned()
    }

    async fn resolve_dirty_if_active(
        &self,
        _in_proc: OwnedMutexGuard<()>,
    ) -> Option<StoredOAuthCredentials> {
        let dirty = self.dirty_snapshot()?;

        let auth_file = self.auth_file.clone();
        let lock_path = lock_path_for(&auth_file);
        let to_flush = dirty.clone();

        enum FlushOutcome {
            Flushed(FileStamp),
            ExternalNewer(StoredOAuthCredentials, FileStamp),
            SignedOut,
            StillDirty,
        }

        let lock_timeout = self.lock_timeout;
        let outcome = tokio::task::spawn_blocking(move || {
            let had_state_dir = state_dir_exists(&auth_file);
            // A peer holding the lock may be replacing the file right now, so
            // the unsaved grant stays in memory until the next attempt.
            let Ok(lock_file) = acquire_refresh_lock_blocking(&lock_path, lock_timeout) else {
                return FlushOutcome::StillDirty;
            };
            match read_credentials_blocking(&auth_file) {
                Ok(Some((disk_creds, disk_stamp))) if to_flush.is_superseded_by(&disk_creds) => {
                    drop(lock_file);
                    return FlushOutcome::ExternalNewer(disk_creds, disk_stamp);
                }
                Ok(None) if had_state_dir => {
                    drop(lock_file);
                    return FlushOutcome::SignedOut;
                }
                _ => {}
            }
            match write_credentials_atomic_blocking(&auth_file, &to_flush.creds) {
                Ok(stamp) => {
                    drop(lock_file);
                    FlushOutcome::Flushed(stamp)
                }
                Err(_) => {
                    drop(lock_file);
                    FlushOutcome::StillDirty
                }
            }
        })
        .await;

        match outcome {
            Ok(FlushOutcome::Flushed(stamp)) => {
                self.store_clean_if_matching(&dirty.creds, stamp);
                Some(dirty.creds)
            }
            Ok(FlushOutcome::ExternalNewer(disk_creds, disk_stamp)) => {
                self.store_clean(disk_creds.clone(), disk_stamp);
                Some(disk_creds)
            }
            Ok(FlushOutcome::SignedOut) => {
                self.clear_cached();
                None
            }
            Ok(FlushOutcome::StillDirty) | Err(_) => Some(dirty.creds),
        }
    }

    fn cached_if_fresh(
        &self,
        disk_stamp: Option<FileStamp>,
        now_unix: i64,
        skew_secs: i64,
    ) -> Option<StoredOAuthCredentials> {
        let guard = self.cached.lock().unwrap_or_else(|e| e.into_inner());
        let entry = guard.as_ref()?;
        if entry.dirty {
            return (!entry.creds.is_expiring(now_unix, skew_secs)).then(|| entry.creds.clone());
        }
        let disk_stamp = disk_stamp?;
        (entry.stamp == Some(disk_stamp) && !entry.creds.is_expiring(now_unix, skew_secs))
            .then(|| entry.creds.clone())
    }

    fn store_clean(&self, creds: StoredOAuthCredentials, stamp: FileStamp) {
        let mut guard = self.cached.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some(CachedCredentials {
            creds,
            stamp: Some(stamp),
            dirty: false,
            last_disk_refresh_token: None,
        });
    }

    /// Caches a grant read without holding the refresh mutex.  A refresh that
    /// finished during the read may have left a grant it could not save, and
    /// the file then still holds the token it consumed, so an unsaved grant
    /// stays.  The caller meets it when it queues to refresh what it read.
    fn store_loaded(&self, creds: StoredOAuthCredentials, stamp: FileStamp) {
        let mut guard = self.cached.lock().unwrap_or_else(|e| e.into_inner());
        if guard.as_ref().is_some_and(|c| c.dirty) {
            return;
        }
        *guard = Some(CachedCredentials {
            creds,
            stamp: Some(stamp),
            dirty: false,
            last_disk_refresh_token: None,
        });
    }

    fn clear_cached(&self) {
        *self.cached.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    fn credentials_not_found(&self) -> OpenAiCompatError {
        OpenAiCompatError::AuthenticationError(format!(
            "OpenAI subscription OAuth credentials not found at {}. \
             Run `sashiko auth login` (or `chassis auth login`) first.",
            self.auth_file.display()
        ))
    }

    fn store_dirty(&self, creds: StoredOAuthCredentials, last_disk_refresh_token: Option<String>) {
        let mut guard = self.cached.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some(CachedCredentials {
            creds,
            stamp: None,
            dirty: true,
            last_disk_refresh_token,
        });
    }

    fn store_clean_if_matching(&self, expected: &StoredOAuthCredentials, stamp: FileStamp) {
        let mut guard = self.cached.lock().unwrap_or_else(|e| e.into_inner());
        if guard
            .as_ref()
            .is_none_or(|c| c.creds.refresh_token == expected.refresh_token)
        {
            *guard = Some(CachedCredentials {
                creds: expected.clone(),
                stamp: Some(stamp),
                dirty: false,
                last_disk_refresh_token: None,
            });
        }
    }

    async fn load_from_disk(&self) -> Result<StoredOAuthCredentials, OpenAiCompatError> {
        let path = self.auth_file.clone();
        let loaded = tokio::task::spawn_blocking(move || read_credentials_blocking(&path))
            .await
            .map_err(|e| {
                OpenAiCompatError::TransientError(
                    Duration::from_secs(1),
                    format!("OAuth disk read task failed: {e}"),
                )
            })?
            .map_err(|e| OpenAiCompatError::AuthenticationError(format!("{e:#}")))?;

        let Some((creds, stamp)) = loaded else {
            return Err(self.credentials_not_found());
        };
        self.store_loaded(creds.clone(), stamp);
        Ok(creds)
    }

    async fn refresh_inner(
        &self,
        _in_proc: OwnedMutexGuard<()>,
        observed_access: Option<&str>,
        observed_refresh: Option<&str>,
        force_unauthorized: bool,
    ) -> Result<StoredOAuthCredentials, OpenAiCompatError> {
        let now = now_unix();

        // In-process singleflight: adopt if an earlier task in this process
        // already rotated past the token the caller observed.
        if let Some(adopted) = self.try_adopt_in_memory(observed_access, force_unauthorized, now) {
            return Ok(adopted);
        }

        let dirty_before_lock = self.dirty_snapshot();
        let auth_file = self.auth_file.clone();
        let lock_path = lock_path_for(&auth_file);
        let lock_timeout = self.lock_timeout;

        let (lock_file, disk_loaded, had_state_dir) = tokio::task::spawn_blocking(move || {
            let had_state_dir = state_dir_exists(&auth_file);
            let lock_file = acquire_refresh_lock_blocking(&lock_path, lock_timeout)?;
            let loaded = read_credentials_blocking(&auth_file)?;
            Ok::<_, anyhow::Error>((lock_file, loaded, had_state_dir))
        })
        .await
        .map_err(|e| {
            OpenAiCompatError::TransientError(
                Duration::from_secs(1),
                format!("OAuth lock task failed: {e}"),
            )
        })?
        .map_err(|e| OpenAiCompatError::TransientError(Duration::from_secs(2), format!("{e:#}")))?;

        let last_disk_refresh_token = match (&disk_loaded, &dirty_before_lock) {
            (Some((disk_creds, _)), _) => Some(disk_creds.refresh_token.clone()),
            (None, Some(dirty)) => dirty.last_disk_refresh_token.clone(),
            (None, None) => None,
        };
        let (base_creds, adoptable_from_disk) = match (dirty_before_lock, disk_loaded) {
            (Some(dirty), Some((disk_creds, disk_stamp))) => {
                if dirty.is_superseded_by(&disk_creds) {
                    self.store_clean(disk_creds.clone(), disk_stamp);
                    (disk_creds, Some(disk_stamp))
                } else {
                    (dirty.creds, None)
                }
            }
            (Some(dirty), None) if !had_state_dir => (dirty.creds, None),
            (None, Some((disk_creds, disk_stamp))) => (disk_creds, Some(disk_stamp)),
            (_, None) => {
                drop(lock_file);
                self.clear_cached();
                return Err(self.credentials_not_found());
            }
        };

        // Cross-process compare-and-adopt: if another process already rotated
        // the file while we waited for flock, adopt its pair without spending
        // the single-use refresh token a second time.
        if let Some(disk_stamp) = adoptable_from_disk
            && should_adopt_disk(
                &base_creds,
                observed_access,
                observed_refresh,
                force_unauthorized,
                now,
            )
        {
            tracing::debug!(
                "{}Adopting OpenAI OAuth token already rotated on disk",
                crate::ai::get_log_prefix()
            );
            self.store_clean(base_creds.clone(), disk_stamp);
            drop(lock_file);
            return Ok(base_creds);
        }

        let grant_fp = sha256_hex(&base_creds.refresh_token);
        if self.is_dead_grant(&grant_fp) {
            drop(lock_file);
            return Err(OpenAiCompatError::AuthenticationError(format!(
                "OpenAI OAuth refresh token in {} was already rejected; \
                 run `sashiko auth login` (or `chassis auth login`) to sign in again.",
                self.auth_file.display()
            )));
        }

        let effective_token_url = if self.token_url == DEFAULT_OAUTH_TOKEN_URL
            && let Some(saved_url) = base_creds
                .token_url
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
        {
            validate_oauth_endpoint_url(saved_url, "stored OpenAI OAuth token_url")
                .map_err(|e| OpenAiCompatError::AuthenticationError(format!("{e:#}")))?;
            saved_url
        } else {
            self.token_url.as_str()
        };

        let mut updated = match refresh_oauth_http(
            &self.http,
            effective_token_url,
            &self.client_id,
            &base_creds,
        )
        .await
        {
            Ok(updated) => updated,
            Err(RefreshFailure::Permanent(msg)) => {
                self.mark_dead_grant(grant_fp);
                drop(lock_file);
                return Err(OpenAiCompatError::AuthenticationError(msg));
            }
            Err(RefreshFailure::Other(err)) => {
                drop(lock_file);
                return Err(err);
            }
        };
        updated.token_url = base_creds.token_url.clone();

        // Commit rotated single-use credentials to memory BEFORE touching disk
        // so a write error or abrupt teardown never loses the rotated grant.
        self.store_dirty(updated.clone(), last_disk_refresh_token);

        let auth_file = self.auth_file.clone();
        let to_write = updated.clone();
        let write_res = tokio::task::spawn_blocking(move || {
            let res = write_credentials_atomic_blocking(&auth_file, &to_write);
            drop(lock_file);
            res
        })
        .await;

        match write_res {
            Ok(Ok(stamp)) => {
                self.store_clean(updated.clone(), stamp);
            }
            Ok(Err(e)) => {
                tracing::warn!(
                    "{}Refreshed OpenAI OAuth token in memory, but persisting to {} failed \
                     (keeping rotated grant in memory and will retry): {e:#}",
                    crate::ai::get_log_prefix(),
                    self.auth_file.display()
                );
            }
            Err(e) => {
                tracing::warn!(
                    "{}OAuth atomic write worker failed after in-memory rotation ({e}); \
                     keeping rotated grant in memory",
                    crate::ai::get_log_prefix()
                );
            }
        }

        Ok(updated)
    }

    fn try_adopt_in_memory(
        &self,
        observed_access: Option<&str>,
        force_unauthorized: bool,
        now_unix: i64,
    ) -> Option<StoredOAuthCredentials> {
        let disk_stamp = file_stamp(&self.auth_file);
        let guard = self.cached.lock().unwrap_or_else(|e| e.into_inner());
        let entry = guard.as_ref()?;
        if !entry.dirty && (disk_stamp.is_none() || entry.stamp != disk_stamp) {
            return None;
        }
        let skew = if force_unauthorized {
            0
        } else {
            ACCESS_TOKEN_REFRESH_SKEW_SECS
        };
        if entry.creds.is_expiring(now_unix, skew) {
            return None;
        }
        if let Some(obs) = observed_access
            && entry.creds.access_token == obs
        {
            return None;
        }
        Some(entry.creds.clone())
    }

    fn is_dead_grant(&self, fingerprint: &str) -> bool {
        self.dead_refresh_fingerprints
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(fingerprint)
    }

    fn mark_dead_grant(&self, fingerprint: String) {
        self.dead_refresh_fingerprints
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(fingerprint);
    }
}

fn should_adopt_disk(
    disk: &StoredOAuthCredentials,
    observed_access: Option<&str>,
    observed_refresh: Option<&str>,
    force_unauthorized: bool,
    now_unix: i64,
) -> bool {
    if force_unauthorized {
        return observed_access.is_some_and(|obs| disk.access_token != obs)
            && !disk.is_expiring(now_unix, 0);
    }
    if disk.is_expiring(now_unix, ACCESS_TOKEN_REFRESH_SKEW_SECS) {
        return false;
    }
    let refresh_changed = observed_refresh.is_some_and(|obs| disk.refresh_token != obs);
    let access_changed = observed_access.is_some_and(|obs| disk.access_token != obs);
    refresh_changed || access_changed || (observed_access.is_none() && observed_refresh.is_none())
}

enum RefreshFailure {
    Permanent(String),
    Other(OpenAiCompatError),
}

async fn refresh_oauth_http(
    http: &Client,
    token_url: &str,
    client_id: &str,
    current: &StoredOAuthCredentials,
) -> std::result::Result<StoredOAuthCredentials, RefreshFailure> {
    let payload = serde_json::json!({
        "client_id": client_id,
        "grant_type": "refresh_token",
        "refresh_token": current.refresh_token.trim(),
    });
    let res = http
        .post(token_url)
        .header("Content-Type", "application/json")
        .header("Accept", "application/json")
        .json(&payload)
        .send()
        .await
        .map_err(|e| {
            let msg = redact_secret(&format!("{e:#}"));
            RefreshFailure::Other(OpenAiCompatError::TransientError(
                Duration::from_secs(10),
                format!("OpenAI OAuth refresh transport error: {msg}"),
            ))
        })?;

    let status = res.status();
    let retry_after = res
        .headers()
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|h| h.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map(Duration::from_secs);
    let raw = read_bounded_body(res, MAX_OAUTH_RESPONSE_BYTES)
        .await
        .map_err(RefreshFailure::Other)?;

    if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
        return Err(RefreshFailure::Other(OpenAiCompatError::RateLimitExceeded(
            retry_after.unwrap_or(Duration::from_secs(60)),
        )));
    }
    if status.is_server_error() {
        let summary = summarize_oauth_error(&raw);
        return Err(RefreshFailure::Other(OpenAiCompatError::TransientError(
            retry_after.unwrap_or(Duration::from_secs(10)),
            format!(
                "OpenAI OAuth token server HTTP {}: {summary}",
                status.as_u16()
            ),
        )));
    }
    if !status.is_success() {
        return Err(classify_oauth_rejection(status, &raw));
    }

    let payload: Value = serde_json::from_slice(&raw).map_err(|e| {
        RefreshFailure::Other(OpenAiCompatError::TransientError(
            Duration::from_secs(10),
            format!("OpenAI OAuth refresh returned invalid JSON: {e}"),
        ))
    })?;
    StoredOAuthCredentials::from_token_payload(&payload, Some(&current.refresh_token), now_unix())
        .map_err(|e| {
            RefreshFailure::Other(OpenAiCompatError::TransientError(
                Duration::from_secs(10),
                format!("{e:#}"),
            ))
        })
}

fn classify_oauth_rejection(status: reqwest::StatusCode, raw: &[u8]) -> RefreshFailure {
    let parsed = serde_json::from_slice::<Value>(raw).ok();
    let code = parsed
        .as_ref()
        .and_then(|v| {
            v["error"]["code"]
                .as_str()
                .or_else(|| v["error"]["type"].as_str())
                .or_else(|| v["error"].as_str())
        })
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let summary = summarize_oauth_error(raw);

    if code == "refresh_token_reused" {
        return RefreshFailure::Permanent(
            "OpenAI OAuth refresh token was already consumed by another client \
             (refresh_token_reused). Run `sashiko auth login` (or `chassis auth login`) \
             to establish a fresh OAuth grant."
                .to_string(),
        );
    }

    let is_permanent = matches!(
        code.as_str(),
        "invalid_grant"
            | "invalid_token"
            | "invalid_refresh_token"
            | "refresh_token_expired"
            | "refresh_token_invalidated"
    ) || status == reqwest::StatusCode::UNAUTHORIZED;

    let msg = format!(
        "OpenAI OAuth token refresh failed (HTTP {}): {summary}. \
         Run `sashiko auth login` (or `chassis auth login`) to re-authenticate.",
        status.as_u16()
    );
    if is_permanent {
        RefreshFailure::Permanent(msg)
    } else if matches!(status.as_u16(), 403 | 408 | 409) {
        RefreshFailure::Other(OpenAiCompatError::TransientError(
            Duration::from_secs(10),
            format!(
                "OpenAI OAuth token server HTTP {}: {summary}",
                status.as_u16()
            ),
        ))
    } else {
        RefreshFailure::Other(OpenAiCompatError::AuthenticationError(msg))
    }
}

pub(crate) fn summarize_oauth_error(raw: &[u8]) -> String {
    if let Ok(val) = serde_json::from_slice::<Value>(raw) {
        let detail = val["error"]["message"]
            .as_str()
            .or_else(|| val["error_description"].as_str())
            .or_else(|| val["error"].as_str())
            .or_else(|| val["message"].as_str());
        if let Some(detail) = detail.map(str::trim).filter(|s| !s.is_empty()) {
            let redacted = redact_secret(detail);
            return utf8_prefix(&redacted, MAX_ERROR_SUMMARY_BYTES).to_string();
        }
    }
    let text = String::from_utf8_lossy(raw);
    let redacted = redact_secret(text.trim());
    if redacted.is_empty() {
        "empty error body".to_string()
    } else {
        utf8_prefix(&redacted, MAX_ERROR_SUMMARY_BYTES).to_string()
    }
}

pub(crate) async fn read_bounded_body(
    mut res: reqwest::Response,
    max_bytes: usize,
) -> std::result::Result<Vec<u8>, OpenAiCompatError> {
    let mut out = Vec::new();
    while let Some(chunk) = res.chunk().await.map_err(|e| {
        OpenAiCompatError::TransientError(
            Duration::from_secs(10),
            format!(
                "Failed to read OAuth HTTP body: {}",
                redact_secret(&format!("{e:#}"))
            ),
        )
    })? {
        if out.len().saturating_add(chunk.len()) > max_bytes {
            return Err(OpenAiCompatError::ApiError(
                reqwest::StatusCode::BAD_GATEWAY,
                format!("OAuth response exceeded {max_bytes} byte safety limit"),
            ));
        }
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}

pub(crate) fn build_oauth_http_client(timeout_secs: u64) -> Result<Client> {
    reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .user_agent(format!("sashiko/{}", env!("CARGO_PKG_VERSION")))
        .timeout(Duration::from_secs(timeout_secs))
        .build()
        .context("Failed to build OAuth HTTP client")
}

pub(crate) fn now_unix() -> i64 {
    chrono::Utc::now().timestamp()
}

pub(crate) fn sha256_hex(input: &str) -> String {
    let digest = Sha256::digest(input.as_bytes());
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

pub(crate) fn mask_identifier(id: &str) -> String {
    let trimmed = id.trim();
    let chars: Vec<char> = trimmed.chars().collect();
    if chars.len() <= 8 {
        "***".to_string()
    } else {
        let head: String = chars[..4].iter().collect();
        let tail: String = chars[chars.len() - 4..].iter().collect();
        format!("{head}...{tail}")
    }
}

/// Fills `len` cryptographically random bytes from `/dev/urandom`, falling
/// back to OS-seeded v4 UUID blocks if `/dev/urandom` is unavailable.
pub(crate) fn random_bytes(len: usize) -> Vec<u8> {
    use std::io::Read;
    let mut buf = vec![0u8; len];
    if let Ok(mut f) = File::open("/dev/urandom")
        && f.read_exact(&mut buf).is_ok()
    {
        return buf;
    }
    for chunk in buf.chunks_mut(16) {
        let u = uuid::Uuid::new_v4();
        let src = u.as_bytes();
        chunk.copy_from_slice(&src[..chunk.len()]);
    }
    buf
}

const B64URL_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

pub(crate) fn encode_b64url(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64URL_ALPHABET[((triple >> 18) & 0x3f) as usize] as char);
        out.push(B64URL_ALPHABET[((triple >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(B64URL_ALPHABET[((triple >> 6) & 0x3f) as usize] as char);
        }
        if chunk.len() > 2 {
            out.push(B64URL_ALPHABET[(triple & 0x3f) as usize] as char);
        }
    }
    out
}

pub(crate) fn decode_b64url(input: &str) -> Result<Vec<u8>> {
    let trimmed = input.trim().trim_end_matches('=');
    let rem = trimmed.len() % 4;
    if rem == 1 {
        bail!("Invalid base64url length");
    }
    let mut out = Vec::with_capacity(trimmed.len() * 3 / 4);
    let mut acc = 0u32;
    let mut bits = 0u32;
    for byte in trimmed.bytes() {
        let val = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'-' | b'+' => 62,
            b'_' | b'/' => 63,
            _ => bail!("Invalid base64url byte"),
        } as u32;
        acc = (acc << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((acc >> bits) & 0xff) as u8);
        }
    }
    Ok(out)
}

pub(crate) fn form_urlencode(pairs: &[(&str, &str)]) -> String {
    let mut out = String::new();
    for (idx, (k, v)) in pairs.iter().enumerate() {
        if idx > 0 {
            out.push('&');
        }
        percent_encode_into(&mut out, k);
        out.push('=');
        percent_encode_into(&mut out, v);
    }
    out
}

fn percent_encode_into(out: &mut String, s: &str) {
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            use std::fmt::Write as _;
            let _ = write!(out, "%{b:02X}");
        }
    }
}
