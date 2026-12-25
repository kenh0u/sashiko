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
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex, Weak};
use std::time::{Duration, Instant, SystemTime};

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
    let raw = path.to_string_lossy();
    if raw == "~"
        && let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty())
    {
        return PathBuf::from(home);
    }
    if let Some(rest) = raw.strip_prefix("~/")
        && let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty())
    {
        return Path::new(&home).join(rest);
    }
    path.to_path_buf()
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
    let mut os = auth_file.as_os_str().to_os_string();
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
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create directory {}", parent.display()))?;
        set_mode(parent, 0o700);
    }
    Ok(())
}

pub(crate) fn acquire_lock_file_blocking(lock_path: &Path, timeout: Duration) -> Result<File> {
    ensure_private_parent(lock_path)?;
    let mut opts = OpenOptions::new();
    opts.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let file = opts
        .open(lock_path)
        .with_context(|| format!("Failed to open OAuth lock file {}", lock_path.display()))?;
    set_mode(lock_path, 0o600);
    let deadline = Instant::now() + timeout;
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(file),
            Err(std::fs::TryLockError::WouldBlock) if Instant::now() < deadline => {
                std::thread::sleep(LOCK_POLL_INTERVAL);
            }
            Err(std::fs::TryLockError::WouldBlock) => {
                bail!(
                    "Timed out after {}s waiting for OAuth lock {}",
                    timeout.as_secs(),
                    lock_path.display()
                );
            }
            Err(std::fs::TryLockError::Error(err)) => {
                return Err(err).with_context(|| {
                    format!("Failed to lock OAuth lock file {}", lock_path.display())
                });
            }
        }
    }
}

pub(crate) fn write_credentials_atomic_blocking(
    path: &Path,
    creds: &StoredOAuthCredentials,
) -> Result<FileStamp> {
    ensure_private_parent(path)?;
    let mut payload = serde_json::to_vec_pretty(creds)?;
    payload.push(b'\n');

    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("openai-oauth.json");
    let nonce = encode_b64url(&random_bytes(8));
    let tmp_path = path.with_file_name(format!(".{file_name}.tmp.{nonce}"));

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
        std::fs::rename(&tmp_path, path).with_context(|| {
            format!("Failed to atomically replace OAuth file {}", path.display())
        })?;
        set_mode(path, 0o600);
        Ok(())
    })();
    if write_result.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
    write_result?;
    file_stamp(path).context("OAuth credential file disappeared immediately after write")
}

/// Atomically writes `creds` to `path` with `0600` permissions (`fsync` +
/// sibling rename).
pub fn save_credentials_atomic(path: &Path, creds: &StoredOAuthCredentials) -> Result<()> {
    write_credentials_atomic_blocking(path, creds).map(|_| ())
}

pub(crate) fn read_credentials_blocking(
    path: &Path,
) -> Result<Option<(StoredOAuthCredentials, FileStamp)>> {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err)
                .with_context(|| format!("Failed to read OAuth file {}", path.display()));
        }
    };
    let stamp = file_stamp(path).unwrap_or(FileStamp {
        modified: None,
        len: bytes.len() as u64,
    });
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
static MANAGERS: LazyLock<Mutex<HashMap<ManagerKey, Weak<OpenAiOAuthManager>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Manages an OpenAI OAuth token store with in-process caching and cross-process
/// serialized refresh rotation.
pub struct OpenAiOAuthManager {
    auth_file: PathBuf,
    token_url: String,
    client_id: String,
    http: Client,
    cached: Mutex<Option<(StoredOAuthCredentials, FileStamp)>>,
    dead_refresh_fingerprints: Mutex<HashSet<String>>,
    refresh_mutex: tokio::sync::Mutex<()>,
}

impl fmt::Debug for OpenAiOAuthManager {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAiOAuthManager")
            .field("auth_file", &self.auth_file)
            .field("token_url", &self.token_url)
            .field("client_id", &self.client_id)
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

    /// Returns a process-shared manager for `(auth_file, token_url, client_id)`.
    pub fn shared_with_endpoint(
        auth_file: PathBuf,
        token_url: String,
        client_id: String,
    ) -> Result<Arc<Self>> {
        let key = (auth_file.clone(), token_url.clone(), client_id.clone());
        let mut map = MANAGERS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = map.get(&key).and_then(Weak::upgrade) {
            return Ok(existing);
        }
        let manager = Arc::new(Self::new_unshared(auth_file, token_url, client_id)?);
        map.retain(|_, weak| weak.strong_count() > 0);
        map.insert(key, Arc::downgrade(&manager));
        Ok(manager)
    }

    /// Builds an isolated manager instance (used internally and by multi-peer
    /// concurrency tests simulating separate processes in one test binary).
    pub fn new_unshared(auth_file: PathBuf, token_url: String, client_id: String) -> Result<Self> {
        let http = build_oauth_http_client(REFRESH_HTTP_TIMEOUT_SECS)?;
        Ok(Self {
            auth_file,
            token_url,
            client_id,
            http,
            cached: Mutex::new(None),
            dead_refresh_fingerprints: Mutex::new(HashSet::new()),
            refresh_mutex: tokio::sync::Mutex::new(()),
        })
    }

    pub fn auth_file(&self) -> &Path {
        &self.auth_file
    }

    /// Resolves valid request headers, refreshing proactively when within
    /// [`ACCESS_TOKEN_REFRESH_SKEW_SECS`] of expiry and hot-reloading when the
    /// on-disk file changed externally.
    pub async fn resolve_auth(&self) -> Result<ResolvedOAuthAuth, OpenAiCompatError> {
        let now = now_unix();
        let disk_stamp = file_stamp(&self.auth_file);
        if let Some(creds) = self.cached_if_fresh(disk_stamp, now, ACCESS_TOKEN_REFRESH_SKEW_SECS) {
            return creds.to_request_headers();
        }

        let loaded = self.load_from_disk().await?;
        if !loaded.is_expiring(now, ACCESS_TOKEN_REFRESH_SKEW_SECS) {
            return loaded.to_request_headers();
        }
        let refreshed = self
            .refresh_serialized(
                Some(&loaded.access_token),
                Some(&loaded.refresh_token),
                false,
            )
            .await?;
        refreshed.to_request_headers()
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

    fn cached_if_fresh(
        &self,
        disk_stamp: Option<FileStamp>,
        now_unix: i64,
        skew_secs: i64,
    ) -> Option<StoredOAuthCredentials> {
        let disk_stamp = disk_stamp?;
        let guard = self.cached.lock().unwrap_or_else(|e| e.into_inner());
        let (creds, cached_stamp) = guard.as_ref()?;
        (*cached_stamp == disk_stamp && !creds.is_expiring(now_unix, skew_secs))
            .then(|| creds.clone())
    }

    fn store_cached(&self, creds: StoredOAuthCredentials, stamp: FileStamp) {
        let mut guard = self.cached.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some((creds, stamp));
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
            return Err(OpenAiCompatError::AuthenticationError(format!(
                "OpenAI subscription OAuth credentials not found at {}. \
                 Run `sashiko auth login` (or `chassis auth login`) first.",
                self.auth_file.display()
            )));
        };
        self.store_cached(creds.clone(), stamp);
        Ok(creds)
    }

    async fn refresh_serialized(
        &self,
        observed_access: Option<&str>,
        observed_refresh: Option<&str>,
        force_unauthorized: bool,
    ) -> Result<StoredOAuthCredentials, OpenAiCompatError> {
        let _in_proc = self.refresh_mutex.lock().await;
        let now = now_unix();

        // In-process singleflight: adopt if an earlier task in this process
        // already rotated past the token the caller observed.
        if let Some(adopted) = self.try_adopt_in_memory(observed_access, force_unauthorized, now) {
            return Ok(adopted);
        }

        let auth_file = self.auth_file.clone();
        let lock_path = lock_path_for(&auth_file);
        let (lock_file, disk_creds, disk_stamp) = tokio::task::spawn_blocking(move || {
            let lock_file = acquire_lock_file_blocking(&lock_path, LOCK_ACQUIRE_TIMEOUT)?;
            let loaded = read_credentials_blocking(&auth_file)?;
            Ok::<_, anyhow::Error>((lock_file, loaded))
        })
        .await
        .map_err(|e| {
            OpenAiCompatError::TransientError(
                Duration::from_secs(1),
                format!("OAuth lock task failed: {e}"),
            )
        })?
        .map_err(|e| OpenAiCompatError::TransientError(Duration::from_secs(2), format!("{e:#}")))
        .and_then(|(lock_file, loaded)| match loaded {
            Some((creds, stamp)) => Ok((lock_file, creds, stamp)),
            None => Err(OpenAiCompatError::AuthenticationError(format!(
                "OpenAI subscription OAuth credentials not found at {}. \
                 Run `sashiko auth login` (or `chassis auth login`) first.",
                self.auth_file.display()
            ))),
        })?;

        // Cross-process compare-and-adopt: if another process already rotated
        // the file while we waited for flock, adopt its pair without spending
        // the single-use refresh token a second time.
        if should_adopt_disk(
            &disk_creds,
            observed_access,
            observed_refresh,
            force_unauthorized,
            now,
        ) {
            tracing::debug!(
                "{}Adopting OpenAI OAuth token already rotated on disk",
                crate::ai::get_log_prefix()
            );
            self.store_cached(disk_creds.clone(), disk_stamp);
            drop(lock_file);
            return Ok(disk_creds);
        }

        let grant_fp = sha256_hex(&disk_creds.refresh_token);
        if self.is_dead_grant(&grant_fp) {
            drop(lock_file);
            return Err(OpenAiCompatError::AuthenticationError(format!(
                "OpenAI OAuth refresh token in {} was already rejected; \
                 run `sashiko auth login` (or `chassis auth login`) to sign in again.",
                self.auth_file.display()
            )));
        }

        let updated =
            match refresh_oauth_http(&self.http, &self.token_url, &self.client_id, &disk_creds)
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

        let auth_file = self.auth_file.clone();
        let to_write = updated.clone();
        let write_res = tokio::task::spawn_blocking(move || {
            let stamp = write_credentials_atomic_blocking(&auth_file, &to_write)?;
            drop(lock_file);
            Ok::<_, anyhow::Error>(stamp)
        })
        .await;

        let new_stamp = match write_res {
            Ok(Ok(stamp)) => stamp,
            Ok(Err(e)) => {
                return Err(OpenAiCompatError::AuthenticationError(format!(
                    "Refreshed OpenAI OAuth token could not be persisted: {e:#}"
                )));
            }
            Err(e) => {
                return Err(OpenAiCompatError::TransientError(
                    Duration::from_secs(1),
                    format!("OAuth atomic write task panicked: {e}"),
                ));
            }
        };

        self.store_cached(updated.clone(), new_stamp);
        Ok(updated)
    }

    fn try_adopt_in_memory(
        &self,
        observed_access: Option<&str>,
        force_unauthorized: bool,
        now_unix: i64,
    ) -> Option<StoredOAuthCredentials> {
        let disk_stamp = file_stamp(&self.auth_file)?;
        let guard = self.cached.lock().unwrap_or_else(|e| e.into_inner());
        let (creds, cached_stamp) = guard.as_ref()?;
        if *cached_stamp != disk_stamp {
            return None;
        }
        let skew = if force_unauthorized {
            0
        } else {
            ACCESS_TOKEN_REFRESH_SKEW_SECS
        };
        if creds.is_expiring(now_unix, skew) {
            return None;
        }
        if let Some(obs) = observed_access
            && creds.access_token == obs
        {
            return None;
        }
        Some(creds.clone())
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
    let body = form_urlencode(&[
        ("grant_type", "refresh_token"),
        ("client_id", client_id),
        ("refresh_token", current.refresh_token.trim()),
    ]);
    let res = http
        .post(token_url)
        .header("Content-Type", "application/x-www-form-urlencoded")
        .header("Accept", "application/json")
        .body(body)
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
    ) || matches!(status.as_u16(), 401 | 403);

    let msg = format!(
        "OpenAI OAuth token refresh failed (HTTP {}): {summary}. \
         Run `sashiko auth login` (or `chassis auth login`) to re-authenticate.",
        status.as_u16()
    );
    if is_permanent {
        RefreshFailure::Permanent(msg)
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
