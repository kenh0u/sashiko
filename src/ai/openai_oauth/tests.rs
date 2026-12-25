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

use super::flows::{generate_pkce_s256, validate_callback_query};
use super::*;
use serde_json::json;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

pub(crate) fn mint_fake_jwt(account_id: &str, residency: Option<&str>, exp: i64) -> String {
    let header = encode_b64url(br#"{"alg":"RS256","typ":"JWT"}"#);
    let mut auth = json!({
        "chatgpt_account_id": account_id,
    });
    if let Some(res) = residency {
        auth["chatgpt_data_residency"] = json!(res);
    }
    let payload = encode_b64url(
        json!({
            "exp": exp,
            "https://api.openai.com/auth": auth,
        })
        .to_string()
        .as_bytes(),
    );
    let sig = encode_b64url(b"signature");
    format!("{header}.{payload}.{sig}")
}

async fn read_http_request(sock: &mut tokio::net::TcpStream) -> (String, String) {
    let mut buf = vec![0u8; 32768];
    let mut n = 0;
    loop {
        let got = sock.read(&mut buf[n..]).await.unwrap();
        if got == 0 {
            break;
        }
        n += got;
        let text = String::from_utf8_lossy(&buf[..n]);
        if let Some((head, tail)) = text.split_once("\r\n\r\n") {
            let content_len = head
                .lines()
                .find_map(|line| {
                    let (k, v) = line.split_once(':')?;
                    k.eq_ignore_ascii_case("content-length")
                        .then(|| v.trim().parse::<usize>().ok())
                        .flatten()
                })
                .unwrap_or(0);
            if tail.len() >= content_len {
                let first_line = head.lines().next().unwrap_or("").to_string();
                return (first_line, tail[..content_len].to_string());
            }
        }
    }
    (String::new(), String::new())
}

async fn write_json_reply(sock: &mut tokio::net::TcpStream, status: u16, body: &Value) {
    let bytes = body.to_string();
    let resp = format!(
        "HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{bytes}",
        bytes.len()
    );
    sock.write_all(resp.as_bytes()).await.unwrap();
    sock.shutdown().await.unwrap();
}

#[test]
fn b64url_round_trips_arbitrary_lengths() {
    for len in 0..=35 {
        let input: Vec<u8> = (0..len).map(|i| (i * 37 + 11) as u8).collect();
        let encoded = encode_b64url(&input);
        assert!(!encoded.contains('='));
        assert_eq!(decode_b64url(&encoded).unwrap(), input);
    }
}

#[test]
fn jwt_claims_extract_account_residency_and_exp() {
    let token = mint_fake_jwt("acct_workspace_42", Some("eu"), 1_900_000_000);
    let claims = parse_jwt_claims(&token);
    assert_eq!(claims.exp, Some(1_900_000_000));
    assert_eq!(claims.account_id.as_deref(), Some("acct_workspace_42"));
    assert_eq!(claims.residency.as_deref(), Some("eu"));

    // Opaque or malformed strings yield empty claims without failing.
    assert_eq!(parse_jwt_claims("not-a-jwt"), JwtAuthClaims::default());
}

#[test]
fn debug_output_never_exposes_raw_tokens() {
    let creds = StoredOAuthCredentials {
        version: 1,
        access_token: "secret_access_value".to_string(),
        refresh_token: "secret_refresh_value".to_string(),
        expires_at: Some(12345),
        account_id: Some("acct_1234567890".to_string()),
        residency: None,
        last_refresh: None,
    };
    let dbg = format!("{creds:?}");
    assert!(!dbg.contains("secret_access_value"));
    assert!(!dbg.contains("secret_refresh_value"));
    assert!(!dbg.contains("acct_1234567890"));
}

#[test]
fn atomic_write_creates_0600_file_and_status_stays_read_only() {
    let dir = tempfile::tempdir().unwrap();
    let auth_file = dir.path().join("state").join("openai-oauth.json");

    // Status on a missing file must not create parent dirs or lock files.
    let missing = inspect_status(&auth_file);
    assert!(!missing.exists);
    assert!(!auth_file.parent().unwrap().exists());

    let exp = now_unix() + 3600;
    let creds = StoredOAuthCredentials {
        version: 1,
        access_token: mint_fake_jwt("acct_test_123456", Some("us"), exp),
        refresh_token: "rt_initial".to_string(),
        expires_at: Some(exp),
        account_id: Some("acct_test_123456".to_string()),
        residency: Some("us".to_string()),
        last_refresh: Some("2026-12-25T00:00:00Z".to_string()),
    };
    write_credentials_atomic_blocking(&auth_file, &creds).unwrap();

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let file_mode = std::fs::metadata(&auth_file).unwrap().permissions().mode() & 0o777;
        let dir_mode = std::fs::metadata(auth_file.parent().unwrap())
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(file_mode, 0o600);
        assert_eq!(dir_mode, 0o700);
    }

    let report = inspect_status(&auth_file);
    assert!(report.exists && report.valid && !report.expired);
    assert_eq!(report.residency.as_deref(), Some("us"));
    assert!(!lock_path_for(&auth_file).exists());
}

#[test]
fn pkce_and_callback_validation_enforce_constant_time_state() {
    let pkce = generate_pkce_s256();
    assert!(pkce.verifier.len() >= 43);
    assert_ne!(pkce.verifier, pkce.challenge);

    let err = validate_callback_query("code=abc&state=wrong", "expected_state").unwrap_err();
    assert!(err.to_string().contains("state mismatch"));

    let denied = validate_callback_query("error=access_denied&state=good", "good").unwrap_err();
    assert!(denied.to_string().contains("access_denied"));

    let code = validate_callback_query("code=auth_code_123&state=good", "good").unwrap();
    assert_eq!(code, "auth_code_123");
}

/// Simulates single-use refresh token rotation under heavy parallel contention
/// across both multiple tasks in one manager AND independent manager instances
/// (standing in for sibling OS processes sharing `<oauth_file>.lock`).
///
/// The mock token server rejects any replayed refresh token with HTTP 400
/// `refresh_token_reused`. Every caller must succeed, and the server must see
/// strictly 1 refresh POST.
#[tokio::test]
async fn concurrent_single_use_refresh_rotates_once_and_peers_adopt() {
    let dir = tempfile::tempdir().unwrap();
    let auth_file = dir.path().join("openai-oauth.json");

    let expired_at = now_unix() - 30;
    let initial = StoredOAuthCredentials {
        version: 1,
        access_token: mint_fake_jwt("acct_concurrent", Some("us"), expired_at),
        refresh_token: "rt_gen_0".to_string(),
        expires_at: Some(expired_at),
        account_id: Some("acct_concurrent".to_string()),
        residency: Some("us".to_string()),
        last_refresh: None,
    };
    write_credentials_atomic_blocking(&auth_file, &initial).unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let refresh_calls = Arc::new(AtomicUsize::new(0));
    let calls_srv = refresh_calls.clone();

    let fresh_exp = now_unix() + 3600;
    let rotated_jwt = mint_fake_jwt("acct_concurrent", Some("us"), fresh_exp);
    let rotated_jwt_srv = rotated_jwt.clone();

    tokio::spawn(async move {
        let active_rt = Mutex::new("rt_gen_0".to_string());
        while let Ok((mut sock, _)) = listener.accept().await {
            let (_line, body) = read_http_request(&mut sock).await;
            calls_srv.fetch_add(1, Ordering::SeqCst);
            // Hold the response briefly so concurrent peers pile up on both
            // the in-process mutex and the cross-instance file lock.
            tokio::time::sleep(Duration::from_millis(60)).await;
            let expected = active_rt.lock().unwrap().clone();
            if body.contains(&format!("refresh_token={expected}")) {
                *active_rt.lock().unwrap() = "rt_gen_1".to_string();
                write_json_reply(
                    &mut sock,
                    200,
                    &json!({
                        "access_token": rotated_jwt_srv,
                        "refresh_token": "rt_gen_1",
                        "expires_in": 3600,
                    }),
                )
                .await;
            } else {
                write_json_reply(
                    &mut sock,
                    400,
                    &json!({
                        "error": {
                            "code": "refresh_token_reused",
                            "message": "refresh token already consumed"
                        }
                    }),
                )
                .await;
            }
        }
    });

    let token_url = format!("http://{addr}/oauth/token");
    let mgr_a = Arc::new(
        OpenAiOAuthManager::new_unshared(
            auth_file.clone(),
            token_url.clone(),
            CODEX_OAUTH_CLIENT_ID.to_string(),
        )
        .unwrap(),
    );
    let mgr_b = Arc::new(
        OpenAiOAuthManager::new_unshared(
            auth_file.clone(),
            token_url,
            CODEX_OAUTH_CLIENT_ID.to_string(),
        )
        .unwrap(),
    );

    let mut handles = Vec::new();
    for idx in 0..8 {
        let mgr = if idx % 2 == 0 {
            mgr_a.clone()
        } else {
            mgr_b.clone()
        };
        handles.push(tokio::spawn(async move { mgr.resolve_auth().await }));
    }

    for h in handles {
        let resolved = h.await.unwrap().expect("every concurrent caller adopts");
        assert_eq!(resolved.access_token, rotated_jwt);
        assert_eq!(
            resolved
                .headers
                .get("chatgpt-account-id")
                .and_then(|v| v.to_str().ok()),
            Some("acct_concurrent")
        );
        assert_eq!(
            resolved
                .headers
                .get("x-openai-internal-codex-residency")
                .and_then(|v| v.to_str().ok()),
            Some("us")
        );
    }

    assert_eq!(
        refresh_calls.load(Ordering::SeqCst),
        1,
        "exactly one refresh HTTP POST must occur across all concurrent callers"
    );
    let (disk, _) = read_credentials_blocking(&auth_file).unwrap().unwrap();
    assert_eq!(disk.refresh_token, "rt_gen_1");
    assert_eq!(disk.access_token, rotated_jwt);
}

#[tokio::test]
async fn refresh_429_is_rate_limit_while_reused_grant_is_memoized_until_relogin() {
    let dir = tempfile::tempdir().unwrap();
    let auth_file = dir.path().join("openai-oauth.json");
    let expired_at = now_unix() - 10;
    let initial = StoredOAuthCredentials {
        version: 1,
        access_token: mint_fake_jwt("acct_err", None, expired_at),
        refresh_token: "rt_dead".to_string(),
        expires_at: Some(expired_at),
        account_id: None,
        residency: None,
        last_refresh: None,
    };
    write_credentials_atomic_blocking(&auth_file, &initial).unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_srv = hits.clone();

    tokio::spawn(async move {
        // 1st hit: 429 rate limit
        let (mut s1, _) = listener.accept().await.unwrap();
        let _ = read_http_request(&mut s1).await;
        hits_srv.fetch_add(1, Ordering::SeqCst);
        write_json_reply(&mut s1, 429, &json!({"error": "rate_limit"})).await;

        // 2nd hit: permanent refresh_token_reused
        let (mut s2, _) = listener.accept().await.unwrap();
        let _ = read_http_request(&mut s2).await;
        hits_srv.fetch_add(1, Ordering::SeqCst);
        write_json_reply(
            &mut s2,
            400,
            &json!({"error": {"code": "refresh_token_reused", "message": "used"}}),
        )
        .await;
    });

    let mgr = OpenAiOAuthManager::new_unshared(
        auth_file.clone(),
        format!("http://{addr}/oauth/token"),
        CODEX_OAUTH_CLIENT_ID.to_string(),
    )
    .unwrap();

    // 1st call: 429 must surface as RateLimitExceeded and NOT poison the grant.
    let err1 = mgr.resolve_auth().await.unwrap_err();
    assert!(matches!(err1, OpenAiCompatError::RateLimitExceeded(_)));

    // 2nd call: permanent rejection marks rt_dead.
    let err2 = mgr.resolve_auth().await.unwrap_err();
    assert!(matches!(err2, OpenAiCompatError::AuthenticationError(_)));
    assert!(err2.to_string().contains("refresh_token_reused"));
    assert_eq!(hits.load(Ordering::SeqCst), 2);

    // 3rd call with the same dead file on disk does NOT hammer the server again.
    let err3 = mgr.resolve_auth().await.unwrap_err();
    assert!(matches!(err3, OpenAiCompatError::AuthenticationError(_)));
    assert_eq!(hits.load(Ordering::SeqCst), 2);

    // Writing a fresh login to disk immediately unblocks the manager (hot-reload).
    let fresh_exp = now_unix() + 3600;
    let relogin = StoredOAuthCredentials {
        version: 1,
        access_token: mint_fake_jwt("acct_relogin", None, fresh_exp),
        refresh_token: "rt_brand_new".to_string(),
        expires_at: Some(fresh_exp),
        account_id: Some("acct_relogin".to_string()),
        residency: None,
        last_refresh: None,
    };
    write_credentials_atomic_blocking(&auth_file, &relogin).unwrap();
    let ok = mgr.resolve_auth().await.expect("hot-reloads fresh login");
    assert_eq!(ok.access_token, relogin.access_token);
}

#[tokio::test]
async fn device_code_login_polls_until_approved_and_saves_credentials() {
    let dir = tempfile::tempdir().unwrap();
    let auth_file = dir.path().join("device-oauth.json");

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let fresh_exp = now_unix() + 7200;
    let expected_jwt = mint_fake_jwt("acct_device_ok", Some("ap"), fresh_exp);
    let jwt_srv = expected_jwt.clone();

    tokio::spawn(async move {
        // 1: POST /api/accounts/deviceauth/usercode
        let (mut s1, _) = listener.accept().await.unwrap();
        let (line1, _) = read_http_request(&mut s1).await;
        assert!(line1.contains("/api/accounts/deviceauth/usercode"));
        write_json_reply(
            &mut s1,
            200,
            &json!({
                "device_auth_id": "dev_123",
                "user_code": "ABCD-EFGH",
                "interval": "1"
            }),
        )
        .await;

        // 2: First poll -> 403 pending
        let (mut s2, _) = listener.accept().await.unwrap();
        let (line2, _) = read_http_request(&mut s2).await;
        assert!(line2.contains("/api/accounts/deviceauth/token"));
        write_json_reply(&mut s2, 403, &json!({"status": "pending"})).await;

        // 3: Second poll -> 200 approved
        let (mut s3, _) = listener.accept().await.unwrap();
        let _ = read_http_request(&mut s3).await;
        write_json_reply(
            &mut s3,
            200,
            &json!({
                "authorization_code": "code_xyz",
                "code_verifier": "verifier_xyz"
            }),
        )
        .await;

        // 4: POST /oauth/token
        let (mut s4, _) = listener.accept().await.unwrap();
        let (line4, body4) = read_http_request(&mut s4).await;
        assert!(line4.contains("/oauth/token"));
        assert!(body4.contains("grant_type=authorization_code"));
        assert!(body4.contains("code=code_xyz"));
        assert!(body4.contains("code_verifier=verifier_xyz"));
        write_json_reply(
            &mut s4,
            200,
            &json!({
                "access_token": jwt_srv,
                "refresh_token": "rt_device_1",
                "expires_in": 7200
            }),
        )
        .await;
    });

    let mut opts = DeviceLoginOptions::new(auth_file.clone());
    opts.issuer = format!("http://{addr}");
    opts.poll_interval_override = Some(Duration::from_millis(10));

    let mut saw_code = String::new();
    let outcome = login_device_code(&opts, |prompt| {
        saw_code = prompt.user_code.clone();
    })
    .await
    .unwrap();

    assert_eq!(saw_code, "ABCD-EFGH");
    assert_eq!(outcome.flow, "device_code");
    let (saved, _) = read_credentials_blocking(&auth_file).unwrap().unwrap();
    assert_eq!(saved.access_token, expected_jwt);
    assert_eq!(saved.refresh_token, "rt_device_1");
    assert_eq!(saved.account_id.as_deref(), Some("acct_device_ok"));

    assert!(logout(&auth_file).await.unwrap());
    assert!(!auth_file.exists());
}
