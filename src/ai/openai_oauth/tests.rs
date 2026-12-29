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

async fn read_http_request_with_headers(
    sock: &mut tokio::net::TcpStream,
) -> (String, String, String) {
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
                return (
                    first_line,
                    head.to_string(),
                    tail[..content_len].to_string(),
                );
            }
        }
    }
    (String::new(), String::new(), String::new())
}

async fn read_http_request(sock: &mut tokio::net::TcpStream) -> (String, String) {
    let (line, _head, body) = read_http_request_with_headers(sock).await;
    (line, body)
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
        token_url: None,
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
        token_url: None,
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
        token_url: None,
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
            let (_line, head, body) = read_http_request_with_headers(&mut sock).await;
            assert!(
                head.to_ascii_lowercase()
                    .contains("content-type: application/json"),
                "refresh must post JSON matching codex-rs: {head}"
            );
            calls_srv.fetch_add(1, Ordering::SeqCst);
            // Hold the response briefly so concurrent peers pile up on both
            // the in-process mutex and the cross-instance file lock.
            tokio::time::sleep(Duration::from_millis(60)).await;
            let expected = active_rt.lock().unwrap().clone();
            let parsed: Value = serde_json::from_str(&body).unwrap_or_default();
            if parsed["grant_type"].as_str() == Some("refresh_token")
                && parsed["refresh_token"].as_str() == Some(expected.as_str())
            {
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
        token_url: None,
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
        token_url: None,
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

/// Holds back the first answer of [`single_use_token_server`].
#[derive(Clone, Default)]
struct HeldAnswer {
    /// Signalled once the server has consumed the first refresh token.
    consumed: Arc<tokio::sync::Notify>,
    /// Lets the first answer go out.
    release: Arc<tokio::sync::Notify>,
}

/// Token endpoint that rotates `rt_N` to `at_N+1` / `rt_N+1` and rejects any
/// other token as reused.  Returns its URL and the refresh tokens presented.
async fn single_use_token_server(
    expires_in: i64,
    held: Option<HeldAnswer>,
) -> (String, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/oauth/token", listener.local_addr().unwrap());
    let presented = Arc::new(Mutex::new(Vec::<String>::new()));
    let presented_srv = presented.clone();
    let generation = Arc::new(AtomicUsize::new(0));
    tokio::spawn(async move {
        while let Ok((mut sock, _)) = listener.accept().await {
            let (presented, generation, held) =
                (presented_srv.clone(), generation.clone(), held.clone());
            tokio::spawn(async move {
                let (_line, body) = read_http_request(&mut sock).await;
                let parsed: Value = serde_json::from_str(&body).unwrap_or_default();
                let token = parsed["refresh_token"].as_str().unwrap_or("").to_string();
                presented.lock().unwrap().push(token.clone());
                let current = generation.load(Ordering::SeqCst);
                if token != format!("rt_{current}") {
                    let reused = json!({"error": {"code": "refresh_token_reused"}});
                    write_json_reply(&mut sock, 400, &reused).await;
                    return;
                }
                let next = current + 1;
                generation.store(next, Ordering::SeqCst);
                if let Some(held) = held.filter(|_| current == 0) {
                    held.consumed.notify_one();
                    held.release.notified().await;
                }
                let rotated = json!({
                    "access_token": format!("at_{next}"),
                    "refresh_token": format!("rt_{next}"),
                    "expires_in": expires_in,
                });
                write_json_reply(&mut sock, 200, &rotated).await;
            });
        }
    });
    (url, presented)
}

/// The grant `at_0` / `rt_0`, already expired, saved at `auth_file`.
fn save_expired_grant(auth_file: &Path) {
    let initial = StoredOAuthCredentials {
        version: 1,
        access_token: "at_0".to_string(),
        refresh_token: "rt_0".to_string(),
        expires_at: Some(now_unix() - 30),
        account_id: None,
        residency: None,
        last_refresh: None,
        token_url: None,
    };
    write_credentials_atomic_blocking(auth_file, &initial).unwrap();
}

fn refresh_token_on_disk(auth_file: &Path) -> String {
    let (disk, _) = read_credentials_blocking(auth_file).unwrap().unwrap();
    disk.refresh_token
}

/// Drives `fut` the way a chassis session worker does: on a runtime built for
/// this one call and dropped, with everything spawned on it, on return.
fn block_on_one_shot_runtime<F: std::future::Future>(fut: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(fut)
}

/// R-1: A caller cancelled mid-refresh (`Esc`) takes its whole runtime down
/// with it.  The rotation must still finish, because the server has already
/// consumed the old refresh token by then.
#[tokio::test]
async fn mid_refresh_caller_runtime_teardown_persists_rotated_single_use_token() {
    let dir = tempfile::tempdir().unwrap();
    let auth_file = dir.path().join("cancel-oauth.json");
    save_expired_grant(&auth_file);
    let held = HeldAnswer::default();
    let (url, presented) = single_use_token_server(3600, Some(held.clone())).await;
    let mgr =
        OpenAiOAuthManager::new_unshared(auth_file.clone(), url, CODEX_OAUTH_CLIENT_ID.to_string())
            .unwrap();

    let (done_tx, done_rx) = tokio::sync::oneshot::channel();
    std::thread::spawn(move || {
        // Turn 1: cancelled once the server has consumed the token.
        block_on_one_shot_runtime(async {
            tokio::select! {
                _ = held.consumed.notified() => {}
                res = mgr.resolve_auth() => panic!("refresh answered too early: {res:?}"),
            }
        });
        held.release.notify_one();
        // Turn 2: a new runtime, as for the next prompt.
        let _ = done_tx.send(block_on_one_shot_runtime(mgr.resolve_auth()));
    });

    let resolved = done_rx
        .await
        .expect("worker thread must not panic")
        .expect("the next turn adopts the rotation the cancelled one started");
    assert_eq!(resolved.access_token, "at_1");
    assert_eq!(*presented.lock().unwrap(), ["rt_0"]);
    assert_eq!(refresh_token_on_disk(&auth_file), "rt_1");
}

/// s-1: Only the refresh that has been sent outlives an `Esc`.  The callers
/// cancelled while queueing behind it must not each spend a request timeout of
/// an unresponsive server before the next turn gets its answer.
#[tokio::test]
async fn cancelled_waiters_do_not_queue_requests_ahead_of_the_next_turn() {
    let dir = tempfile::tempdir().unwrap();
    let auth_file = dir.path().join("openai-oauth.json");
    save_expired_grant(&auth_file);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/oauth/token", listener.local_addr().unwrap());
    let requests = Arc::new(AtomicUsize::new(0));
    let sent = Arc::new(tokio::sync::Notify::new());
    let give_up = Arc::new(tokio::sync::Semaphore::new(0));
    tokio::spawn({
        let (requests, sent, give_up) = (requests.clone(), sent.clone(), give_up.clone());
        async move {
            while let Ok((mut sock, _)) = listener.accept().await {
                read_http_request(&mut sock).await;
                requests.fetch_add(1, Ordering::SeqCst);
                sent.notify_one();
                // Stands in for the request timeout.
                let _ = give_up.acquire().await.unwrap();
                write_json_reply(&mut sock, 503, &json!({})).await;
            }
        }
    });
    let mgr =
        OpenAiOAuthManager::new_unshared(auth_file.clone(), url, CODEX_OAUTH_CLIENT_ID.to_string())
            .unwrap();

    let (done_tx, done_rx) = tokio::sync::oneshot::channel();
    std::thread::spawn(move || {
        block_on_one_shot_runtime(async {
            tokio::select! {
                _ = sent.notified() => {}
                res = mgr.resolve_auth() => panic!("refresh answered too early: {res:?}"),
            }
        });
        for _ in 0..3 {
            block_on_one_shot_runtime(async {
                tokio::time::timeout(Duration::from_millis(100), mgr.resolve_auth())
                    .await
                    .expect_err("the first refresh is still running");
            });
        }
        let next_turn = block_on_one_shot_runtime(async {
            let mut next_turn = std::pin::pin!(mgr.resolve_auth());
            tokio::time::timeout(Duration::from_millis(100), &mut next_turn)
                .await
                .expect_err("the first refresh is still running");
            give_up.add_permits(1);
            next_turn.await
        });
        let _ = done_tx.send(next_turn);
    });

    let err = done_rx
        .await
        .expect("worker thread must not panic")
        .unwrap_err();
    assert!(
        matches!(&err, OpenAiCompatError::TransientError(..)),
        "{err:?}"
    );
    assert_eq!(
        requests.load(Ordering::SeqCst),
        2,
        "the refresh already sent and the one of the next turn"
    );
    assert_eq!(refresh_token_on_disk(&auth_file), "rt_0");
}

/// s-1: Saving a grant left in memory queues for the same turn, and each
/// attempt may wait out the file lock.
#[tokio::test]
async fn cancelled_waiters_leave_the_queue_with_and_without_an_unsaved_grant() {
    for unsaved in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let auth_file = dir.path().join("openai-oauth.json");
        save_expired_grant(&auth_file);
        let mgr = OpenAiOAuthManager::new_unshared(
            auth_file.clone(),
            "http://127.0.0.1:9/oauth/token".to_string(),
            CODEX_OAUTH_CLIENT_ID.to_string(),
        )
        .unwrap();
        if unsaved {
            let (creds, _) = read_credentials_blocking(&auth_file).unwrap().unwrap();
            mgr.core.store_dirty(creds, Some("rt_0".to_string()));
        }

        let running = mgr.core.refresh_mutex.lock().await;
        for _ in 0..3 {
            tokio::time::timeout(Duration::from_millis(50), mgr.resolve_auth())
                .await
                .expect_err("another refresh is running");
        }
        // The mutex is fair: with a waiter left, it would pass straight on.
        drop(running);
        assert!(
            mgr.core.refresh_mutex.try_lock().is_ok(),
            "a cancelled caller is still queued (unsaved grant: {unsaved})"
        );
    }
}

fn manager_with_lock_timeout(
    auth_file: &Path,
    token_url: &str,
    lock_timeout: Duration,
) -> OpenAiOAuthManager {
    OpenAiOAuthManager::with_lock_timeout(
        auth_file.to_path_buf(),
        token_url.to_string(),
        CODEX_OAUTH_CLIENT_ID.to_string(),
        lock_timeout,
    )
    .unwrap()
}

/// R-2: A peer process that runs out of patience waiting for the file lock
/// must not send the refresh token its peer is already exchanging.
#[tokio::test]
async fn lock_timeout_is_transient_and_never_replays_the_token_a_peer_is_spending() {
    let dir = tempfile::tempdir().unwrap();
    let auth_file = dir.path().join("openai-oauth.json");
    save_expired_grant(&auth_file);
    let held = HeldAnswer::default();
    let (url, presented) = single_use_token_server(3600, Some(held.clone())).await;

    // Separate managers stand in for separate processes: they share nothing
    // but the credential file and its lock file.
    let slow = Arc::new(manager_with_lock_timeout(
        &auth_file,
        &url,
        LOCK_ACQUIRE_TIMEOUT,
    ));
    let waiting = manager_with_lock_timeout(&auth_file, &url, Duration::from_millis(50));

    let refreshing = tokio::spawn({
        let slow = slow.clone();
        async move { slow.resolve_auth().await }
    });
    held.consumed.notified().await;

    let err = waiting.resolve_auth().await.unwrap_err();
    assert!(
        matches!(&err, OpenAiCompatError::TransientError(_, msg) if msg.contains("Timed out")),
        "{err:?}"
    );
    assert_eq!(*presented.lock().unwrap(), ["rt_0"]);

    held.release.notify_one();
    let refreshed = refreshing.await.unwrap().unwrap();
    assert_eq!(refreshed.access_token, "at_1");
    let retried = waiting.resolve_auth().await.expect("a retry adopts rt_1");
    assert_eq!(retried.access_token, "at_1");
    assert_eq!(*presented.lock().unwrap(), ["rt_0"]);
}

/// R-2: Saving a grant that an earlier write failure left in memory follows
/// the same rule: no lock, no write, unless the lock file cannot exist.
#[cfg(unix)]
#[tokio::test]
async fn unsaved_grant_is_not_written_while_a_peer_holds_the_lock() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().unwrap();
    let state_dir = dir.path().join("state");
    let auth_file = state_dir.join("openai-oauth.json");
    save_expired_grant(&auth_file);
    let (url, presented) = single_use_token_server(3600, None).await;
    let mgr = manager_with_lock_timeout(&auth_file, &url, Duration::from_millis(50));

    // The lock file cannot be created here, so the refresh goes on without it.
    std::fs::set_permissions(&state_dir, std::fs::Permissions::from_mode(0o500)).unwrap();
    assert_eq!(mgr.resolve_auth().await.unwrap().access_token, "at_1");
    assert_eq!(refresh_token_on_disk(&auth_file), "rt_0");
    std::fs::set_permissions(&state_dir, std::fs::Permissions::from_mode(0o700)).unwrap();

    let peer_lock =
        acquire_lock_file_blocking(&lock_path_for(&auth_file), Duration::from_millis(50)).unwrap();
    assert_eq!(mgr.resolve_auth().await.unwrap().access_token, "at_1");
    assert_eq!(refresh_token_on_disk(&auth_file), "rt_0");

    drop(peer_lock);
    assert_eq!(mgr.resolve_auth().await.unwrap().access_token, "at_1");
    assert_eq!(refresh_token_on_disk(&auth_file), "rt_1");
    assert_eq!(*presented.lock().unwrap(), ["rt_0"]);
}

/// M-1: If persisting a rotated token fails (e.g. read-only directory),
/// the manager must retain the dirty rotated grant in memory rather than
/// discarding it, and flush it to disk once write access recovers.
#[cfg(unix)]
#[tokio::test]
async fn refresh_survives_disk_write_failure_in_memory_and_flushes_on_recovery() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().unwrap();
    let state_dir = dir.path().join("ro_state");
    let auth_file = state_dir.join("openai-oauth.json");
    let expired_at = now_unix() - 30;
    let initial = StoredOAuthCredentials {
        version: 1,
        access_token: mint_fake_jwt("acct_ro", None, expired_at),
        refresh_token: "rt_ro_0".to_string(),
        expires_at: Some(expired_at),
        account_id: None,
        residency: None,
        last_refresh: None,
        token_url: None,
    };
    write_credentials_atomic_blocking(&auth_file, &initial).unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let refresh_calls = Arc::new(AtomicUsize::new(0));
    let calls_srv = refresh_calls.clone();
    let fresh_exp = now_unix() + 3600;
    let rotated_jwt = mint_fake_jwt("acct_ro", None, fresh_exp);
    let rotated_srv = rotated_jwt.clone();

    tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let (_line, body) = read_http_request(&mut sock).await;
        calls_srv.fetch_add(1, Ordering::SeqCst);
        let parsed: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(parsed["refresh_token"].as_str(), Some("rt_ro_0"));
        write_json_reply(
            &mut sock,
            200,
            &json!({
                "access_token": rotated_srv,
                "refresh_token": "rt_ro_1",
                "expires_in": 3600,
            }),
        )
        .await;
    });

    let mgr = OpenAiOAuthManager::new_unshared(
        auth_file.clone(),
        format!("http://{addr}/oauth/token"),
        CODEX_OAUTH_CLIENT_ID.to_string(),
    )
    .unwrap();

    // Freeze directory permissions so atomic temp-file creation fails.
    std::fs::set_permissions(&state_dir, std::fs::Permissions::from_mode(0o500)).unwrap();

    let res1 = mgr
        .resolve_auth()
        .await
        .expect("in-memory rotated token must serve the active request despite write failure");
    assert_eq!(res1.access_token, rotated_jwt);
    assert_eq!(refresh_calls.load(Ordering::SeqCst), 1);

    // On-disk file still holds the pre-rotation grant because the directory is 0500.
    let (stale_disk, _) = read_credentials_blocking(&auth_file).unwrap().unwrap();
    assert_eq!(stale_disk.refresh_token, "rt_ro_0");

    // A second call while still read-only must keep serving the dirty in-memory
    // token instead of clobbering it with stale_disk.
    let res2 = mgr.resolve_auth().await.unwrap();
    assert_eq!(res2.access_token, rotated_jwt);
    assert_eq!(refresh_calls.load(Ordering::SeqCst), 1);

    // Restore write permission; the next resolve_auth flushes the dirty grant.
    std::fs::set_permissions(&state_dir, std::fs::Permissions::from_mode(0o700)).unwrap();
    let res3 = mgr.resolve_auth().await.unwrap();
    assert_eq!(res3.access_token, rotated_jwt);

    let (flushed_disk, _) = read_credentials_blocking(&auth_file).unwrap().unwrap();
    assert_eq!(flushed_disk.refresh_token, "rt_ro_1");
    assert_eq!(flushed_disk.access_token, rotated_jwt);
}

/// r-1: The file keeps `rt_0` through any number of rotations that cannot be
/// written.  It must never be taken for a newer grant, while a real login
/// written by somebody else must be.
#[cfg(unix)]
#[tokio::test]
async fn repeated_rotations_while_unwritable_never_fall_back_to_the_consumed_disk_token() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().unwrap();
    let state_dir = dir.path().join("state");
    let auth_file = state_dir.join("openai-oauth.json");
    save_expired_grant(&auth_file);
    // Lifetimes inside the proactive refresh window rotate on every call.
    let (url, presented) = single_use_token_server(60, None).await;
    let mgr =
        OpenAiOAuthManager::new_unshared(auth_file.clone(), url, CODEX_OAUTH_CLIENT_ID.to_string())
            .unwrap();

    std::fs::set_permissions(&state_dir, std::fs::Permissions::from_mode(0o500)).unwrap();
    for turn in 1..=4 {
        let auth = mgr.resolve_auth().await.unwrap();
        assert_eq!(auth.access_token, format!("at_{turn}"));
        assert_eq!(refresh_token_on_disk(&auth_file), "rt_0");
    }
    std::fs::set_permissions(&state_dir, std::fs::Permissions::from_mode(0o700)).unwrap();
    assert_eq!(mgr.resolve_auth().await.unwrap().access_token, "at_5");
    assert_eq!(refresh_token_on_disk(&auth_file), "rt_5");
    assert_eq!(
        *presented.lock().unwrap(),
        ["rt_0", "rt_1", "rt_2", "rt_3", "rt_4"]
    );

    std::fs::remove_file(lock_path_for(&auth_file)).unwrap();
    std::fs::set_permissions(&state_dir, std::fs::Permissions::from_mode(0o500)).unwrap();
    assert_eq!(mgr.resolve_auth().await.unwrap().access_token, "at_6");
    std::fs::set_permissions(&state_dir, std::fs::Permissions::from_mode(0o700)).unwrap();
    let relogin = StoredOAuthCredentials {
        version: 1,
        access_token: "at_relogin".to_string(),
        refresh_token: "rt_relogin".to_string(),
        expires_at: Some(now_unix() + 3600),
        account_id: None,
        residency: None,
        last_refresh: None,
        token_url: None,
    };
    write_credentials_atomic_blocking(&auth_file, &relogin).unwrap();
    assert_eq!(mgr.resolve_auth().await.unwrap().access_token, "at_relogin");
    assert_eq!(refresh_token_on_disk(&auth_file), "rt_relogin");
}

/// s-3: A request may start reading the file just before a refresh ends whose
/// result cannot be saved.  What it read is the consumed token by then, and
/// must not replace the unsaved one.
#[cfg(unix)]
#[tokio::test]
async fn disk_read_overtaken_by_an_unsaved_rotation_does_not_replace_it() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().unwrap();
    let state_dir = dir.path().join("state");
    let auth_file = state_dir.join("openai-oauth.json");
    save_expired_grant(&auth_file);
    let (url, presented) = single_use_token_server(3600, None).await;
    let mgr =
        OpenAiOAuthManager::new_unshared(auth_file.clone(), url, CODEX_OAUTH_CLIENT_ID.to_string())
            .unwrap();
    let (overtaken, stamp) = read_credentials_blocking(&auth_file).unwrap().unwrap();

    std::fs::set_permissions(&state_dir, std::fs::Permissions::from_mode(0o500)).unwrap();
    assert_eq!(mgr.resolve_auth().await.unwrap().access_token, "at_1");
    mgr.core.store_loaded(overtaken.clone(), stamp);
    // The same through the whole read.
    mgr.core.load_from_disk().await.unwrap();
    let unsaved = mgr.core.dirty_snapshot().expect("still to be saved");
    assert_eq!(unsaved.creds.refresh_token, "rt_1");
    // The overtaken request goes on to refresh what it read, and adopts.
    let used = mgr
        .refresh_serialized(
            Some(&overtaken.access_token),
            Some(&overtaken.refresh_token),
            false,
        )
        .await
        .unwrap();
    assert_eq!(used.refresh_token, "rt_1");

    let next = mgr.refresh_after_unauthorized("at_1").await.unwrap();
    assert_eq!(next.access_token, "at_2");
    std::fs::set_permissions(&state_dir, std::fs::Permissions::from_mode(0o700)).unwrap();
    assert_eq!(mgr.resolve_auth().await.unwrap().access_token, "at_2");
    assert_eq!(refresh_token_on_disk(&auth_file), "rt_2");
    assert_eq!(*presented.lock().unwrap(), ["rt_0", "rt_1"]);
}

/// r-1: chassis builds a provider for every request and drops it afterwards,
/// together with its handle on the manager.  A grant that could not be saved
/// has to be there for the next request all the same.
#[cfg(unix)]
#[tokio::test]
async fn unsaved_grant_outlives_the_provider_that_obtained_it() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().unwrap();
    let state_dir = dir.path().join("state");
    let auth_file = state_dir.join("openai-oauth.json");
    save_expired_grant(&auth_file);
    let (url, presented) = single_use_token_server(3600, None).await;

    let set_mode = move |mode| {
        std::fs::set_permissions(&state_dir, std::fs::Permissions::from_mode(mode)).unwrap();
    };
    let (done_tx, done_rx) = tokio::sync::oneshot::channel();
    let worker_auth_file = auth_file.clone();
    std::thread::spawn(move || {
        let request = || {
            block_on_one_shot_runtime(async {
                OpenAiOAuthManager::shared_with_endpoint(
                    worker_auth_file.clone(),
                    url.clone(),
                    CODEX_OAUTH_CLIENT_ID.to_string(),
                )
                .unwrap()
                .resolve_auth()
                .await
                .map(|auth| auth.access_token)
                .map_err(|e| e.to_string())
            })
        };
        set_mode(0o500);
        let unsaved = [request(), request()];
        set_mode(0o700);
        let _ = done_tx.send((unsaved, request()));
    });

    let (unsaved, saved) = done_rx.await.expect("worker thread must not panic");
    let expected = Ok("at_1".to_string());
    assert_eq!(unsaved, [expected.clone(), expected.clone()]);
    assert_eq!(saved, expected);
    assert_eq!(*presented.lock().unwrap(), ["rt_0"]);
    assert_eq!(refresh_token_on_disk(&auth_file), "rt_1");
}

/// n-1: A logout also ends a grant that a running process could not save, so
/// the credential file does not come back.
#[cfg(unix)]
#[tokio::test]
async fn logout_is_not_undone_by_a_process_holding_an_unsaved_grant() {
    use std::os::unix::fs::PermissionsExt;

    // The next request meets the logout while saving the grant; a 401 meets it
    // while refreshing the grant.
    for after_unauthorized in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let state_dir = dir.path().join("state");
        let auth_file = state_dir.join("openai-oauth.json");
        save_expired_grant(&auth_file);
        let (url, _) = single_use_token_server(3600, None).await;
        let mgr = OpenAiOAuthManager::new_unshared(
            auth_file.clone(),
            url,
            CODEX_OAUTH_CLIENT_ID.to_string(),
        )
        .unwrap();

        std::fs::set_permissions(&state_dir, std::fs::Permissions::from_mode(0o500)).unwrap();
        mgr.resolve_auth().await.unwrap();
        std::fs::set_permissions(&state_dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        assert!(logout(&auth_file).await.unwrap());

        let res = if after_unauthorized {
            mgr.refresh_after_unauthorized("at_1").await
        } else {
            mgr.resolve_auth().await
        };
        let err = res.unwrap_err();
        assert!(
            matches!(&err, OpenAiCompatError::AuthenticationError(msg) if msg.contains("not found")),
            "{err:?}"
        );
        assert!(!auth_file.exists());
    }
}

/// m-1 / J-2 & m-8: Bare HTTP 403 on `/oauth/token` (e.g. Cloudflare block) is
/// transient and must not poison the grant, and a transient 503 during the
/// 120s proactive skew window falls back to the still-unexpired access token.
#[tokio::test]
async fn uncoded_403_on_refresh_is_transient_and_proactive_skew_503_uses_valid_token() {
    let dir = tempfile::tempdir().unwrap();
    let auth_file = dir.path().join("skew-oauth.json");
    // Expiring in 60s: inside ACCESS_TOKEN_REFRESH_SKEW_SECS (120s), not yet expired.
    let soon_exp = now_unix() + 60;
    let valid_jwt = mint_fake_jwt("acct_skew", None, soon_exp);
    let initial = StoredOAuthCredentials {
        version: 1,
        access_token: valid_jwt.clone(),
        refresh_token: "rt_skew_0".to_string(),
        expires_at: Some(soon_exp),
        account_id: None,
        residency: None,
        last_refresh: None,
        token_url: None,
    };
    write_credentials_atomic_blocking(&auth_file, &initial).unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let fresh_exp = now_unix() + 3600;
    let rotated_jwt = mint_fake_jwt("acct_skew", None, fresh_exp);
    let rotated_srv = rotated_jwt.clone();

    tokio::spawn(async move {
        // 1st hit: 503 during proactive skew -> caller falls back to valid_jwt
        let (mut s1, _) = listener.accept().await.unwrap();
        let _ = read_http_request(&mut s1).await;
        write_json_reply(&mut s1, 503, &json!({"error": "upstream unavailable"})).await;

        // 2nd hit: bare 403 (WAF / proxy) -> transient, does NOT poison grant
        let (mut s2, _) = listener.accept().await.unwrap();
        let _ = read_http_request(&mut s2).await;
        let html = "<html><body>403 Forbidden</body></html>";
        let resp = format!(
            "HTTP/1.1 403 Forbidden\r\nContent-Type: text/html\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{html}",
            html.len()
        );
        s2.write_all(resp.as_bytes()).await.unwrap();
        s2.shutdown().await.unwrap();

        // 3rd hit: 200 rotation succeeds because rt_skew_0 was NOT poisoned!
        let (mut s3, _) = listener.accept().await.unwrap();
        let (_line, body) = read_http_request(&mut s3).await;
        let parsed: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(parsed["refresh_token"].as_str(), Some("rt_skew_0"));
        write_json_reply(
            &mut s3,
            200,
            &json!({
                "access_token": rotated_srv,
                "refresh_token": "rt_skew_1",
                "expires_in": 3600,
            }),
        )
        .await;
    });

    let mgr = OpenAiOAuthManager::new_unshared(
        auth_file,
        format!("http://{addr}/oauth/token"),
        CODEX_OAUTH_CLIENT_ID.to_string(),
    )
    .unwrap();

    // 1st call: 503 during proactive skew falls back to current unexpired JWT.
    let fallback_ok = mgr
        .resolve_auth()
        .await
        .expect("proactive skew 503 falls back to unexpired token");
    assert_eq!(fallback_ok.access_token, valid_jwt);

    // 2nd call via explicit 401 refresh: bare 403 surfaces as TransientError.
    let err_403 = mgr
        .refresh_after_unauthorized(&valid_jwt)
        .await
        .unwrap_err();
    assert!(
        matches!(err_403, OpenAiCompatError::TransientError(_, _)),
        "uncoded 403 must be transient, got {err_403:?}"
    );

    // 3rd call: grant was not poisoned, so retry rotates cleanly.
    let rotated_ok = mgr
        .refresh_after_unauthorized(&valid_jwt)
        .await
        .expect("retry after transient 403 rotates cleanly");
    assert_eq!(rotated_ok.access_token, rotated_jwt);
}

/// m-2, m-3, m-10: Existing parent directory permissions are never altered,
/// atomic writes replace via inode rename rather than in-place mutation, and
/// symlinked auth files preserve the symlink and deduplicate shared managers.
#[cfg(unix)]
#[test]
fn atomic_rename_preserves_existing_parent_mode_hardlink_inode_and_symlinks() {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};

    let dir = tempfile::tempdir().unwrap();
    let existing_parent = dir.path().join("existing_0755");
    std::fs::create_dir(&existing_parent).unwrap();
    std::fs::set_permissions(&existing_parent, std::fs::Permissions::from_mode(0o755)).unwrap();

    let real_file = existing_parent.join("target-oauth.json");
    let link_dir = dir.path().join("links");
    std::fs::create_dir(&link_dir).unwrap();
    let symlink_file = link_dir.join("link-oauth.json");
    // Create dangling symlink BEFORE real_file exists.
    std::os::unix::fs::symlink(&real_file, &symlink_file).unwrap();

    let exp = now_unix() + 1800;
    let v1 = StoredOAuthCredentials {
        version: 1,
        access_token: mint_fake_jwt("acct_v1", None, exp),
        refresh_token: "rt_v1".to_string(),
        expires_at: Some(exp),
        account_id: None,
        residency: None,
        last_refresh: None,
        token_url: None,
    };
    save_credentials_atomic(&symlink_file, &v1).unwrap();

    // Existing parent directory mode (0755) must NOT be altered to 0700 (m-2).
    let parent_mode = std::fs::metadata(&existing_parent)
        .unwrap()
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(parent_mode, 0o755);

    // Symlink itself must remain a symlink while real_file was created 0600 (m-3).
    assert!(
        std::fs::symlink_metadata(&symlink_file)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert!(real_file.is_file());

    // Hardlink real_file to prove atomic rename allocates a new inode rather
    // than overwriting the existing inode in place (m-10).
    let hardlink_probe = existing_parent.join("hardlink-probe.json");
    std::fs::hard_link(&real_file, &hardlink_probe).unwrap();
    let old_ino = std::fs::metadata(&real_file).unwrap().ino();

    let mut v2 = v1.clone();
    v2.refresh_token = "rt_v2_atomic".to_string();
    save_credentials_atomic(&symlink_file, &v2).unwrap();

    let new_ino = std::fs::metadata(&real_file).unwrap().ino();
    assert_ne!(
        old_ino, new_ino,
        "atomic sibling rename must replace the directory entry with a new inode"
    );
    let (probe_creds, _) = read_credentials_blocking(&hardlink_probe).unwrap().unwrap();
    assert_eq!(probe_creds.refresh_token, "rt_v1");
    let (live_creds, _) = read_credentials_blocking(&symlink_file).unwrap().unwrap();
    assert_eq!(live_creds.refresh_token, "rt_v2_atomic");

    // Shared manager registry deduplicates symlink path and target path (m-3).
    let mgr_via_link = OpenAiOAuthManager::shared(symlink_file.clone()).unwrap();
    let mgr_via_real = OpenAiOAuthManager::shared(real_file.clone()).unwrap();
    assert!(Arc::ptr_eq(&mgr_via_link, &mgr_via_real));
}

/// m-7, m-10, i-2, i-4: End-to-end browser loopback PKCE flow verifies
/// `http://127.0.0.1:{port}/auth/callback`, survives both a silent preconnect
/// socket and a wrong-`state` probe without aborting, and persists the custom
/// issuer's `token_url` for subsequent refreshes.
#[tokio::test]
async fn browser_pkce_login_handles_silent_socket_and_bad_state_with_127_0_0_1_redirect() {
    let dir = tempfile::tempdir().unwrap();
    let auth_file = dir.path().join("browser-oauth.json");

    let issuer_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let issuer_addr = issuer_listener.local_addr().unwrap();
    let fresh_exp = now_unix() + 7200;
    let minted_jwt = mint_fake_jwt("acct_browser_pkce", Some("us"), fresh_exp);
    let jwt_srv = minted_jwt.clone();

    tokio::spawn(async move {
        let (mut sock, _) = issuer_listener.accept().await.unwrap();
        let (line, body) = read_http_request(&mut sock).await;
        assert!(line.contains("POST /oauth/token"));
        assert!(body.contains("grant_type=authorization_code"));
        assert!(body.contains("code=pkce_good_code"));
        assert!(body.contains("redirect_uri=http%3A%2F%2F127.0.0.1%3A"));
        assert!(body.contains("code_verifier="));
        write_json_reply(
            &mut sock,
            200,
            &json!({
                "access_token": jwt_srv,
                "refresh_token": "rt_browser_1",
                "expires_in": 7200,
            }),
        )
        .await;
    });

    // Reserve an ephemeral port, drop it right before passing to BrowserLoginOptions
    // so we do not collide with a live developer session on 1455/1457.
    let probe_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let cb_port = probe_listener.local_addr().unwrap().port();
    drop(probe_listener);

    let mut opts = BrowserLoginOptions::new(auth_file.clone());
    opts.issuer = format!("http://{issuer_addr}");
    opts.open_browser = false;
    opts.timeout = Duration::from_secs(10);
    opts.ports = vec![cb_port];

    let outcome = login_browser_pkce(&opts, |authorize_url, redirect_uri, opened| {
        assert!(!opened);
        assert_eq!(redirect_uri, format!("http://127.0.0.1:{cb_port}/auth/callback"));
        let parsed = reqwest::Url::parse(authorize_url).unwrap();
        let state = parsed
            .query_pairs()
            .find(|(k, _)| k == "state")
            .map(|(_, v)| v.into_owned())
            .expect("authorize URL carries state");

        tokio::spawn(async move {
            // 1. Open a silent preconnect TCP socket that never sends bytes.
            let _silent = tokio::net::TcpStream::connect(("127.0.0.1", cb_port))
                .await
                .unwrap();

            // 2. Send a bogus state probe; server returns 400 and keeps listening.
            let mut bad = tokio::net::TcpStream::connect(("127.0.0.1", cb_port))
                .await
                .unwrap();
            bad.write_all(
                b"GET /auth/callback?code=evil&state=wrong_state HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
            )
            .await
            .unwrap();
            let mut bad_resp = vec![0u8; 512];
            let n = bad.read(&mut bad_resp).await.unwrap();
            assert!(String::from_utf8_lossy(&bad_resp[..n]).starts_with("HTTP/1.1 400"));

            // 3. Send the authentic OAuth redirect while `_silent` is still open.
            let mut good = tokio::net::TcpStream::connect(("127.0.0.1", cb_port))
                .await
                .unwrap();
            let req = format!(
                "GET /auth/callback?code=pkce_good_code&state={state} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
            );
            good.write_all(req.as_bytes()).await.unwrap();
            let mut good_resp = vec![0u8; 512];
            let n2 = good.read(&mut good_resp).await.unwrap();
            assert!(String::from_utf8_lossy(&good_resp[..n2]).starts_with("HTTP/1.1 200"));
        });
    })
    .await
    .expect("browser PKCE login succeeds despite silent socket and wrong-state probe");

    assert_eq!(outcome.flow, "browser_pkce");
    let (saved, _) = read_credentials_blocking(&auth_file).unwrap().unwrap();
    assert_eq!(saved.access_token, minted_jwt);
    assert_eq!(saved.refresh_token, "rt_browser_1");
    assert_eq!(
        saved.token_url.as_deref(),
        Some(format!("http://{issuer_addr}/oauth/token").as_str())
    );
}

/// i-4 & m-4: Non-loopback cleartext HTTP OAuth endpoints are rejected, and
/// `validate_provider_credentials_with` expands `~/...` paths.
#[test]
fn non_loopback_http_rejected_and_tilde_oauth_file_validates() {
    let err = OpenAiOAuthManager::new_unshared(
        PathBuf::from("/tmp/unused-oauth.json"),
        "http://example.com/oauth/token".to_string(),
        CODEX_OAUTH_CLIENT_ID.to_string(),
    )
    .unwrap_err();
    assert!(err.to_string().contains("refuses cleartext http://"));

    let home = tempfile::tempdir().unwrap();
    let state_file = home.path().join("custom").join("openai-oauth.json");
    let exp = now_unix() + 600;
    write_credentials_atomic_blocking(
        &state_file,
        &StoredOAuthCredentials {
            version: 1,
            access_token: mint_fake_jwt("acct_tilde", None, exp),
            refresh_token: "rt_tilde".to_string(),
            expires_at: Some(exp),
            account_id: None,
            residency: None,
            last_refresh: None,
            token_url: None,
        },
    )
    .unwrap();

    let mut settings = crate::settings::Settings::new().unwrap();
    settings.ai.provider = "openai-codex".to_string();
    settings.ai.model = "gpt-5.4".to_string();
    let home_str = home.path().to_string_lossy().to_string();
    crate::ai::validate_provider_credentials_with(
        &settings.ai,
        |key| match key {
            "HOME" => Some(home_str.clone()),
            "OPENAI_OAUTH_FILE" => Some("~/custom/openai-oauth.json".to_string()),
            _ => None,
        },
        false,
    )
    .expect("tilde path in OPENAI_OAUTH_FILE must expand against HOME");
}
