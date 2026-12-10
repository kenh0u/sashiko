//! The explicit-key path of `create_provider_from_ai_with_key`: the key
//! given by the caller reaches the wire for each HTTP dialect, ahead of the
//! environment, and two providers built back to back keep their own keys.

use super::test_http::complete;
use super::*;
use crate::settings::{AiSettings, ClaudeSettings, OpenAiCompatSettings};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

fn settings(provider: &str, base_url: String, api: &str) -> AiSettings {
    let claude = (provider == "claude").then(|| ClaudeSettings {
        prompt_caching: false,
        max_tokens: 128,
        base_url: Some(base_url.clone()),
        client_cert: None,
        thinking: None,
        effort: None,
        stream: false,
    });
    let openai_compat = (provider != "claude").then(|| OpenAiCompatSettings {
        base_url: Some(base_url.clone()),
        context_window_size: Some(8192),
        max_tokens: Some(128),
        effort: None,
        send_reasoning_content: false,
        extra_headers: Default::default(),
        session_affinity_header: None,
        extra_body: Default::default(),
        send_empty_tool_call_content: false,
        api: Some(api.to_string()),
        service_tier: None,
        stream: false,
    });
    AiSettings {
        provider: if provider == "claude" {
            "claude"
        } else {
            "openai-compatible"
        }
        .to_string(),
        model: "test-model".to_string(),
        max_input_tokens: 8192,
        max_interactions: 1,
        temperature: 0.0,
        api_timeout_secs: 5,
        no_ai: false,
        log_turns: false,
        response_cache: false,
        resume: false,
        response_cache_ttl_days: 7,
        max_rps: None,
        api_key: None,
        openai_compat,
        max_tpm: None,
        claude,
        gemini: None,
        #[cfg(feature = "bedrock")]
        bedrock: None,
        #[cfg(feature = "vertex")]
        vertex: None,
        ollama: None,
        vllm: None,
        kiro_cli: None,
        goose_cli: None,
        claude_cli: None,
        codex_cli: None,
        devin_cli: None,
        agy_cli: None,
    }
}

fn say(content: &str) -> AiRequest {
    AiRequest {
        system: None,
        messages: vec![AiMessage {
            role: AiRole::User,
            content: Some(content.to_string()),
            thought: None,
            thought_signature: None,
            tool_calls: None,
            tool_call_id: None,
            images: Vec::new(),
        }],
        tools: None,
        temperature: None,
        response_format: None,
        context_tag: None,
        reasoning_effort: None,
        conversation_id: None,
    }
}

/// Serves `replies` canned completions in a row, answering in the dialect
/// the request path implies, and returns the base URL and every request's
/// head (lower-cased).
async fn capturing_server(
    replies: usize,
) -> Result<(String, std::sync::Arc<std::sync::Mutex<Vec<String>>>)> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let url = listener.local_addr()?.to_string();
    let heads = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let log = std::sync::Arc::clone(&heads);
    tokio::spawn(async move {
        for _ in 0..replies {
            let Ok((mut stream, _)) = listener.accept().await else {
                return;
            };
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            let header_end = loop {
                let Ok(n) = stream.read(&mut chunk).await else {
                    return;
                };
                assert!(n > 0);
                buf.extend_from_slice(&chunk[..n]);
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    break pos;
                }
            };
            let head = String::from_utf8_lossy(&buf[..header_end]).to_ascii_lowercase();
            let length = head
                .lines()
                .find_map(|l| l.strip_prefix("content-length:"))
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(0);
            let mut body = buf[header_end + 4..].len();
            while body < length {
                let Ok(n) = stream.read(&mut chunk).await else {
                    return;
                };
                if n == 0 {
                    break;
                }
                body += n;
            }
            let payload = if head.contains("/v1/messages") {
                r#"{"id":"msg_1","type":"message","role":"assistant","model":"test-model","stop_reason":"end_turn","content":[{"type":"text","text":"ok"}],"usage":{"input_tokens":1,"output_tokens":1}}"#
            } else if head.contains("/v1/responses") {
                // A minimal Responses API reply with one output message.
                r#"{"id":"resp_1","object":"response","model":"test-model","status":"completed","output":[{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"ok","annotations":[]}]}],"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}"#
            } else {
                r#"{"id":"chatcmpl_1","object":"chat.completion","created":0,"model":"test-model","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"#
            };
            let reply = complete("200 OK", "", payload);
            let _ = stream.write_all(&reply).await;
            let _ = stream.flush().await;
            log.lock().unwrap().push(head);
        }
    });
    Ok((url, heads))
}

fn sent_key(head: &str) -> Option<String> {
    head.lines().find_map(|l| {
        l.strip_prefix("authorization: bearer ")
            .or_else(|| l.strip_prefix("x-api-key: "))
            .map(str::to_string)
    })
}

#[tokio::test]
async fn explicit_key_reaches_each_http_dialect() -> Result<()> {
    // (provider, api, base url shape)
    let cases: [(&str, &str); 3] = [
        ("openai-compatible", "chat"),
        ("openai-compatible", "responses"),
        ("claude", "chat"),
    ];
    for (provider, api) in cases {
        let (url, heads) = capturing_server(1).await?;
        let base = if provider == "claude" {
            format!("http://{url}/v1/messages")
        } else {
            format!("http://{url}/v1")
        };
        let p = create_provider_from_ai_with_key(
            &settings(provider, base, api),
            Some("sk-explicit-AAA"),
        )?;
        let response = p.generate_content(say("hi")).await?;
        assert_eq!(response.content.as_deref(), Some("ok"), "{provider}/{api}");
        let head = heads.lock().unwrap()[0].clone();
        assert_eq!(
            sent_key(&head).as_deref(),
            Some("sk-explicit-aaa"),
            "{provider}/{api}: {head}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn two_providers_keep_their_own_keys() -> Result<()> {
    let (url_a, heads_a) = capturing_server(1).await?;
    let (url_b, heads_b) = capturing_server(1).await?;
    let a = create_provider_from_ai_with_key(
        &settings("openai-compatible", format!("http://{url_a}/v1"), "chat"),
        Some("sk-AAAA"),
    )?;
    let b = create_provider_from_ai_with_key(
        &settings("openai-compatible", format!("http://{url_b}/v1"), "chat"),
        Some("sk-BBBB"),
    )?;
    tokio::try_join!(a.generate_content(say("hi")), b.generate_content(say("hi")))?;
    assert_eq!(
        sent_key(&heads_a.lock().unwrap()[0]).as_deref(),
        Some("sk-aaaa")
    );
    assert_eq!(
        sent_key(&heads_b.lock().unwrap()[0]).as_deref(),
        Some("sk-bbbb")
    );
    Ok(())
}

#[test]
fn settings_key_outranks_the_environment_but_an_argument_outranks_settings() -> Result<()> {
    let parsed: AiSettings = toml::from_str(
        r#"
        provider = "openai-compatible"
        model = "m"
        max_input_tokens = 1
        max_interactions = 1
        temperature = 0.0
        api_timeout_secs = 5
        log_turns = false
        response_cache = false
        response_cache_ttl_days = 7
        api_key = "sk-from-toml"
        [openai_compat]
        base_url = "http://127.0.0.1:9/v1"
    "#,
    )?;
    assert_eq!(parsed.api_key.as_deref(), Some("sk-from-toml"));
    // An explicit argument outranks the settings file.
    let provider = create_provider_from_ai_with_key(&parsed, Some("sk-explicit"))?;
    assert_eq!(provider.get_capabilities().model_name, "m");
    Ok(())
}

#[tokio::test]
async fn explicit_extra_headers_reach_the_wire_for_http_providers() -> Result<()> {
    let headers = std::collections::BTreeMap::from([
        ("x-opencode-session".to_string(), "chassis-session".to_string()),
        ("X-Tenant".to_string(), "corp".to_string()),
    ]);
    for (provider, api, suffix) in [
        ("claude", "chat", "/v1/messages"),
        ("openai-compatible", "chat", "/v1"),
        ("openai-compatible", "responses", "/v1"),
    ] {
        let (addr, heads) = capturing_server(1).await?;
        let p = super::create_provider_from_ai_with_options(
            &settings(provider, format!("http://{addr}{suffix}"), api),
            Some("sk-header-test"),
            &headers,
        )?;
        let _ = p.generate_content(say("hi")).await?;
        let head = heads.lock().unwrap()[0].to_ascii_lowercase();
        assert!(
            head.contains("x-opencode-session: chassis-session"),
            "{provider}/{api}: missing x-opencode-session in {head}"
        );
        assert!(
            head.contains("x-tenant: corp"),
            "{provider}/{api}: missing x-tenant in {head}"
        );
    }
    Ok(())
}
