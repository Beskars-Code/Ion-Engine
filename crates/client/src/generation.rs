use std::time::Instant;

use anyhow::{Context, anyhow, bail, ensure};
use serde::Deserialize;
use serde_json::Value;

use crate::{Client, SseEnd, api_error};

#[derive(Clone, Debug)]
pub struct ChatStats {
    pub ttft_ms: f64,
    pub decode_secs: f64,
    pub total_secs: f64,
    pub first_token_at: Option<Instant>,
    pub finished_at: Option<Instant>,
    pub prompt_tokens: u32,
    pub cached_prompt_tokens: Option<u32>,
    pub completion_tokens: u32,
    pub finish_reason: String,
}

impl ChatStats {
    pub fn decode_tok_s(&self) -> f64 {
        if self.decode_secs > 0.0 && self.completion_tokens > 1 {
            f64::from(self.completion_tokens - 1) / self.decode_secs
        } else {
            0.0
        }
    }

    pub fn e2e_tok_s(&self) -> f64 {
        if self.total_secs > 0.0 {
            f64::from(self.completion_tokens) / self.total_secs
        } else {
            0.0
        }
    }
}

#[derive(Deserialize)]
struct Usage {
    prompt_tokens: u32,
    completion_tokens: u32,
    prompt_tokens_details: Option<PromptDetails>,
}

#[derive(Deserialize)]
struct PromptDetails {
    cached_tokens: Option<u32>,
}

#[derive(Deserialize)]
struct Catalog {
    data: Vec<CatalogModel>,
}

#[derive(Deserialize)]
struct CatalogModel {
    id: String,
    kind: Option<String>,
    #[serde(default)]
    active: bool,
    #[serde(default)]
    capabilities: Vec<String>,
}

impl Client {
    pub async fn model_for(&self, kind: &str, capability: Option<&str>) -> anyhow::Result<String> {
        let catalog: Catalog = self.request_json("/v1/models", None).await?;
        catalog
            .data
            .into_iter()
            .filter(|model| {
                !model.id.is_empty()
                    && model.kind.as_deref().unwrap_or("text") == kind
                    && capability.is_none_or(|capability| {
                        model.capabilities.iter().any(|cap| cap == capability)
                    })
            })
            .min_by_key(|model| !model.active)
            .map(|model| model.id)
            .ok_or_else(|| match capability {
                Some(capability) => anyhow!("server has no {kind} model with {capability} support"),
                None => anyhow!("server has no {kind} model"),
            })
    }

    pub async fn stream_chat(
        &self,
        body: &Value,
        mut on_delta: impl FnMut(&str),
    ) -> anyhow::Result<(String, ChatStats)> {
        let started = Instant::now();
        let mut reply = String::new();
        let mut first_token_at = None;
        let mut finish_reason = None;
        let mut usage = None;
        let done = self
            .stream_sse_json("/v1/chat/completions", Some(body), |value| {
                let choice = &value["choices"][0];
                if let Some(piece) = choice["delta"]["content"].as_str()
                    && !piece.is_empty()
                {
                    first_token_at.get_or_insert_with(Instant::now);
                    reply.push_str(piece);
                    on_delta(piece);
                }
                if let Some(reason) = choice["finish_reason"].as_str() {
                    finish_reason = Some(reason.to_owned());
                }
                if finish_reason.is_some() && !value["usage"].is_null() {
                    usage = Some(
                        serde_json::from_value::<Usage>(value["usage"].clone())
                            .context("invalid final SSE usage counts")?,
                    );
                }
                Ok(())
            })
            .await?;
        ensure!(
            done == SseEnd::Done,
            "SSE stream ended prematurely before [DONE]"
        );
        let finish_reason = finish_reason.context("SSE stream ended before finish_reason")?;
        let usage = usage.context("SSE stream ended without final usage counts")?;
        let finished = Instant::now();
        let total_secs = finished.duration_since(started).as_secs_f64();
        let ttft_secs = first_token_at
            .map(|first| first.duration_since(started).as_secs_f64())
            .unwrap_or(total_secs);
        let decode_secs = first_token_at
            .map(|first| finished.duration_since(first).as_secs_f64())
            .unwrap_or_default();
        Ok((
            reply,
            ChatStats {
                ttft_ms: ttft_secs * 1000.0,
                decode_secs,
                total_secs,
                first_token_at,
                finished_at: Some(finished),
                prompt_tokens: usage.prompt_tokens,
                cached_prompt_tokens: usage.prompt_tokens_details.and_then(|d| d.cached_tokens),
                completion_tokens: usage.completion_tokens,
                finish_reason,
            },
        ))
    }

    pub async fn watch_job(
        &self,
        job_id: &str,
        mut on_progress: impl FnMut(&Value),
    ) -> anyhow::Result<Value> {
        let mut completed = None;
        self.stream_sse_json(&format!("/v1/jobs/{job_id}/events"), None, |value| {
            if let Some(progress) = value.get("progress").filter(|p| p.is_object()) {
                on_progress(progress);
            }
            match value["status"].as_str() {
                Some("completed") => completed = Some(value),
                Some("failed" | "cancelled") => {
                    let error = api_error(&value).unwrap_or("generation stopped");
                    bail!("job {job_id}: {error}");
                }
                _ => {}
            }
            Ok(())
        })
        .await?;
        completed.with_context(|| format!("SSE stream ended before job {job_id} completed"))
    }
}
