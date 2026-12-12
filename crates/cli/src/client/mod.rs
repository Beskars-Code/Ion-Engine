pub mod bench_suite;

use std::time::Duration;

use ion_client::Client;
use ion_model::ModelKind;
use serde::{Deserialize, Serialize};

use crate::server::ServerStatusSnapshot;

pub use ion_client::ChatStats as ChatTurnStats;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChatTurnMessage {
    pub role: String,
    pub content: String,
}

#[derive(Clone, Debug)]
pub struct ChatRequestOptions {
    pub model: String,
    pub messages: Vec<ChatTurnMessage>,
    pub max_tokens: u32,
    pub temperature: f32,
    pub reasoning_effort: Option<crate::ReasoningEffort>,
    pub top_p: f32,
    pub top_k: u32,
}

#[derive(Clone, Debug)]
pub enum ChatStreamEvent {
    Delta(String),
    Done(ChatTurnStats),
    Error(String),
}

#[derive(Clone, Debug)]
pub struct IonClient(Client);

impl IonClient {
    pub fn new(url: &str) -> anyhow::Result<Self> {
        Ok(Self(Client::new(url)?))
    }

    pub fn base_url(&self) -> &str {
        self.0.base_url()
    }

    pub async fn status(&self) -> anyhow::Result<ServerStatusSnapshot> {
        tokio::time::timeout(
            Duration::from_secs(3),
            self.0.request_json("/v1/status", None),
        )
        .await
        .map_err(|_| anyhow::anyhow!("timed out reading ion serve status"))?
    }

    pub fn resident_chat_model(status: &ServerStatusSnapshot) -> &str {
        if status.model_kind.is_none_or(|kind| kind == ModelKind::Text) {
            &status.model_id
        } else {
            ""
        }
    }

    pub async fn benchmark_status(&self) -> anyhow::Result<ServerStatusSnapshot> {
        let status = self.status().await?;
        if !Self::resident_chat_model(&status).is_empty() {
            return Ok(status);
        }
        let model = self.0.model_for("text", None).await?;
        self.0
            .request_json(
                "/v1/models/select",
                Some(&serde_json::json!({"model": model})),
            )
            .await
    }

    pub async fn stream_chat(
        &self,
        opts: &ChatRequestOptions,
        on_delta: impl FnMut(&str),
    ) -> anyhow::Result<(String, ChatTurnStats)> {
        let model = if opts.model.is_empty() {
            self.0.model_for("text", None).await?
        } else {
            opts.model.clone()
        };
        let mut payload = serde_json::json!({
            "model": model,
            "messages": opts.messages,
            "max_tokens": opts.max_tokens,
            "temperature": opts.temperature,
            "top_p": opts.top_p,
            "top_k": opts.top_k,
            "stream": true,
        });
        if let Some(effort) = opts.reasoning_effort {
            payload["reasoning_effort"] = serde_json::json!(effort);
            if effort != crate::ReasoningEffort::Off {
                for (index, message) in opts.messages.iter().enumerate() {
                    if message.role == "assistant" {
                        let (reasoning, content) = message
                            .content
                            .split_once("</think>")
                            .unwrap_or((&message.content, ""));
                        payload["messages"][index]["reasoning_content"] = reasoning.into();
                        payload["messages"][index]["content"] = content.into();
                    }
                }
            }
        }
        self.0.stream_chat(&payload, on_delta).await
    }
}
