mod generation;
mod sse;

use std::{fmt, time::Duration};

use anyhow::{Context, anyhow, bail, ensure};
use reqwest::{Response, Url, header, redirect};
use serde::de::DeserializeOwned;
use serde_json::Value;

pub use generation::ChatStats;
pub use sse::SseEnd;

#[derive(Clone, Debug)]
pub struct Client {
    base_url: Url,
    http: reqwest::Client,
}

impl Client {
    pub fn new(base_url: &str) -> anyhow::Result<Self> {
        let mut base_url = Url::parse(base_url.trim()).context("invalid ion serve URL")?;
        ensure!(
            base_url.scheme() == "http" && base_url.host().is_some(),
            "ion serve requires an http:// URL with a host"
        );
        base_url.set_path("/");
        base_url.set_query(None);
        base_url.set_fragment(None);
        let http = reqwest::Client::builder()
            .http1_only()
            .no_proxy()
            .redirect(redirect::Policy::none())
            .connect_timeout(Duration::from_secs(5))
            .read_timeout(Duration::from_secs(600))
            .build()?;
        Ok(Self { base_url, http })
    }

    pub fn base_url(&self) -> &str {
        self.base_url.as_str().trim_end_matches('/')
    }

    pub async fn request_json<T: DeserializeOwned>(
        &self,
        path: &str,
        body: Option<&Value>,
    ) -> anyhow::Result<T> {
        self.request(path, body, "application/json")
            .await?
            .json()
            .await
            .map_err(|err| transport_error(err, format_args!("read JSON response from {path}")))
    }

    pub async fn download(&self, path: &str) -> anyhow::Result<Vec<u8>> {
        Ok(self
            .request(path, None, "*/*")
            .await?
            .bytes()
            .await
            .map_err(|err| transport_error(err, format_args!("read download from {path}")))?
            .into())
    }

    async fn request(
        &self,
        path: &str,
        body: Option<&Value>,
        accept: &str,
    ) -> anyhow::Result<Response> {
        let url = self.base_url.join(path)?;
        ensure!(
            url.origin() == self.base_url.origin(),
            "ion serve response points outside {}: {path}",
            self.base_url()
        );
        let request = match body {
            Some(json) => self.http.post(url).json(json),
            None => self.http.get(url),
        };
        let response = request
            .header(header::ACCEPT, accept)
            .send()
            .await
            .map_err(|err| {
                transport_error(
                    err,
                    format_args!("request {path} from ion serve at {}", self.base_url()),
                )
            })?;
        let status = response.status();
        if status.is_success() {
            return Ok(response);
        }
        let bytes = response.bytes().await.map_err(|err| {
            transport_error(err, format_args!("read HTTP {status} response from {path}"))
        })?;
        let json = serde_json::from_slice::<Value>(&bytes).ok();
        let text = String::from_utf8_lossy(&bytes);
        let detail = json.as_ref().and_then(api_error).unwrap_or(text.trim());
        if detail.is_empty() {
            bail!("HTTP {status} from {path}");
        }
        bail!("HTTP {status} from {path}: {detail}");
    }
}

fn transport_error(err: reqwest::Error, action: fmt::Arguments<'_>) -> anyhow::Error {
    anyhow!("{action}: {:#}", anyhow::Error::new(err))
}

fn api_error(json: &Value) -> Option<&str> {
    json["error"]["message"]
        .as_str()
        .or_else(|| json["error"].as_str())
}
