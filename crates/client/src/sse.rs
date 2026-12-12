use anyhow::{Context, bail, ensure};
use serde_json::Value;

use crate::{Client, transport_error};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SseEnd {
    EndOfBody,
    Done,
}

#[derive(Default)]
struct Decoder {
    line: Vec<u8>,
    data: Vec<u8>,
    skip_lf: bool,
    started: bool,
}

impl Decoder {
    fn push(
        &mut self,
        bytes: &[u8],
        on_data: &mut impl FnMut(&str) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        for &byte in bytes {
            if std::mem::take(&mut self.skip_lf) && byte == b'\n' {
                continue;
            }
            if matches!(byte, b'\r' | b'\n') {
                self.skip_lf = byte == b'\r';
                self.finish_line(on_data)?;
                self.line.clear();
            } else {
                self.line.push(byte);
            }
        }
        Ok(())
    }

    fn finish_line(
        &mut self,
        on_data: &mut impl FnMut(&str) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        let line = if std::mem::replace(&mut self.started, true) {
            &self.line
        } else {
            self.line
                .strip_prefix(b"\xef\xbb\xbf")
                .unwrap_or(&self.line)
        };
        if line.is_empty() {
            if self.data.pop().is_some() {
                let data = std::str::from_utf8(&self.data).context("invalid UTF-8 in SSE data")?;
                on_data(data)?;
                self.data.clear();
            }
        } else if let Some(data) = line
            .strip_prefix(b"data:")
            .or_else(|| (line == b"data").then_some(&[][..]))
        {
            self.data
                .extend_from_slice(data.strip_prefix(b" ").unwrap_or(data));
            self.data.push(b'\n');
        }
        Ok(())
    }

    fn finish(self) -> anyhow::Result<()> {
        ensure!(
            self.line.is_empty() && self.data.is_empty(),
            "SSE stream ended with an unterminated event"
        );
        Ok(())
    }
}

impl Client {
    pub async fn stream_sse_json(
        &self,
        path: &str,
        body: Option<&Value>,
        mut on_event: impl FnMut(Value) -> anyhow::Result<()>,
    ) -> anyhow::Result<SseEnd> {
        let mut response = self.request(path, body, "text/event-stream").await?;
        let mut decoder = Decoder::default();
        let mut end = SseEnd::EndOfBody;
        let mut on_data = |data: &str| {
            let data = data.trim();
            if end != SseEnd::Done && !data.is_empty() {
                if data == "[DONE]" {
                    end = SseEnd::Done;
                } else {
                    let json: Value =
                        serde_json::from_str(data).context("malformed JSON in SSE event")?;
                    if let Some(message) = json["error"]["message"].as_str() {
                        bail!("{message}");
                    }
                    on_event(json)?;
                }
            }
            Ok(())
        };
        while let Some(bytes) = response
            .chunk()
            .await
            .map_err(|err| transport_error(err, format_args!("read SSE response from {path}")))?
        {
            decoder.push(&bytes, &mut on_data)?;
        }
        decoder.finish()?;
        Ok(end)
    }
}
