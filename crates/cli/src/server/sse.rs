use std::convert::Infallible;

use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::{StreamExt, once};

pub(super) fn sse_response(rx: mpsc::Receiver<Result<Event, Infallible>>) -> Response {
    let events = ReceiverStream::new(rx).chain(once(Ok(Event::default().data("[DONE]"))));
    Sse::new(events)
        .keep_alive(KeepAlive::default())
        .into_response()
}
