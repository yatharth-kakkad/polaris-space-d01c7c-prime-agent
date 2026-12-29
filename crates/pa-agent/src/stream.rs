//! Minimal model-facing streaming surface for the agent loop, mirroring the
//! parts of the TS provider layer the loop consumes. Provider failures are
//! encoded as a terminal `error` event, not thrown; a Rust `StreamFn` may
//! still return `Err`, which the loop treats as a run failure.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, Weak};
use tokio::sync::Notify;

use crate::types::{AssistantMessage, Model, StopReason, ThinkingLevel, ToolCall};

/// Event protocol for a model stream: `Start` before partial updates, then a
/// terminal `Done`/`Error` carrying the final message.
#[derive(Debug, Clone)]
pub enum AssistantMessageEvent {
    Start {
        partial: AssistantMessage,
    },
    TextStart {
        content_index: usize,
        partial: AssistantMessage,
    },
    TextDelta {
        content_index: usize,
        delta: String,
        partial: AssistantMessage,
    },
    TextEnd {
        content_index: usize,
        content: String,
        partial: AssistantMessage,
    },
    ThinkingStart {
        content_index: usize,
        partial: AssistantMessage,
    },
    ThinkingDelta {
        content_index: usize,
        delta: String,
        partial: AssistantMessage,
    },
    ThinkingEnd {
        content_index: usize,
        partial: AssistantMessage,
    },
    ToolCallStart {
        content_index: usize,
        partial: AssistantMessage,
    },
    ToolCallDelta {
        content_index: usize,
        delta: String,
        partial: AssistantMessage,
    },
    ToolCallEnd {
        content_index: usize,
        tool_call: ToolCall,
        partial: AssistantMessage,
    },
    Done {
        reason: StopReason,
        message: AssistantMessage,
    },
    Error {
        reason: StopReason,
        error: AssistantMessage,
    },
}

impl AssistantMessageEvent {
    #[must_use]
    pub fn terminal_message(&self) -> Option<&AssistantMessage> {
        match self {
            AssistantMessageEvent::Done { message, .. } => Some(message),
            AssistantMessageEvent::Error { error, .. } => Some(error),
            _ => None,
        }
    }

    #[must_use]
    pub fn is_delta(&self) -> bool {
        matches!(
            self,
            AssistantMessageEvent::TextStart { .. }
                | AssistantMessageEvent::TextDelta { .. }
                | AssistantMessageEvent::TextEnd { .. }
                | AssistantMessageEvent::ThinkingStart { .. }
                | AssistantMessageEvent::ThinkingDelta { .. }
                | AssistantMessageEvent::ThinkingEnd { .. }
                | AssistantMessageEvent::ToolCallStart { .. }
                | AssistantMessageEvent::ToolCallDelta { .. }
                | AssistantMessageEvent::ToolCallEnd { .. }
        )
    }
}

/// Tool definition sent to the model in the LLM context.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    pub parameters: serde_json::Value,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LlmContext {
    pub system_prompt: Option<String>,
    pub messages: Vec<crate::types::Message>,
    pub tools: Vec<ToolDefinition>,
}

/// Provider response as the response hook sees it (the pa-ai mirror lives
/// in `pa-types`).
#[derive(Debug, Clone)]
pub struct ProviderResponse {
    pub status: u16,
    /// Ordered (`BTreeMap`): response metadata can serialize into failure
    /// diagnostics on the wire; unordered iteration would leak random key
    /// order into the bytes.
    pub headers: std::collections::BTreeMap<String, String>,
}

/// Hook invoked with the outbound provider payload before sending; return
/// `Some` to replace the payload. The payload crosses in its wire shape
/// (JSON), not as a provider-crate type.
pub type OnPayloadHook =
    std::sync::Arc<dyn Fn(serde_json::Value, &Model) -> Option<serde_json::Value> + Send + Sync>;

/// Hook invoked after the HTTP response is received and before the body is
/// read.
pub type OnResponseHook = std::sync::Arc<dyn Fn(ProviderResponse, &Model) + Send + Sync>;

/// Stream request options (subset of the TS `SimpleStreamOptions` the loop
/// uses, plus the request hooks the TS options carry).
#[derive(Clone)]
pub struct StreamRequestOptions {
    pub temperature: Option<f64>,
    pub max_tokens: Option<u64>,
    pub reasoning: ThinkingLevel,
    pub session_id: Option<String>,
    /// The requested provider transport; `None` leaves it to the provider.
    pub transport: Option<crate::types::Transport>,
    /// The requested provider service tier; `None` means no tier request.
    pub service_tier: Option<crate::types::ServiceTier>,
    pub api_key: Option<String>,
    pub signal: crate::abort::AbortSignal,
    pub on_payload: Option<OnPayloadHook>,
    pub on_response: Option<OnResponseHook>,
    /// Extra request headers (TS `SimpleStreamOptions.headers`), merged
    /// over the provider's auth-resolved headers at the adapter seam.
    pub headers: Option<std::collections::BTreeMap<String, String>>,
}

impl std::fmt::Debug for StreamRequestOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamRequestOptions")
            .field("temperature", &self.temperature)
            .field("max_tokens", &self.max_tokens)
            .field("reasoning", &self.reasoning)
            .field("session_id", &self.session_id)
            .field("transport", &self.transport)
            .field("service_tier", &self.service_tier)
            .field("api_key", &self.api_key.as_ref().map(|_| "<set>"))
            .field("signal", &self.signal)
            .field("on_payload", &self.on_payload.is_some())
            .field("on_response", &self.on_response.is_some())
            .field("headers", &self.headers)
            .finish()
    }
}

impl Default for StreamRequestOptions {
    fn default() -> Self {
        StreamRequestOptions {
            temperature: None,
            max_tokens: None,
            reasoning: ThinkingLevel::Off,
            session_id: None,
            transport: None,
            service_tier: None,
            api_key: None,
            signal: crate::abort::AbortSignal::never(),
            on_payload: None,
            on_response: None,
            headers: None,
        }
    }
}

/// The streaming surface the agent loop consumes.
///
/// `next_event` returns `None` when the event sequence is exhausted; `result`
/// must resolve after a terminal event. A stream that ends without one
/// returns an error (the TS version would hang forever).
pub trait ModelStream: Send {
    fn next_event(&mut self) -> crate::BoxFut<'_, Option<AssistantMessageEvent>>;
    /// Final assistant message; resolves after a terminal `done`/`error` event
    /// or an explicit `end(result)`.
    fn result(&mut self) -> crate::BoxFut<'_, anyhow::Result<AssistantMessage>>;
    /// Close/cancel the underlying stream, used when the agent aborts
    /// mid-stream. Must be idempotent.
    fn close(&mut self) {}
}

pub type StreamFn = Arc<
    dyn Fn(
            Model,
            LlmContext,
            StreamRequestOptions,
        ) -> crate::BoxFut<'static, anyhow::Result<Box<dyn ModelStream>>>
        + Send
        + Sync,
>;

#[derive(Default)]
struct StreamState {
    queue: VecDeque<AssistantMessageEvent>,
    result: Option<AssistantMessage>,
    closed: bool,
}

#[derive(Default)]
struct Shared {
    state: Mutex<StreamState>,
    // next_event and result borrow the sole reader exclusively. A single
    // permit covers any number of updates between checking state and awaiting.
    ready: Notify,
}

impl Shared {
    fn end(&self, result: Option<AssistantMessage>) {
        // The last producer can disappear during unwinding.
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.closed = true;
        if state.result.is_none() {
            state.result = result;
        }
        drop(state);
        self.ready.notify_one();
    }
}

// Only handles keep the producer alive. They must not retain a dropped
// reader's queue or keep appending to it.
struct Producer {
    shared: Weak<Shared>,
}

impl Drop for Producer {
    fn drop(&mut self) {
        if let Some(shared) = self.shared.upgrade() {
            shared.end(/*result*/ None);
        }
    }
}

/// Producer handle of an [`AssistantMessageEventStream`].
#[derive(Clone)]
pub struct AssistantMessageEventStreamHandle {
    producer: Arc<Producer>,
}

/// Consumer side of the event stream; implements [`ModelStream`].
pub struct AssistantMessageEventStream {
    shared: Arc<Shared>,
}

#[must_use]
pub fn event_stream() -> (
    AssistantMessageEventStreamHandle,
    AssistantMessageEventStream,
) {
    let shared = Arc::new(Shared::default());
    let producer = Arc::new(Producer {
        shared: Arc::downgrade(&shared),
    });
    (
        AssistantMessageEventStreamHandle { producer },
        AssistantMessageEventStream { shared },
    )
}

impl AssistantMessageEventStreamHandle {
    /// Push an event. Ignored after the stream was ended or closed, and
    /// after a terminal event resolved the result.
    ///
    /// # Panics
    ///
    /// Panics if the stream state mutex is poisoned.
    pub fn push(&self, event: AssistantMessageEvent) {
        let Some(shared) = self.producer.shared.upgrade() else {
            return;
        };
        let mut state = shared.state.lock().unwrap();
        if state.closed || state.result.is_some() {
            return;
        }
        // Publish the event and its verdict together before any synchronous
        // wake can call end() or re-poll the reader.
        state.result = event.terminal_message().cloned();
        state.queue.push_back(event);
        drop(state);
        shared.ready.notify_one();
    }

    /// End the stream, optionally resolving `result()`. Already-queued
    /// events are still yielded by the consumer before iteration finishes.
    pub fn end(&self, result: Option<AssistantMessage>) {
        if let Some(shared) = self.producer.shared.upgrade() {
            shared.end(result);
        }
    }
}

impl ModelStream for AssistantMessageEventStream {
    fn next_event(&mut self) -> crate::BoxFut<'_, Option<AssistantMessageEvent>> {
        Box::pin(async {
            loop {
                {
                    let mut state = self.shared.state.lock().unwrap();
                    if let Some(event) = state.queue.pop_front() {
                        return Some(event);
                    }
                    if state.closed {
                        return None;
                    }
                }
                self.shared.ready.notified().await;
            }
        })
    }

    fn result(&mut self) -> crate::BoxFut<'_, anyhow::Result<AssistantMessage>> {
        Box::pin(async {
            loop {
                {
                    let state = self.shared.state.lock().unwrap();
                    if let Some(message) = &state.result {
                        return Ok(message.clone());
                    }
                    if state.closed {
                        anyhow::bail!(
                            "Assistant message event stream ended without a terminal done/error event"
                        );
                    }
                }
                self.shared.ready.notified().await;
            }
        })
    }

    fn close(&mut self) {
        self.shared.end(/*result*/ None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::task::{Context, Poll, Wake, Waker};

    #[test]
    fn accepted_terminal_precedes_reentrant_end() {
        struct EndOnWake {
            handle: AssistantMessageEventStreamHandle,
            task: std::sync::Mutex<Option<crate::BoxFut<'static, ()>>>,
        }

        impl Wake for EndOnWake {
            fn wake(self: Arc<Self>) {
                let Some(mut task) = self.task.lock().unwrap().take() else {
                    return;
                };
                self.handle.end(/*result*/ None);
                let mut cx = Context::from_waker(Waker::noop());
                assert!(task.as_mut().poll(&mut cx).is_ready());
            }
        }

        let (handle, mut stream) = event_stream();
        let executor = Arc::new(EndOnWake {
            handle: handle.clone(),
            task: std::sync::Mutex::new(None),
        });
        let waker = Waker::from(Arc::clone(&executor));
        let mut task: crate::BoxFut<'static, ()> = Box::pin(async move {
            let Some(AssistantMessageEvent::Done { message, .. }) = stream.next_event().await
            else {
                panic!("accepted terminal must arrive before EOF");
            };
            assert!(stream.next_event().await.is_none());
            assert_eq!(stream.result().await.unwrap(), message);
        });
        assert!(task
            .as_mut()
            .poll(&mut Context::from_waker(&waker))
            .is_pending());
        *executor.task.lock().unwrap() = Some(task);
        handle.push(AssistantMessageEvent::Done {
            reason: StopReason::Stop,
            message: serde_json::from_value(serde_json::json!({
                "content": [], "usage": {}, "stopReason": "stop", "timestamp": 0,
            }))
            .unwrap(),
        });
        assert!(executor.task.lock().unwrap().is_none());
    }

    #[test]
    fn orphaned_event_stream_fails_without_a_terminal() {
        struct WakeFlag(AtomicBool);
        impl Wake for WakeFlag {
            fn wake(self: Arc<Self>) {
                self.0.store(true, Ordering::Relaxed);
            }
        }
        let flag = Arc::new(WakeFlag(AtomicBool::new(false)));
        let waker = Waker::from(Arc::clone(&flag));
        let mut cx = Context::from_waker(&waker);
        let (handle, mut stream) = event_stream();
        let last = handle.clone();
        drop(handle);
        let mut result = stream.result();
        assert!(result.as_mut().poll(&mut cx).is_pending());
        drop(last);
        assert!(flag.0.load(Ordering::Relaxed), "result waiter not woken");
        assert!(matches!(result.as_mut().poll(&mut cx), Poll::Ready(Err(_))));
        drop(result);
        assert!(matches!(
            stream.next_event().as_mut().poll(&mut cx),
            Poll::Ready(None)
        ));
    }
}
