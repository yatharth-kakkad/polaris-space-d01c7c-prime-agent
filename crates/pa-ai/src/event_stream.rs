//! Assistant message event stream: `start` first, then partial updates, terminating with exactly
//! one of `done` (success) or `error` (failure/abort). The event type is owned by `pa-types`, so
//! the helpers below are an extension trait.

use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context as TaskContext, Poll, Waker};

use futures::Stream;
use serde_json::Map;

pub use crate::types::{AssistantContent, AssistantMessage, AssistantMessageEvent, StopReason};
use crate::utils_inner::diagnostics::create_assistant_message_diagnostic;

/// Provider-side helpers over the shared [`AssistantMessageEvent`] wire enum.
pub trait AssistantMessageEventExt {
    /// Stable event-type name matching the TS wire `type` tag.
    fn event_type(&self) -> &'static str;
    fn is_terminal(&self) -> bool;
    fn terminal_message(&self) -> Option<AssistantMessage>;
    fn partial(&self) -> &AssistantMessage;
    fn content_index(&self) -> Option<u64>;
    fn delta(&self) -> Option<&str>;
}

impl AssistantMessageEventExt for AssistantMessageEvent {
    fn event_type(&self) -> &'static str {
        match self {
            AssistantMessageEvent::Start { .. } => "start",
            AssistantMessageEvent::TextStart { .. } => "text_start",
            AssistantMessageEvent::TextDelta { .. } => "text_delta",
            AssistantMessageEvent::TextEnd { .. } => "text_end",
            AssistantMessageEvent::ThinkingStart { .. } => "thinking_start",
            AssistantMessageEvent::ThinkingDelta { .. } => "thinking_delta",
            AssistantMessageEvent::ThinkingEnd { .. } => "thinking_end",
            AssistantMessageEvent::ToolcallStart { .. } => "toolcall_start",
            AssistantMessageEvent::ToolcallDelta { .. } => "toolcall_delta",
            AssistantMessageEvent::ToolcallEnd { .. } => "toolcall_end",
            AssistantMessageEvent::Done { .. } => "done",
            AssistantMessageEvent::Error { .. } => "error",
        }
    }

    fn is_terminal(&self) -> bool {
        matches!(
            self,
            AssistantMessageEvent::Done { .. } | AssistantMessageEvent::Error { .. }
        )
    }

    fn terminal_message(&self) -> Option<AssistantMessage> {
        match self {
            AssistantMessageEvent::Done { message, .. } => Some(message.clone()),
            AssistantMessageEvent::Error { error, .. } => Some(error.clone()),
            _ => None,
        }
    }

    fn partial(&self) -> &AssistantMessage {
        match self {
            AssistantMessageEvent::Start { partial }
            | AssistantMessageEvent::TextStart { partial, .. }
            | AssistantMessageEvent::TextDelta { partial, .. }
            | AssistantMessageEvent::TextEnd { partial, .. }
            | AssistantMessageEvent::ThinkingStart { partial, .. }
            | AssistantMessageEvent::ThinkingDelta { partial, .. }
            | AssistantMessageEvent::ThinkingEnd { partial, .. }
            | AssistantMessageEvent::ToolcallStart { partial, .. }
            | AssistantMessageEvent::ToolcallDelta { partial, .. }
            | AssistantMessageEvent::ToolcallEnd { partial, .. }
            | AssistantMessageEvent::Done {
                message: partial, ..
            }
            | AssistantMessageEvent::Error { error: partial, .. } => partial,
        }
    }

    fn content_index(&self) -> Option<u64> {
        match self {
            AssistantMessageEvent::TextStart { content_index, .. }
            | AssistantMessageEvent::TextDelta { content_index, .. }
            | AssistantMessageEvent::TextEnd { content_index, .. }
            | AssistantMessageEvent::ThinkingStart { content_index, .. }
            | AssistantMessageEvent::ThinkingDelta { content_index, .. }
            | AssistantMessageEvent::ThinkingEnd { content_index, .. }
            | AssistantMessageEvent::ToolcallStart { content_index, .. }
            | AssistantMessageEvent::ToolcallDelta { content_index, .. }
            | AssistantMessageEvent::ToolcallEnd { content_index, .. } => Some(*content_index),
            _ => None,
        }
    }

    fn delta(&self) -> Option<&str> {
        match self {
            AssistantMessageEvent::TextDelta { delta, .. }
            | AssistantMessageEvent::ThinkingDelta { delta, .. }
            | AssistantMessageEvent::ToolcallDelta { delta, .. } => Some(delta),
            _ => None,
        }
    }
}

fn into_terminal_message(event: AssistantMessageEvent) -> Option<AssistantMessage> {
    match event {
        AssistantMessageEvent::Done { message, .. } => Some(message),
        AssistantMessageEvent::Error { error, .. } => Some(error),
        AssistantMessageEvent::Start { .. }
        | AssistantMessageEvent::TextStart { .. }
        | AssistantMessageEvent::TextDelta { .. }
        | AssistantMessageEvent::TextEnd { .. }
        | AssistantMessageEvent::ThinkingStart { .. }
        | AssistantMessageEvent::ThinkingDelta { .. }
        | AssistantMessageEvent::ThinkingEnd { .. }
        | AssistantMessageEvent::ToolcallStart { .. }
        | AssistantMessageEvent::ToolcallDelta { .. }
        | AssistantMessageEvent::ToolcallEnd { .. } => None,
    }
}

#[derive(Default)]
struct SharedState {
    done: bool,
    events_discarded: bool,
    // Only the identity from Start, never a growing partial or a tool preview.
    api: String,
    provider: String,
    model: String,
    queue: VecDeque<AssistantMessageEvent>,
    waker: Option<Waker>,
    resolved: Option<AssistantMessage>,
    // result(self) consumes the only reader.
    waiter: Option<tokio::sync::oneshot::Sender<AssistantMessage>>,
}

impl SharedState {
    /// Push a terminal event's message as the final result. First writer wins.
    fn resolve(&mut self, message: AssistantMessage) {
        self.resolved.get_or_insert(message);
    }

    // Both send and wake can synchronously re-enter the stream.
    fn notify(mut state: std::sync::MutexGuard<'_, Self>) {
        let waker = state.waker.take();
        let Self {
            resolved, waiter, ..
        } = &mut *state;
        let delivery = resolved
            .as_ref()
            .and_then(|message| waiter.take().map(|tx| (tx, message.clone())));
        drop(state);
        if let Some((tx, message)) = delivery {
            let _ = tx.send(message);
        }
        if let Some(waker) = waker {
            waker.wake();
        }
    }

    fn push(&mut self, event: AssistantMessageEvent) {
        if self.done {
            return;
        }
        if let AssistantMessageEvent::Start { partial } = &event {
            self.api.clone_from(&partial.api);
            self.provider.clone_from(&partial.provider);
            self.model.clone_from(&partial.model);
        }
        if self.events_discarded {
            if let Some(message) = into_terminal_message(event) {
                self.done = true;
                self.resolve(message);
            }
            return;
        }
        if event.is_terminal() {
            self.done = true;
            if let Some(message) = event.terminal_message() {
                self.resolve(message);
            }
        }
        self.queue.push_back(event);
    }
}

struct Shared {
    wants_events: AtomicBool,
    state: Mutex<SharedState>,
}

impl Shared {
    fn push(&self, event: AssistantMessageEvent) {
        if !self.wants_events.load(Ordering::Acquire)
            && !event.is_terminal()
            && !matches!(event, AssistantMessageEvent::Start { .. })
        {
            return;
        }
        let mut state = self.state.lock().unwrap();
        state.push(event);
        SharedState::notify(state);
    }

    fn end(&self, result: Option<AssistantMessage>) {
        let mut state = self.state.lock().unwrap();
        state.done = true;
        if let Some(result) = result {
            state.resolve(result);
        }
        SharedState::notify(state);
    }

    fn discard_events(&self) {
        self.wants_events.store(false, Ordering::Release);
        if let Ok(mut state) = self.state.lock() {
            state.events_discarded = true;
            state.queue = VecDeque::new();
            let waker = state.waker.take();
            drop(state);
            drop(waker);
        }
    }

    fn try_result(&self) -> Option<AssistantMessage> {
        self.state.lock().unwrap().resolved.clone()
    }
}

// Only writer clones own this guard. The reader and result future can keep
// Shared alive without masking the loss of the last producer.
struct Producer {
    shared: Arc<Shared>,
}

impl Drop for Producer {
    fn drop(&mut self) {
        // This guard can run while a producer task is unwinding.
        let mut state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.done {
            return;
        }
        let mut error = initial_assistant_message(&state.api, &state.provider, &state.model);
        error.stop_reason = StopReason::Error;
        error.error_message =
            Some("Assistant message producer exited without a terminal event".into());
        // This is a local lifecycle failure, not a retryable provider failure.
        error.diagnostics = Some(vec![create_assistant_message_diagnostic(
            "agent_lifecycle_failure",
            /*error*/ None,
            /*details*/ None,
        )]);
        state.push(AssistantMessageEvent::Error {
            reason: crate::types::ErrorStopReason::Error,
            error,
        });
        SharedState::notify(state);
    }
}

#[derive(Clone)]
pub struct AssistantMessageEventWriter {
    inner: Arc<Producer>,
}

impl AssistantMessageEventWriter {
    /// Queue an event; events pushed after the stream terminated are
    /// dropped.
    pub fn push(&self, event: AssistantMessageEvent) {
        self.inner.shared.push(event);
    }

    /// Queue a non-terminal event only while an event reader remains active,
    /// avoiding partial `AssistantMessage` snapshot clones in result-only mode.
    pub(crate) fn push_partial(&self, build: impl FnOnce() -> AssistantMessageEvent) {
        if self.inner.shared.wants_events.load(Ordering::Acquire) {
            self.inner.shared.push(build());
        }
    }

    pub fn end(&self, result: Option<AssistantMessage>) {
        self.inner.shared.end(result);
    }

    pub fn is_done(&self) -> bool {
        self.inner.shared.state.lock().unwrap().done
    }
}

/// Async iterable stream of [`AssistantMessageEvent`] with a
/// final-result future.
pub struct AssistantMessageEventStream {
    shared: Arc<Shared>,
}

impl Drop for AssistantMessageEventStream {
    fn drop(&mut self) {
        self.shared.discard_events();
    }
}

impl AssistantMessageEventStream {
    /// Create a linked writer/stream pair. Losing the last writer without
    /// a terminal event or explicit end reports a terminal error.
    #[must_use]
    pub fn new() -> (AssistantMessageEventWriter, Self) {
        let shared = Arc::new(Shared {
            wants_events: AtomicBool::new(true),
            state: Mutex::new(SharedState::default()),
        });
        (
            AssistantMessageEventWriter {
                inner: Arc::new(Producer {
                    shared: Arc::clone(&shared),
                }),
            },
            Self { shared },
        )
    }

    pub async fn collect(mut self) -> Vec<AssistantMessageEvent> {
        let mut events = Vec::new();
        while let Some(event) = self.next_event().await {
            events.push(event);
        }
        events
    }

    /// Await the next event, or None once the stream terminated.
    pub async fn next_event(&mut self) -> Option<AssistantMessageEvent> {
        futures::future::poll_fn(|cx| self.poll_next_event(cx)).await
    }

    /// Poll for the next queued event, or `None` once the stream terminated.
    ///
    /// # Panics
    ///
    /// Panics if the shared-state `Mutex` is poisoned.
    pub fn poll_next_event(
        &mut self,
        cx: &mut TaskContext<'_>,
    ) -> Poll<Option<AssistantMessageEvent>> {
        // Cloning or dropping a task waker can run arbitrary code too.
        let waker = cx.waker().clone();
        let mut state = self.shared.state.lock().unwrap();
        if let Some(event) = state.queue.pop_front() {
            return Poll::Ready(Some(event));
        }
        if state.done {
            return Poll::Ready(None);
        }
        let previous = state.waker.replace(waker);
        drop(state);
        drop(previous);
        Poll::Pending
    }

    /// Await the final assistant message carried by the terminal event.
    ///
    /// An explicit `end(None)` without a terminal leaves the result pending
    /// unless a writer later provides `end(Some(message))`.
    ///
    /// # Panics
    ///
    /// Panics if the shared-state `Mutex` is poisoned.
    pub fn result(self) -> impl Future<Output = AssistantMessage> + Send {
        let shared = Arc::clone(&self.shared);
        drop(self);
        async move {
            if let Some(message) = shared.try_result() {
                return message;
            }
            let (tx, rx) = tokio::sync::oneshot::channel();
            {
                let mut state = shared.state.lock().unwrap();
                if let Some(message) = &state.resolved {
                    return message.clone();
                }
                state.waiter = Some(tx);
            }
            if let Ok(message) = rx.await {
                message
            } else {
                // Sender dropped without send: re-check the resolved slot.
                shared
                    .try_result()
                    .expect("event stream resolved without a final message")
            }
        }
    }
}

impl Default for AssistantMessageEventStream {
    /// A writerless stream reports the same error as a dropped producer.
    fn default() -> Self {
        Self::new().1
    }
}

impl Stream for AssistantMessageEventStream {
    type Item = AssistantMessageEvent;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Option<Self::Item>> {
        self.poll_next_event(cx)
    }
}

pub fn create_assistant_message_event_stream(
) -> (AssistantMessageEventWriter, AssistantMessageEventStream) {
    AssistantMessageEventStream::new()
}

/// Initial assistant message shape shared by every provider.
pub fn initial_assistant_message(api: &str, provider: &str, model_id: &str) -> AssistantMessage {
    // Epoch millis fit u64 for ~584 million years; the u128 duration's millis are the wire's u64 convention.
    #[allow(clippy::cast_possible_truncation)]
    let timestamp_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64);
    AssistantMessage {
        content: Vec::new(),
        api: api.to_string(),
        provider: provider.to_string(),
        model: model_id.to_string(),
        response_model: None,
        response_id: None,
        diagnostics: None,
        usage: crate::types::Usage::default(),
        stop_reason: StopReason::Stop,
        stop_reason_raw: None,
        error_message: None,
        timestamp: timestamp_ms,
        rest: Map::default(),
    }
}

#[allow(dead_code)] // provider constructors use this once each port lands
pub fn empty_content() -> Vec<AssistantContent> {
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{AssistantContent, DoneStopReason, ErrorStopReason, TextContent, Usage};
    use std::task::Wake;

    struct WakeFlag {
        shared: std::sync::Weak<Shared>,
        woken_unlocked: AtomicBool,
    }

    impl WakeFlag {
        fn new(stream: &AssistantMessageEventStream) -> Arc<Self> {
            Arc::new(Self {
                shared: Arc::downgrade(&stream.shared),
                woken_unlocked: AtomicBool::new(false),
            })
        }
    }

    impl Wake for WakeFlag {
        fn wake(self: Arc<Self>) {
            // A synchronous executor can immediately poll the stream again.
            let shared = self.shared.upgrade().unwrap();
            self.woken_unlocked
                .store(shared.state.try_lock().is_ok(), Ordering::Relaxed);
        }
    }

    fn sample_message(text: &str) -> AssistantMessage {
        AssistantMessage {
            content: vec![AssistantContent::Text(TextContent {
                text: text.to_string(),
                text_signature: None,
                rest: Map::default(),
            })],
            api: "test".into(),
            provider: "test".into(),
            model: "test-model".into(),
            response_model: None,
            response_id: None,
            diagnostics: None,
            usage: Usage::default(),
            stop_reason: StopReason::Stop,
            stop_reason_raw: None,
            error_message: None,
            timestamp: 0,
            rest: Map::default(),
        }
    }

    #[tokio::test]
    async fn streams_events_in_order_and_resolves_result() {
        let (writer, mut stream) = AssistantMessageEventStream::new();
        let final_message = sample_message("hi");
        let start_message = sample_message("");
        writer.push(AssistantMessageEvent::Start {
            partial: start_message.clone(),
        });
        writer.push(AssistantMessageEvent::TextDelta {
            content_index: 0,
            delta: "hi".into(),
            partial: start_message,
        });
        writer.push(AssistantMessageEvent::Done {
            reason: DoneStopReason::Stop,
            message: final_message.clone(),
        });

        let mut types = Vec::new();
        while let Some(event) = stream.next_event().await {
            types.push(event.event_type().to_string());
        }
        assert_eq!(types, vec!["start", "text_delta", "done"]);
        assert_eq!(final_message.content.len(), 1);
    }

    #[test]
    fn replacing_and_discarding_pending_wakers_releases_them_outside_the_lock() {
        struct DropProbe(std::sync::Weak<Shared>, Arc<AtomicBool>);

        impl Wake for DropProbe {
            fn wake(self: Arc<Self>) {
                panic!("superseded waker should not be woken");
            }
        }

        impl Drop for DropProbe {
            fn drop(&mut self) {
                let shared = self.0.upgrade().unwrap();
                self.1
                    .store(shared.state.try_lock().is_ok(), Ordering::Relaxed);
            }
        }

        let (_writer, mut stream) = AssistantMessageEventStream::new();
        let replaced = Arc::new(AtomicBool::new(false));
        let discarded = Arc::new(AtomicBool::new(false));
        for flag in [&replaced, &discarded] {
            let waker = Waker::from(Arc::new(DropProbe(
                Arc::downgrade(&stream.shared),
                Arc::clone(flag),
            )));
            let mut cx = TaskContext::from_waker(&waker);
            assert!(stream.poll_next_event(&mut cx).is_pending());
        }
        drop(stream);
        assert!(replaced.load(Ordering::Relaxed));
        assert!(discarded.load(Ordering::Relaxed));
    }

    #[test]
    fn orphaned_event_stream_wakes_the_reader_with_a_terminal_error() {
        let (writer, mut stream) = AssistantMessageEventStream::new();
        let flag = WakeFlag::new(&stream);
        let waker = Waker::from(Arc::clone(&flag));
        let mut cx = TaskContext::from_waker(&waker);
        let last = writer.clone();
        let partial = sample_message("unfinished");
        writer.push(AssistantMessageEvent::Start {
            partial: partial.clone(),
        });
        drop(writer);
        assert!(matches!(
            stream.poll_next_event(&mut cx),
            Poll::Ready(Some(AssistantMessageEvent::Start { .. }))
        ));
        assert!(stream.poll_next_event(&mut cx).is_pending());
        drop(last);
        assert!(flag.woken_unlocked.load(Ordering::Relaxed));
        let Poll::Ready(Some(AssistantMessageEvent::Error {
            reason: ErrorStopReason::Error,
            error,
        })) = stream.poll_next_event(&mut cx)
        else {
            panic!("expected a terminal error");
        };
        assert_eq!(error.stop_reason, StopReason::Error);
        assert_eq!(error.model, partial.model);
        assert!(error.content.is_empty());
        assert!(error.error_message.is_some());
        assert!(error.diagnostics.as_ref().is_some_and(|diagnostics| {
            diagnostics
                .iter()
                .any(|diagnostic| diagnostic.type_ == "agent_lifecycle_failure")
        }));
        assert_eq!(stream.poll_next_event(&mut cx), Poll::Ready(None));
        assert_eq!(
            std::pin::pin!(stream.result()).poll(&mut cx),
            Poll::Ready(error)
        );
    }

    #[test]
    fn orphaned_event_stream_wakes_result_only_unless_explicitly_ended() {
        let (writer, stream) = AssistantMessageEventStream::new();
        let flag = WakeFlag::new(&stream);
        let waker = Waker::from(Arc::clone(&flag));
        let mut cx = TaskContext::from_waker(&waker);
        let mut result = std::pin::pin!(stream.result());
        assert!(result.as_mut().poll(&mut cx).is_pending());
        drop(writer);
        assert!(flag.woken_unlocked.load(Ordering::Relaxed));
        assert!(matches!(
            result.poll(&mut cx),
            Poll::Ready(AssistantMessage {
                stop_reason: StopReason::Error,
                ..
            })
        ));

        let (writer, stream) = AssistantMessageEventStream::new();
        writer.end(None);
        drop(writer);
        assert!(std::pin::pin!(stream.result()).poll(&mut cx).is_pending());
    }

    #[tokio::test]
    async fn drops_events_after_done() {
        let (writer, mut stream) = AssistantMessageEventStream::new();
        writer.push(AssistantMessageEvent::Done {
            reason: DoneStopReason::Stop,
            message: sample_message("done"),
        });
        assert!(writer.is_done());
        writer.push(AssistantMessageEvent::Start {
            partial: sample_message(""),
        });
        let first = stream.next_event().await.unwrap();
        assert_eq!(first.event_type(), "done");
        assert!(stream.next_event().await.is_none());
    }

    #[tokio::test]
    async fn result_discards_queued_partials_and_skips_new_snapshots() {
        let (writer, stream) = AssistantMessageEventStream::new();
        writer.push_partial(|| AssistantMessageEvent::Start {
            partial: sample_message(""),
        });
        let state = &writer.inner.shared.state;
        assert_eq!(state.lock().unwrap().queue.len(), 1);

        let result_future = stream.result();
        assert!(
            state.lock().unwrap().queue.is_empty(),
            "entering result-only mode clears already-queued partials"
        );

        let mut built_snapshots = 0usize;
        for _ in 0..32 {
            writer.push_partial(|| {
                built_snapshots += 1;
                AssistantMessageEvent::TextDelta {
                    content_index: 0,
                    delta: "chunk".into(),
                    partial: sample_message("growing"),
                }
            });
            writer.push(AssistantMessageEvent::TextDelta {
                content_index: 0,
                delta: "direct".into(),
                partial: sample_message("growing"),
            });
        }
        assert_eq!(built_snapshots, 0);
        assert!(state.lock().unwrap().queue.is_empty());

        let expected = sample_message("final");
        writer.push(AssistantMessageEvent::Done {
            reason: DoneStopReason::Stop,
            message: expected.clone(),
        });
        assert!(state.lock().unwrap().queue.is_empty());
        writer.end(None);
        drop(writer);
        assert_eq!(result_future.await, expected);
    }
}
