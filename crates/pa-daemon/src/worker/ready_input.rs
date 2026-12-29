//! Offer a fully inline inbox arrival at an already-required tool continuation.

use super::inbox_router::{
    delivered_notice_text_for_route, is_success, notice_text_for_route, INLINE_ITEM_LIMIT,
};
use super::{QueuePriority, SessionCore, TurnPolicy, INBOX_ARRIVAL_QUEUE_KEY};
use pa_agent::types::AgentMessage;
use pa_core::session_engine::inbox::{create_inbox_notice_row, InboxArrivals, SessionInbox};
use pa_types::inbox_notice::INBOX_NOTICE_CLASS_ARRIVAL;
use serde_json::Value;
use std::sync::Arc;

/// The caller holds the live worker's core lock. Keep the row queued until
/// transcript acceptance; the ACK consumes only the IDs presented here.
pub(super) fn take_ready_input(
    core: &mut SessionCore,
    arrivals: &InboxArrivals,
    inbox: &Arc<SessionInbox>,
    allow_inline: bool,
    remaining_tokens: u64,
) -> Option<AgentMessage> {
    // `noSession` also has a store, but its transcript is only in memory.
    if core.store.as_ref()?.path.as_os_str().is_empty()
        || !allow_inline
        || !core.inbox_batch_allow_inline
        || core.inbox_wake_due.is_none()
        || !core.inbox_shown_unaccepted.is_empty()
        || core.steering_mode != "all"
        || core.forced_all_steering
        || core.steering.len() != 1
        || !core.follow_up.is_empty()
        || !core.pending_next_turn.is_empty()
        || core.pending_input.is_some()
    {
        return None;
    }
    let item = core.steering.front()?;
    if item.queue_key.as_deref() != Some(INBOX_ARRIVAL_QUEUE_KEY)
        || item.policy != TurnPolicy::Queued
        || item.priority != QueuePriority::Background
        || !item.queue_visible
        || item.forced_batch
        || item.done.is_some()
        || item.admission_id.is_some()
        || item.agent_message.is_some()
        || !item.images.is_empty()
    {
        return None;
    }

    let batch = arrivals.try_lock().ok()?;
    // Above the inline limit even successes are reduced to one-line summaries.
    if batch.is_empty() || batch.len() > INLINE_ITEM_LIMIT {
        return None;
    }
    for message in batch.iter() {
        let meta = &message.meta;
        let pid = meta.get("pid")?.as_u64()?;
        if !is_success(&message.class, meta)
            || meta.get("exitClass")?.as_str()? != "success"
            || !matches!(meta.get("stopped"), None | Some(Value::Bool(false)))
            || message.sender.is_some()
            || message.key()?.is_empty()
            || pid == 0
            || u32::try_from(pid).is_err()
            || meta.get("outputTail").is_some_and(|tail| !tail.is_string())
        {
            return None;
        }
    }

    // Match the daemon's entire queued representation, including its coverage
    // and delivery bits. Change only the content in the offered copy.
    let queued = item.custom_message.as_ref()?;
    let (preview, text) = notice_text_for_route(&batch, batch.len(), allow_inline);
    let mut row = create_inbox_notice_row(
        &text,
        INBOX_NOTICE_CLASS_ARRIVAL,
        batch.len(),
        /*wakes_cell*/ true,
        /*covers_cell_done*/ false,
        /*covers_bash_done*/ true,
        /*delivers_agent_message*/ false,
        queued.get("timestamp")?.as_u64()?,
    );
    if item.preview.as_ref() != Some(&preview) || item.message != text || queued != &row {
        return None;
    }
    let (_, delivered) = delivered_notice_text_for_route(&batch, 0, allow_inline);
    // A UTF-8 byte per remaining token is conservative for inline text.
    // Near the limit keep normal delivery; never trigger another compaction.
    if delivered.len() as u64 > remaining_tokens {
        return None;
    }
    row["content"] = delivered.into();
    let ready = AgentMessage::Custom(serde_json::from_value(row).ok()?);
    // A direct read can drain the inbox before its queue refresh gets the
    // core lock. Revalidate the full waiting set at the handoff, without waiting.
    if !inbox.try_matches_waiting(&batch) {
        return None;
    }
    core.inbox_shown_unaccepted = batch.iter().map(|message| message.id.clone()).collect();
    Some(ready)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::worker::inbox_router::delivered_notice_text;
    use crate::worker::queue::{
        admit_inbox_notice_locked_with_route, consume_shown_inbox_items_locked, Lane,
    };
    use pa_core::session_engine::bash_notices::KernelNotice;
    use pa_core::session_engine::inbox::{inbox_notice_fields, InboxNotice};
    use std::time::Duration;

    fn completion(pid: u32, exit_code: i64) -> InboxNotice {
        let notice = KernelNotice::bash_completion(pid, "printf done", exit_code);
        let mut notice = inbox_notice_fields(&notice).unwrap();
        notice.meta.insert("outputTail".into(), "done".into());
        notice
    }

    fn admit(
        core: &mut SessionCore,
        arrivals: &InboxArrivals,
        inbox: &Arc<SessionInbox>,
        notice: InboxNotice,
    ) {
        assert!(admit_inbox_notice_locked_with_route(
            core,
            inbox,
            arrivals,
            notice,
            Duration::from_secs(30),
            /*allow_inline*/ true,
            Lane::Steering,
            || false,
            /*engine*/ None,
        )
        .unwrap());
    }

    fn queued_success() -> (SessionCore, InboxArrivals, Arc<SessionInbox>) {
        let mut store =
            crate::session_store::SessionFile::create("/fixture", /*parent_session*/ None, 0);
        store.set_path(std::env::temp_dir().join(store.session_id()));
        let mut core = SessionCore::test_core(Some(store), String::new());
        core.busy = true;
        let arrivals = InboxArrivals::default();
        let inbox = Arc::new(SessionInbox::in_memory());
        admit(&mut core, &arrivals, &inbox, completion(11, 0));
        (core, arrivals, inbox)
    }

    #[track_caller]
    fn assert_deferred(
        core: &mut SessionCore,
        arrivals: &InboxArrivals,
        inbox: &Arc<SessionInbox>,
    ) {
        let before = core.inbox_shown_unaccepted.clone();
        assert!(take_ready_input(core, arrivals, inbox, /*allow_inline*/ true, u64::MAX).is_none());
        assert_eq!(core.inbox_shown_unaccepted, before);
    }

    #[test]
    fn ready_row_leaves_unsaved_sessions_on_the_normal_queue() {
        let (mut core, arrivals, inbox) = queued_success();
        let queued = core.steering[0].recovery_record();
        let waiting = inbox.waiting_messages();
        core.store.as_mut().unwrap().path.clear();
        assert_deferred(&mut core, &arrivals, &inbox);
        core.store = None;
        assert_deferred(&mut core, &arrivals, &inbox);
        assert_eq!(core.steering[0].recovery_record(), queued);
        assert_eq!(inbox.waiting_messages(), waiting);
    }

    #[test]
    fn ready_row_preserves_delivery_and_freezes_only_the_shown_ids_until_acceptance() {
        let (mut core, arrivals, inbox) = queued_success();
        admit(&mut core, &arrivals, &inbox, completion(12, 0));
        let queued = core.steering[0].recovery_record();
        let due = core.inbox_wake_due;
        let waiting = inbox.waiting_messages();
        let shown = inbox.waiting_ids();
        assert!(take_ready_input(&mut core, &arrivals, &inbox, /*allow_inline*/ true, 1).is_none());
        assert!(core.inbox_shown_unaccepted.is_empty());
        let ready = take_ready_input(
            &mut core,
            &arrivals,
            &inbox,
            /*allow_inline*/ true,
            u64::MAX,
        )
        .unwrap();

        let mut expected = queued.custom_message.clone().unwrap();
        expected["content"] = delivered_notice_text(&waiting, 0).1.into();
        assert_eq!(serde_json::to_value(ready).unwrap(), expected);
        assert_eq!(core.steering[0].recovery_record(), queued);
        assert_eq!(core.inbox_wake_due, due);
        assert_eq!(core.inbox_shown_unaccepted, shown);
        assert_eq!(inbox.waiting_messages(), waiting);
        assert_eq!(*arrivals.lock().unwrap(), waiting);
        assert_deferred(&mut core, &arrivals, &inbox);

        // An arrival between presentation and the transcript ACK belongs to the next delivery.
        admit(&mut core, &arrivals, &inbox, completion(13, 1));
        let late = inbox.waiting_messages().pop().unwrap();
        consume_shown_inbox_items_locked(&mut core, &arrivals, &inbox);
        assert_eq!(inbox.waiting_messages(), [late]);
        assert_eq!(*arrivals.lock().unwrap(), inbox.waiting_messages());
        assert_eq!(core.steering.len(), 1);
        assert!(core.inbox_shown_unaccepted.is_empty());
    }

    #[test]
    fn ready_row_requires_an_uncontended_exact_live_batch() {
        let (mut core, arrivals, inbox) = queued_success();
        let lock = arrivals.lock().unwrap();
        assert_deferred(&mut core, &arrivals, &inbox);
        drop(lock);
        assert_deferred(&mut core, &InboxArrivals::default(), &inbox);

        // Even the same ID in a different store need not represent the same completion.
        let stale = Arc::new(SessionInbox::in_memory());
        stale.push(completion(99, 0), inbox.waiting_messages()[0].arrived_at_ms);
        assert_eq!(inbox.waiting_ids(), stale.waiting_ids());
        assert_deferred(&mut core, &arrivals, &stale);

        let extra = inbox.push(completion(12, 0), 1);
        assert_deferred(&mut core, &arrivals, &inbox);
        inbox.remove_where(|message| message.id != extra.id);
        assert_deferred(&mut core, &arrivals, &inbox);
    }

    #[test]
    fn ready_row_never_upgrades_mixed_interrupted_or_summary_only_mail() {
        let mut stopped = completion(12, 0);
        stopped.meta.insert("stopped".into(), true.into());
        let mut unknown = completion(12, 0);
        unknown.meta.remove("exitCode");
        let mut mixed = completion(12, 0);
        mixed.class = pa_types::inbox_notice::INBOX_CLASS_AGENT_MESSAGE;
        for second in [
            completion(12, 1),
            completion(12, -9),
            stopped,
            unknown,
            mixed,
        ] {
            let (mut core, arrivals, inbox) = queued_success();
            admit(&mut core, &arrivals, &inbox, second);
            assert_deferred(&mut core, &arrivals, &inbox);
        }

        let (mut core, arrivals, inbox) = queued_success();
        assert!(take_ready_input(
            &mut core,
            &arrivals,
            &inbox,
            /*allow_inline*/ false,
            u64::MAX
        )
        .is_none());
        core.inbox_batch_allow_inline = false;
        assert_deferred(&mut core, &arrivals, &inbox);
        core.inbox_batch_allow_inline = true;
        admit(&mut core, &arrivals, &inbox, completion(12, 0));
        admit(&mut core, &arrivals, &inbox, completion(13, 0));
        assert_deferred(&mut core, &arrivals, &inbox);
    }

    #[test]
    fn ready_row_cannot_cross_queue_policy_or_competing_work() {
        let (mut core, arrivals, inbox) = queued_success();
        let due = core.inbox_wake_due.take();
        assert_deferred(&mut core, &arrivals, &inbox);
        core.inbox_wake_due = due;
        core.steering_mode = "one-at-a-time".into();
        assert_deferred(&mut core, &arrivals, &inbox);
        core.steering_mode = "all".into();
        core.steering[0].forced_batch = true;
        assert_deferred(&mut core, &arrivals, &inbox);
        core.steering[0].forced_batch = false;
        core.pending_next_turn
            .push(serde_json::json!({"role": "user", "content": "queued"}));
        assert_deferred(&mut core, &arrivals, &inbox);
        core.pending_next_turn.clear();
        core.steering[0].custom_message.as_mut().unwrap()["details"]["count"] = 2.into();
        assert_deferred(&mut core, &arrivals, &inbox);
        core.steering[0].custom_message.as_mut().unwrap()["details"]["count"] = 1.into();
        assert!(take_ready_input(
            &mut core,
            &arrivals,
            &inbox,
            /*allow_inline*/ true,
            u64::MAX
        )
        .is_some());
    }
}
