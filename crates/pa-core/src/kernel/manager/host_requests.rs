//! Host request handling: execute-side requests answered by the host
//! (harness/goal/etc.) and their settle/exit waits.

use super::{
    anyhow, json, lock, Arc, Duration, HostRequestPayload, Inner, Value, END_TURN_REQUEST_TYPE,
    MAX_HANDLED_HOST_REQUEST_IDS,
};

/// A collect has two independent lifetimes: waiting on the selected
/// children, then waiting for Python to accept the complete reply. An
/// explicit cancellation ends the wait. Merely ending the originating cell
/// revokes acknowledgement, not the reply to a saved asyncio task.
pub(super) enum CollectReply {
    Waiting(tokio::sync::oneshot::Sender<()>),
    Sent(Vec<super::CollectAction>),
}

impl Inner {
    /// Dispatch one typed request from kernel code and reply over the
    /// protocol: the manager answers `rlm.end_turn` itself, registered
    /// handlers answer the rest, and unhandled requests answer with an error.
    pub(crate) fn start_host_request(self: &Arc<Self>, request_id: &str, data: Value) {
        {
            let mut g = lock(&self.guarded);
            let (seen, order) = &mut g.handled_host_request_ids;
            if seen.contains(request_id) {
                return;
            }
            seen.insert(request_id.to_string());
            order.push_back(request_id.to_string());
            while seen.len() > MAX_HANDLED_HOST_REQUEST_IDS {
                if let Some(oldest) = order.pop_front() {
                    seen.remove(&oldest);
                } else {
                    break;
                }
            }
        }
        let collecting = data["type"] == "rlm.collect";
        // Register before dispatch so cancellation cannot race the start of
        // the async host task. Untracked/legacy readers still get snapshots,
        // but cannot cause a notice to be withdrawn.
        let receipt = if collecting && data["acceptReceipt"] == true {
            let cell = data["cell"]
                .as_str()
                .and_then(|id| lock(&self.guarded).active_execution(id));
            cell.filter(|e| e.namespace_code && !e.opts.internal && !e.opts.runtime_bootstrap)
                .and_then(|e| {
                    let mut b = lock(&e.buffers);
                    if b.settled
                        || b.collect_replies.len() >= MAX_HANDLED_HOST_REQUEST_IDS
                        || b.collect_replies.contains_key(request_id)
                        || !lock(&self.guarded).holds(&e)
                    {
                        return None;
                    }
                    let (cancel, wait) = tokio::sync::oneshot::channel();
                    b.collect_replies
                        .insert(request_id.to_owned(), CollectReply::Waiting(cancel));
                    Some((Arc::downgrade(&e), wait))
                })
        } else {
            None
        };
        let inner = Arc::clone(self);
        let request_id = request_id.to_string();
        let task = tokio::spawn(async move {
            let (owner, cancel) = receipt.unzip();
            let request = inner.handle_host_request(&data, cancel);
            let result = if collecting {
                let (mut result, actions) = super::COLLECT_RECEIPTS
                    .scope(std::cell::RefCell::default(), async {
                        let result = request.await;
                        (
                            result,
                            super::COLLECT_RECEIPTS.with(std::cell::RefCell::take),
                        )
                    })
                    .await;
                if let Some(execution) = owner.as_ref().and_then(std::sync::Weak::upgrade) {
                    let mut b = lock(&execution.buffers);
                    if let Some(slot) = b.collect_replies.get_mut(&request_id) {
                        if let Some(body) = result
                            .as_mut()
                            .ok()
                            .and_then(Value::as_object_mut)
                            .filter(|_| !actions.is_empty())
                        {
                            *slot = CollectReply::Sent(actions);
                            body.insert("collectReceipt".into(), Value::String(request_id.clone()));
                        } else {
                            b.collect_replies.remove(&request_id);
                        }
                    }
                }
                result
            } else {
                request.await
            };
            let reply = match result {
                Ok(result) => json!({ "status": "ok", "result": result }),
                Err(error) => {
                    inner.append_diagnostic(&format!(
                        "host request failed for {request_id}: {error:#}"
                    ));
                    let mut reply = json!({ "status": "error", "error": format!("{error:#}") });
                    if data["type"] == "rlm.run"
                        && error.is::<crate::kernel::rlm_runtime::SpawnRefused>()
                    {
                        reply["admitted"] = json!(false);
                    }
                    reply
                }
            };
            let frame = json!({ "type": "host_reply", "id": request_id, "data": reply });
            if let Err(error) = inner.write_line(&frame).await {
                if let Some(cell) = owner.and_then(|e| e.upgrade()) {
                    let unreceived = lock(&cell.buffers).collect_replies.remove(&request_id);
                    drop(unreceived);
                }
                inner.append_diagnostic(&format!(
                    "failed to send host request reply for {request_id}: {error:#}"
                ));
            }
        });
        let mut g = lock(&self.guarded);
        // Completed task handles are dropped so the inflight set stays bounded.
        g.host_inflight.retain(|handle| !handle.is_finished());
        g.host_inflight.push(task);
    }

    async fn handle_host_request(
        self: &Arc<Self>,
        data: &Value,
        cancelled: Option<tokio::sync::oneshot::Receiver<()>>,
    ) -> anyhow::Result<Value> {
        let Some(obj) = data.as_object() else {
            return Err(anyhow!("host request payload must be an object"));
        };
        let request_type = obj
            .get("type")
            .and_then(Value::as_str)
            .filter(|t| !t.is_empty())
            .ok_or_else(|| anyhow!("host request payload must have a string type"))?;
        if request_type == END_TURN_REQUEST_TYPE {
            // The manager's own answer: mark the calling cell (the request
            // names it; another cell may run beside it), and the flag rides
            // the settled result so the turn ends once the batch settles.
            let execution = obj
                .get("cell")
                .and_then(Value::as_str)
                .and_then(|cell| lock(&self.guarded).active_execution(cell))
                .ok_or_else(|| anyhow!("rlm.end_turn has no running cell to end the turn for"))?;
            let mut buffers = lock(&execution.buffers);
            // A cell that settled between the clone and this write could
            // not carry the flag: answer the error, never a silent no-op.
            if buffers.settled {
                return Err(anyhow!("rlm.end_turn arrived after its cell settled"));
            }
            // A backgrounded cell's turn already returned: no turn is
            // left to end.
            if execution.detached.load(std::sync::atomic::Ordering::SeqCst) {
                return Err(anyhow!(
                    "rlm.end_turn ran in a backgrounded cell; its turn already returned"
                ));
            }
            buffers.ended_turn = true;
            return Ok(json!({ "endedTurn": true }));
        }
        let handler = self
            .options
            .host_handlers
            .get(request_type)
            .ok_or_else(|| {
                anyhow!("host request type \"{request_type}\" is not available in this session")
            })?
            .clone();
        let request = handler(HostRequestPayload { data: data.clone() });
        if request_type == "rlm.run" && obj.contains_key("factoryAdmission") {
            // Bind just this future, never the shared handler registry. A
            // replacement kernel cannot answer for a previous generation.
            let origin = super::ReplKernelManager {
                inner: Arc::clone(self),
            };
            return super::FACTORY_SPAWN_ORIGIN.scope(origin, request).await;
        }
        if request_type == "rlm.collect" {
            let request = async move {
                if let Some(cancel) = cancelled {
                    tokio::select! {
                        biased;
                        // A dropped sender is ordinary cell completion, not cancellation.
                        Ok(()) = cancel => Ok(Value::Null),
                        result = request => result,
                    }
                } else {
                    request.await
                }
            };
            // A host without a wake lane must return at its normal budget to drain messages.
            let cell = data["cell"]
                .as_str()
                .and_then(|id| lock(&self.guarded).active_execution(id))
                .filter(|cell| cell.opts.wake.is_some());
            let timeout = data["timeout_ms"].as_u64().filter(|ms| *ms > 0);
            if let (Some(cell), Some(ms)) = (cell, timeout) {
                let now = tokio::time::Instant::now();
                let ms = ms.min(crate::kernel::shared::MAX_CELL_TIMEOUT_MS);
                let wait = lock(&cell.buffers)
                    .collect_wait
                    .get_or_insert_with(|| tokio::sync::watch::channel((0, now)).0)
                    .clone();
                wait.send_modify(|(pending, until)| {
                    *pending += 1;
                    *until = (*until).max(now + Duration::from_millis(ms));
                });
                let result = request.await;
                // A fast settlement must not give subsequent code the unused timeout.
                wait.send_modify(|(pending, until)| {
                    *pending -= 1;
                    if *pending == 0 {
                        *until = tokio::time::Instant::now();
                    }
                });
                return result;
            }
            return request.await;
        }
        request.await
    }

    /// Wait (bounded) for the in-flight host request tasks to settle.
    pub(crate) async fn wait_for_host_requests_to_settle(
        &self,
        tasks: Vec<tokio::task::JoinHandle<()>>,
        timeout_ms: u64,
    ) {
        let all = async {
            for task in tasks {
                let _ = task.await;
            }
        };
        if tokio::time::timeout(Duration::from_millis(timeout_ms), all)
            .await
            .is_err()
        {
            self.append_diagnostic(&format!(
                "timed out waiting {timeout_ms}ms for host request task(s) during shutdown"
            ));
        }
    }

    pub(crate) async fn wait_for_kernel_exit(&self) {
        let exit_rx = match lock(&self.child).as_ref() {
            Some(child) => child.exit_rx.clone(),
            None => return,
        };
        let mut exit_rx = exit_rx;
        if exit_rx.borrow().is_some() {
            return;
        }
        loop {
            if exit_rx.borrow().is_some() {
                return;
            }
            if exit_rx.changed().await.is_err() {
                return;
            }
        }
    }
}
