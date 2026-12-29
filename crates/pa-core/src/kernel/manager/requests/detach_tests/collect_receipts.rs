//! Live Python collects: observing a result at the host is not a delivery.

use super::collect_manager;
use crate::kernel::shared::{host_handler, ExecuteOptions, ExecuteStatus};
use crate::kernel::ReplKernelManager;
use crate::session_engine::rlm_host::on_collect_delivery;
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use tokio::sync::{oneshot, Notify};

// Hold one reply at the host. The barrier lets a cell know its task is already
// waiting for that reply. The receipt distinguishes delivery from dropping the hold.
fn parked_collect(
    dir: &std::path::Path,
) -> (
    ReplKernelManager,
    oneshot::Sender<Value>,
    oneshot::Receiver<()>,
) {
    let (reply, response) = oneshot::channel();
    let (confirmed, receipt) = oneshot::channel();
    let pending = Arc::new(Mutex::new(Some((response, confirmed))));
    let parked = Arc::new(Notify::new());
    let handler = host_handler(move |request| {
        let pending = Arc::clone(&pending);
        let parked = Arc::clone(&parked);
        async move {
            if request.data["targets"][0] == "barrier" {
                parked.notified().await;
                return Ok(json!({"results": []}));
            }
            let (response, confirmed) = pending.lock().unwrap().take().unwrap();
            on_collect_delivery(move || confirmed.send(()).unwrap());
            parked.notify_one();
            Ok(response.await?)
        }
    });
    (collect_manager(dir, handler), reply, receipt)
}

fn child() -> Value {
    json!({"rlm_child_id": "worker", "status": "done", "settled": true, "answer_text": "answer"})
}

#[tokio::test]
async fn only_a_fully_decoded_snapshot_confirms_delivery() {
    use oneshot::error::TryRecvError::Closed;

    for (rows, status, delivery) in [
        (json!([child()]), ExecuteStatus::Ok, Ok(())),
        (json!([child(), {}]), ExecuteStatus::Error, Err(Closed)),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let (manager, reply, mut receipt) = parked_collect(dir.path());
        reply.send(json!({"results": rows})).unwrap();
        let result = manager
            .execute(
                "import rlm\nrows = await rlm.collect('worker')",
                ExecuteOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(
            (result.status, receipt.try_recv()),
            (status, delivery),
            "{:?}",
            result.error
        );
        manager.kill();
    }
}

const SAVE_TASK: &str = r"import asyncio, rlm
saved = asyncio.create_task(rlm.collect('worker'))
await asyncio.wait_for(rlm.collect('barrier'), timeout=5)";

#[tokio::test]
async fn cancelling_the_waiter_releases_the_hold_while_the_cell_is_live() {
    let dir = tempfile::tempdir().unwrap();
    let (manager, _reply, receipt) = parked_collect(dir.path());
    let code = format!(
        r"{SAVE_TASK}
saved.cancel()
await asyncio.gather(saved, return_exceptions=True)
await asyncio.Event().wait()"
    );
    tokio::select! {
        result = manager.execute(&code, ExecuteOptions::default()) => panic!("cell exited: {result:?}"),
        delivered = tokio::time::timeout(std::time::Duration::from_secs(10), receipt) => {
            assert!(delivered.expect("hold was not released").is_err());
        }
    }
    manager.kill();
}

#[tokio::test]
async fn a_saved_task_gets_its_reply_after_its_cell_ends_without_retiring_a_wake() {
    let dir = tempfile::tempdir().unwrap();
    let (manager, reply, mut receipt) = parked_collect(dir.path());
    let first = manager
        .execute(SAVE_TASK, ExecuteOptions::default())
        .await
        .unwrap();
    assert_eq!(first.status, ExecuteStatus::Ok, "{:?}", first.error);
    reply
        .send(json!({"results": [child()]}))
        .expect("ending the cell cancelled the saved collect");
    let second = manager
        .execute(
            "assert (await asyncio.wait_for(saved, timeout=5))[0].answer == 'answer'",
            ExecuteOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(second.status, ExecuteStatus::Ok, "{:?}", second.error);
    assert_eq!(
        receipt.try_recv(),
        Err(oneshot::error::TryRecvError::Closed)
    );
    manager.kill();
}
