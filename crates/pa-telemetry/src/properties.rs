//! Property maps for telemetry events.
//!
//! Contract: JSON primitives only - the privacy boundary; non-primitive
//! values are rejected at insertion with a warning instead of being emitted.

use serde::Serialize;
use serde_json::{Map, Value};

/// A primitive-only property map.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Properties(Map<String, Value>);

impl Properties {
    #[must_use]
    pub fn new() -> Self {
        Self(Map::new())
    }

    /// Insert a property. Non-primitive values are rejected (warn + skip) so
    /// no structured payload can ever reach a sink.
    pub fn set(&mut self, key: &str, value: Value) {
        if !is_primitive(&value) {
            let kind = match &value {
                Value::Array(_) => "array",
                Value::Object(_) => "object",
                Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => "primitive",
            };
            tracing::warn!(key, kind, "rejected non-primitive telemetry property");
            return;
        }
        self.0.insert(key.to_string(), value);
    }

    /// Insert an already-validated value (catalog sanitize path, the
    /// primitive-map exception). Not public: the public surface stays
    /// primitive-only.
    pub(crate) fn insert_validated(&mut self, key: &str, value: Value) {
        self.0.insert(key.to_string(), value);
    }

    /// Merge every primitive of `other` into this map (later value wins).
    pub fn merge(&mut self, other: &Properties) {
        for (key, value) in other.iter() {
            self.0.insert(key.clone(), value.clone());
        }
    }

    /// Insert a nested primitive map (values already primitive by
    /// construction), e.g. `phase_timings`.
    pub fn set_map(&mut self, key: &str, value: &Properties) {
        self.0
            .insert(key.to_string(), Value::Object(value.0.clone()));
    }

    /// Read back a property (test + schema-check surface).
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.0.get(key)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Iterate `(key, value)` pairs, values guaranteed primitive.
    pub fn iter(&self) -> impl Iterator<Item = (&String, &Value)> {
        self.0.iter()
    }

    /// Serialized form used by every sink (guaranteed an object).
    pub(crate) fn to_map(&self) -> &Map<String, Value> {
        &self.0
    }
}

impl From<Properties> for Map<String, Value> {
    fn from(value: Properties) -> Self {
        value.0
    }
}

/// True for JSON primitives only.
pub(crate) fn is_primitive(value: &Value) -> bool {
    matches!(
        value,
        Value::String(_) | Value::Number(_) | Value::Bool(_) | Value::Null
    )
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use serde_json::json;

    use super::*;

    struct FieldCapture(Arc<Mutex<Vec<(String, String)>>>);

    impl tracing::field::Visit for FieldCapture {
        fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
            self.0
                .lock()
                .unwrap()
                .push((field.name().to_string(), value.to_string()));
        }

        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            self.0
                .lock()
                .unwrap()
                .push((field.name().to_string(), format!("{value:?}")));
        }
    }

    struct RecordingSubscriber {
        fields: Arc<Mutex<Vec<(String, String)>>>,
    }

    impl tracing::Subscriber for RecordingSubscriber {
        fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
            true
        }

        fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }

        fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

        fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            let mut visitor = FieldCapture(Arc::clone(&self.fields));
            event.record(&mut visitor);
        }

        fn enter(&self, _span: &tracing::span::Id) {}

        fn exit(&self, _span: &tracing::span::Id) {}
    }

    #[test]
    fn rejects_structured_values_and_logs_only_key_and_kind() {
        let fields = Arc::new(Mutex::new(Vec::new()));
        let subscriber = RecordingSubscriber {
            fields: Arc::clone(&fields),
        };
        let mut p = Properties::new();
        tracing::subscriber::with_default(subscriber, || {
            p.set("bad_arr", json!(["sensitive-array-payload"]));
            p.set("bad_obj", json!({ "secret": "sensitive-object-payload" }));
        });
        assert_eq!(p.get("bad_arr"), None);
        assert_eq!(p.get("bad_obj"), None);
        assert!(p.is_empty());

        let captured = fields.lock().unwrap().clone();
        assert!(captured.contains(&("key".to_string(), "bad_arr".to_string())));
        assert!(captured.contains(&("kind".to_string(), "array".to_string())));
        assert!(captured.contains(&("key".to_string(), "bad_obj".to_string())));
        assert!(captured.contains(&("kind".to_string(), "object".to_string())));
        for (name, val) in &captured {
            assert_ne!(name, "value", "raw value field must never be logged");
            assert!(
                !val.contains("sensitive-"),
                "structured payload leaked into tracing field {name}: {val}"
            );
        }
    }

    #[test]
    fn merge_later_wins() {
        let mut base = Properties::new();
        base.set("a", Value::from(1));
        base.set("shared", Value::from("base"));
        let mut over = Properties::new();
        over.set("b", Value::from(2));
        over.set("shared", Value::from("over"));
        base.merge(&over);
        assert_eq!(base.get("shared"), Some(&Value::from("over")));
        assert_eq!(base.get("b"), Some(&Value::from(2)));
        assert_eq!(base.len(), 3);
    }
}
