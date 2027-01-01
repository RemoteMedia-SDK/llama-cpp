//! Carries out the tool calls of a reply.
//!
//! Adapted from `remotemedia-core::llm::tool_dispatch`, which isn't reachable
//! from a Path-3 plugin. The calls come from `crate::tool_calls`.

use remotemedia_plugin_sdk::types::{tag_text_str, Error, RuntimeData, TEXT_CHANNEL_DEFAULT};
use serde_json::{json, Value};

use crate::tool_calls::ToolCall;
use crate::tool_spec::{ToolKind, ToolSpec};

fn lookup_tool<'a>(registry: &'a [ToolSpec], name: &str) -> Option<&'a ToolSpec> {
    registry.iter().find(|t| t.name == name)
}

/// Dispatch one tool call. See the host docs for the full routing matrix.
pub fn dispatch_tool_call<F>(
    registry: &[ToolSpec],
    call: &ToolCall,
    output_channel: &str,
    callback: &mut F,
) -> Result<(), Error>
where
    F: FnMut(RuntimeData) -> Result<(), Error>,
{
    let spec = match lookup_tool(registry, &call.name) {
        Some(s) => s,
        None => {
            tracing::warn!(
                tool = %call.name,
                "[llm] model called unregistered tool; dropping"
            );
            return Ok(());
        }
    };

    if spec.kind == ToolKind::ReturnValue {
        // The host answers with a `tool_result` of the same id.
        return callback(RuntimeData::Json(json!({
            "kind": "tool_call",
            "id": call.id,
            "name": call.name,
            "arguments": call.arguments,
        })));
    }

    let args = &call.arguments;
    let extract_string = |keys: &[&str]| -> Option<String> {
        for k in keys {
            if let Some(s) = args.get(*k).and_then(Value::as_str) {
                if !s.is_empty() {
                    return Some(s.to_string());
                }
            }
        }
        None
    };

    match call.name.as_str() {
        "say" => {
            let spoken = extract_string(&["text", "content", "message", "body", "spoken"]);
            if let Some(text) = spoken {
                let flushable = if text.ends_with('\n') {
                    text
                } else {
                    format!("{}\n", text)
                };
                callback(RuntimeData::Text(tag_text_str(&flushable, output_channel)))?;
                if output_channel != TEXT_CHANNEL_DEFAULT {
                    callback(RuntimeData::Text(tag_text_str(
                        &flushable,
                        TEXT_CHANNEL_DEFAULT,
                    )))?;
                }
            } else {
                tracing::warn!(
                    args = ?call.arguments,
                    "[llm] `say` tool call had no recognisable text arg; nothing to synthesise"
                );
            }
        }
        "show" => {
            let written = extract_string(&["content", "markdown", "text", "body"]);
            if let Some(text) = written {
                callback(RuntimeData::Text(tag_text_str(&text, "ui")))?;
            } else {
                tracing::warn!(
                    args = ?call.arguments,
                    "[llm] `show` tool call had no recognisable content arg"
                );
            }
        }
        "perform_motion" => {
            let prompt = extract_string(&["prompt", "description", "action"]);
            if let Some(p) = prompt {
                let env = serde_json::json!({
                    "kind": "motion_intent",
                    "prompt": p,
                });
                callback(RuntimeData::Json(env))?;
            } else {
                tracing::warn!(
                    args = ?call.arguments,
                    "[llm] `perform_motion` tool call had no recognisable prompt arg"
                );
            }
        }
        "get_scene_state" | "perform_action" | "cancel_action" | "edit_motion_timeline" => {
            let mut envelope = args.clone();
            envelope.insert("kind".into(), Value::String(call.name.clone()));
            if call.name == "get_scene_state" {
                envelope.insert("request_id".into(), Value::String(call.id.clone()));
            }
            callback(RuntimeData::Json(Value::Object(envelope)))?;
        }
        other => {
            tracing::debug!(
                tool = %other,
                args = ?call.arguments,
                "[llm] side_effect tool dispatched; no built-in handler — dropping"
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod office_tests {
    use super::*;
    #[test]
    fn office_dispatch_uses_registered_name_and_preserves_action_identity() {
        let registry: Vec<ToolSpec> = serde_json::from_value(serde_json::json!([{
            "name":"perform_action", "description":"Office action", "kind":"side_effect", "parameters":{"type":"object"}
        }])).unwrap();
        let arguments = serde_json::json!({ "kind":"incorrect", "action_id":"walk-1", "verb":"walk", "target":"desk" });
        let call = ToolCall { name: "perform_action".into(), ..ToolCall::probe(&arguments, "") };
        let mut out = vec![];
        dispatch_tool_call(&registry, &call, "text", &mut |v| { out.push(v); Ok(()) }).unwrap();
        let RuntimeData::Json(v) = &out[0] else { panic!("expected action envelope") };
        assert_eq!(v["kind"], "perform_action");
        assert_eq!(v["action_id"], "walk-1");
    }

    #[test]
    fn a_call_with_a_result_to_come_goes_to_the_host() {
        let registry: Vec<ToolSpec> = serde_json::from_value(serde_json::json!([{
            "name":"find_room", "description":"", "kind":"return_value", "parameters":{"type":"object"}
        }])).unwrap();
        let call = ToolCall { name: "find_room".into(), id: "call_7".into(), ..ToolCall::probe(&json!({ "nights": 2 }), "") };
        let mut out = vec![];
        dispatch_tool_call(&registry, &call, "text", &mut |v| { out.push(v); Ok(()) }).unwrap();
        let RuntimeData::Json(v) = &out[0] else { panic!("expected a tool_call") };
        assert_eq!(*v, json!({ "kind": "tool_call", "id": "call_7", "name": "find_room", "arguments": { "nights": 2 } }));
    }
}
