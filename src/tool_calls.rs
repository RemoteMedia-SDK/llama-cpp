//! Tool calls in the text a model writes.
//!
//! Two forms, told apart by the model's chat template ([`CallForm::of`]):
//!
//! ```text
//! <tool_call>{"name": "book", "arguments": {"people": 4}}</tool_call>
//!
//! <tool_call><function=book><parameter=people>4</parameter></function></tool_call>
//! ```
//!
//! [`CallReader`] takes calls out of a token stream without ever passing on a
//! piece of one. A call that can't be made out, names no known tool or has a
//! value of the wrong type becomes a [`ToolCall`] whose result is the error,
//! for the model to read.

use std::sync::atomic::{AtomicU64, Ordering};

use serde::Serialize;
use serde_json::{json, Map, Value};

use crate::tool_spec::{ToolKind, ToolSpec};

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";
const FUNCTION: &str = "<function=";
const END_FUNCTION: &str = "</function>";
const PARAMETER: &str = "<parameter=";
const END_PARAMETER: &str = "</parameter>";

/// How a model writes its calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CallForm {
    Json,
    /// `<function=NAME><parameter=KEY>…` (Qwen3-Coder, Qwen3.5).
    Tags,
}

impl CallForm {
    /// The form that a chat template asks for.
    pub(crate) fn of(template: &str) -> Self {
        if template.contains(FUNCTION) && template.contains(PARAMETER) {
            Self::Tags
        } else {
            Self::Json
        }
    }
}

/// One call, and its result once there is one.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Map<String, Value>,
    /// What the model wrote, if no call could be made out.
    pub unreadable: Option<String>,
    /// The call is wrong and was not carried out; `result` says why.
    pub failed: bool,
    /// The host is going to send the result.
    pub awaited: bool,
    pub result: Option<String>,
}

impl ToolCall {
    fn new(name: String, arguments: Map<String, Value>) -> Self {
        // Unique in the process, so that a late result never fits another call.
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self {
            id: format!("call_{}", NEXT.fetch_add(1, Ordering::Relaxed)),
            name,
            arguments,
            unreadable: None,
            failed: false,
            awaited: false,
            result: None,
        }
    }

    /// An answered call to look at, not to carry out.
    pub(crate) fn probe(arguments: &Value, result: &str) -> Self {
        let mut call = Self::new("probe".into(), arguments.as_object().cloned().unwrap_or_default());
        call.result = Some(result.into());
        call
    }

    fn fail(&mut self, why: &str) {
        self.failed = true;
        self.result = Some(format!("Error: {why} Nothing was done."));
    }

    fn unreadable(written: &str, why: &str) -> Self {
        let mut call = Self::new(String::new(), Map::new());
        call.unreadable = Some(written.to_string());
        call.fail(why);
        call
    }

    /// The call as text, for where nothing else has a place for it.
    pub(crate) fn as_text(&self) -> String {
        match &self.unreadable {
            Some(written) => written.clone(),
            None => format!(
                "{OPEN}\n{}\n{CLOSE}",
                python_json(&json!({ "name": self.name, "arguments": self.arguments }))
            ),
        }
    }
}

/// JSON as Python's `json.dumps` writes it, which is what models were trained on.
pub(crate) fn python_json(value: &impl Serialize) -> String {
    use std::io::{Result, Write};

    struct Spaced;
    impl serde_json::ser::Formatter for Spaced {
        fn begin_array_value<W: ?Sized + Write>(&mut self, w: &mut W, first: bool) -> Result<()> {
            w.write_all(if first { b"" } else { b", " })
        }
        fn begin_object_key<W: ?Sized + Write>(&mut self, w: &mut W, first: bool) -> Result<()> {
            w.write_all(if first { b"" } else { b", " })
        }
        fn begin_object_value<W: ?Sized + Write>(&mut self, w: &mut W) -> Result<()> {
            w.write_all(b": ")
        }
    }
    let mut out = Vec::new();
    match value.serialize(&mut serde_json::Serializer::with_formatter(&mut out, Spaced)) {
        Ok(()) => String::from_utf8(out).unwrap_or_default(),
        Err(_) => String::new(),
    }
}

/// Length of the longest end of `text` that could be the start of `tag`: what
/// a streaming filter must hold back until more arrives.
pub(crate) fn tag_start_at_end(text: &str, tag: &str) -> usize {
    (1..tag.len().min(text.len() + 1)).rev().find(|&n| text.as_bytes().ends_with(&tag.as_bytes()[..n])).unwrap_or(0)
}

/// Why a reply is over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum End {
    /// The model ended it.
    Finished,
    /// A length limit was reached.
    CutOff,
    /// The user interrupted it.
    Interrupted,
}

#[derive(Debug, PartialEq)]
pub(crate) enum Piece {
    Text(String),
    Call(ToolCall),
}

/// Splits a reply, as it arrives, into text and calls.
pub(crate) struct CallReader {
    form: CallForm,
    in_call: bool,
    /// Text that may begin a tag or, in a call, all of it so far.
    buffer: String,
    /// The text so far is empty or ends with whitespace.
    spaced: bool,
    /// Whitespace comes next that only set a call apart.
    skip_space: bool,
}

impl CallReader {
    pub(crate) fn new(form: CallForm) -> Self {
        Self { form, in_call: false, buffer: String::new(), spaced: true, skip_space: false }
    }

    pub(crate) fn push(&mut self, piece: &str, tools: &[ToolSpec]) -> Vec<Piece> {
        self.buffer.push_str(piece);
        let mut out = Vec::new();
        loop {
            if self.in_call {
                let Some(end) = call_end(&self.buffer) else { break };
                let written: String = self.buffer.drain(..end).collect();
                self.call_over(&mut out, read_call(&written, tools, "it is not a complete call."));
                continue;
            }
            if self.skip_space {
                let space = self.buffer.len() - self.buffer.trim_start().len();
                self.buffer.drain(..space);
                self.skip_space = self.buffer.is_empty();
            }
            let tags: &[&str] = match self.form {
                CallForm::Json => &[OPEN, CLOSE],
                CallForm::Tags => &[OPEN, CLOSE, FUNCTION, END_FUNCTION],
            };
            let tag = tags.iter().filter_map(|t| self.buffer.find(t).map(|at| (at, *t))).min();
            let held = tags.iter().map(|t| tag_start_at_end(&self.buffer, t)).max().unwrap_or(0);
            let text_end = tag.map_or(self.buffer.len() - held, |(at, _)| at);
            self.text(&mut out, text_end);
            match tag {
                Some((_, OPEN | FUNCTION)) => self.in_call = true,
                // The end of a call that was already over.
                Some((_, close)) => {
                    self.buffer.drain(..close.len());
                    self.skip_space = self.spaced;
                }
                None => break,
            }
        }
        out
    }

    /// The reply is over: what is still held back.
    pub(crate) fn finish(&mut self, end: End, tools: &[ToolSpec]) -> Vec<Piece> {
        let mut out = Vec::new();
        match (self.in_call, end) {
            (_, End::Interrupted) | (false, End::CutOff) => {}
            (false, End::Finished) => self.text(&mut out, self.buffer.len()),
            (true, _) => {
                let why = match end {
                    End::CutOff => "the reply reached its length limit inside the call.",
                    _ => "the reply ended inside the call.",
                };
                let written = std::mem::take(&mut self.buffer);
                self.call_over(&mut out, read_call(&written, tools, why));
            }
        }
        self.buffer.clear();
        out
    }

    fn text(&mut self, out: &mut Vec<Piece>, end: usize) {
        if end > 0 {
            let text: String = self.buffer.drain(..end).collect();
            self.spaced = text.ends_with(char::is_whitespace);
            out.push(Piece::Text(text));
        }
    }

    fn call_over(&mut self, out: &mut Vec<Piece>, call: ToolCall) {
        if call.failed {
            tracing::warn!(tool = %call.name, error = ?call.result, "[llm] the model's tool call is wrong; telling it");
        }
        out.push(Piece::Call(call));
        self.in_call = false;
        self.skip_space = self.spaced;
    }
}

/// Where the call that `text` starts with ends, if all of it is there.
fn call_end(text: &str) -> Option<usize> {
    let body = text.strip_prefix(OPEN).unwrap_or(text).trim_start();
    if FUNCTION.starts_with(body) {
        return None; // too early to tell
    }
    let start = text.len() - body.len();
    if !body.starts_with(FUNCTION) {
        return text.find(CLOSE).map(|at| at + CLOSE.len());
    }
    let mut at = start;
    loop {
        let end = text[at..].find(END_FUNCTION).map(|i| at + i)?;
        let Some(value) = text[at..end].find(PARAMETER).map(|i| at + i) else {
            return Some(end + END_FUNCTION.len());
        };
        // A value may contain anything but its own end.
        match text[value..].find(END_PARAMETER) {
            Some(i) => at = value + i + END_PARAMETER.len(),
            // Left open: over where function and call both end.
            None => {
                return text[value..].match_indices(CLOSE).map(|(i, _)| value + i).find_map(|i| {
                    text[value..i].trim_end().ends_with(END_FUNCTION).then_some(i + CLOSE.len())
                })
            }
        }
    }
}

fn read_call(written: &str, tools: &[ToolSpec], incomplete: &str) -> ToolCall {
    let body = written.strip_prefix(OPEN).unwrap_or(written).trim();
    let body = body.strip_suffix(CLOSE).unwrap_or(body).trim();
    let tool = |name: &str| tools.iter().find(|t| t.name == name);
    let mut wrong = None;
    let (name, arguments) = if body.starts_with(FUNCTION) {
        let Some((name, values)) = read_tags(body) else {
            return ToolCall::unreadable(written, &format!("the tool call could not be read: {incomplete}"));
        };
        let schema = tool(&name).map(|t| &t.parameters);
        let mut arguments = Map::new();
        for (key, text) in values {
            let value = typed(&text, schema, &key).unwrap_or_else(|expected| {
                wrong = Some(format!("parameter {key} of {name} must be of type {expected}, not {text:?}."));
                Value::String(text)
            });
            arguments.insert(key, value);
        }
        (name, arguments)
    } else {
        match read_json(body) {
            Ok(call) => call,
            Err(why) => {
                let why = why.unwrap_or_else(|| incomplete.to_string());
                return ToolCall::unreadable(written, &format!("the tool call could not be read: {why}"));
            }
        }
    };
    let mut call = ToolCall::new(name, arguments);
    match tool(&call.name) {
        Some(tool) => call.awaited = tool.kind == ToolKind::ReturnValue,
        None => {
            let known: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();
            wrong = Some(format!("there is no tool {:?}. Tools: {}.", call.name, known.join(", ")));
        }
    }
    if let Some(why) = wrong {
        call.awaited = false;
        call.fail(&why);
    }
    call
}

/// Name and arguments of a JSON call, or what is wrong (`None`: not JSON).
fn read_json(body: &str) -> Result<(String, Map<String, Value>), Option<String>> {
    let mut call: Value = serde_json::from_str(body).map_err(|e| (!e.is_eof()).then(|| format!("{e}.")))?;
    let name = call.get("name").and_then(Value::as_str).unwrap_or("").to_string();
    if name.is_empty() {
        return Err(Some("it has no name.".into()));
    }
    let arguments = match call["arguments"].take() {
        // Some models write the object as a string.
        Value::String(s) => serde_json::from_str(&s).unwrap_or(Value::String(s)),
        other => other,
    };
    match arguments {
        Value::Object(arguments) => Ok((name, arguments)),
        Value::Null => Ok((name, Map::new())),
        _ => Err(Some("its arguments are not an object.".into())),
    }
}

/// Name and values of a `<function=…>` call. `None` if it isn't well-formed.
fn read_tags(body: &str) -> Option<(String, Vec<(String, String)>)> {
    let (name, mut rest) = body.strip_prefix(FUNCTION)?.split_once('>')?;
    let mut values: Vec<(String, String)> = Vec::new();
    loop {
        rest = rest.trim_start();
        if let Some(rest) = rest.strip_prefix(END_FUNCTION) {
            let named = |s: &str| !s.is_empty() && !s.contains(['<', '\n']);
            let ok = rest.trim().is_empty() && named(name.trim()) && values.iter().all(|(key, _)| named(key));
            return ok.then(|| (name.trim().to_string(), values));
        }
        let (key, after) = rest.strip_prefix(PARAMETER)?.split_once('>')?;
        let (value, after) = after.split_once(END_PARAMETER)?;
        // An earlier value was left open, or the same one is given twice.
        if value.contains("\n<parameter=") || values.iter().any(|(k, _)| k == key.trim()) {
            return None;
        }
        // One line break on each side belongs to the tags.
        let value = value.strip_prefix('\n').unwrap_or(value);
        let value = value.strip_suffix('\n').unwrap_or(value);
        values.push((key.trim().to_string(), value.to_string()));
        rest = after;
    }
}

/// The value that `text` stands for, going by the tool's schema; `Err` is the
/// expected type. Without a type in the schema: JSON if it is, else text.
fn typed(text: &str, schema: Option<&Value>, key: &str) -> Result<Value, String> {
    let mut types = Vec::new();
    if let Some(root) = schema {
        if let Some(value) = root.get("properties").and_then(|p| p.get(key)) {
            collect_types(value, root, &mut types, 0);
        }
    }
    let parsed = serde_json::from_str::<Value>(text).ok();
    if types.is_empty() {
        return Ok(parsed.unwrap_or_else(|| Value::String(text.to_string())));
    }
    let may_be = |t: &str| types.iter().any(|x| x == t);
    let word = text.trim();
    if may_be("null") && matches!(word, "null" | "None") {
        return Ok(Value::Null);
    }
    match &parsed {
        Some(v @ Value::Object(_)) if may_be("object") => return Ok(v.clone()),
        Some(v @ Value::Array(_)) if may_be("array") => return Ok(v.clone()),
        _ => {}
    }
    if may_be("string") {
        return Ok(Value::String(text.to_string()));
    }
    if may_be("boolean") {
        // Qwen writes them the Python way.
        match word {
            "true" | "True" => return Ok(Value::Bool(true)),
            "false" | "False" => return Ok(Value::Bool(false)),
            _ => {}
        }
    }
    if let Some(Value::Number(n)) = parsed {
        let whole = n.as_f64().filter(|f| f.fract() == 0.0 && f.abs() < 9e15);
        if may_be("number") || (may_be("integer") && !n.is_f64()) {
            return Ok(Value::Number(n));
        }
        if let Some(whole) = whole.filter(|_| may_be("integer")) {
            return Ok(json!(whole as i64)); // "4.0"
        }
    }
    Err(types.join(" or "))
}

/// The JSON types a schema allows, also through references and alternatives.
fn collect_types(schema: &Value, root: &Value, out: &mut Vec<String>, depth: usize) {
    if depth > 8 {
        return; // refers to itself
    }
    let mut add = |t: &str| {
        if !out.iter().any(|x| x == t) {
            out.push(t.to_string());
        }
    };
    match &schema["type"] {
        Value::String(t) => add(t),
        Value::Array(types) => types.iter().filter_map(Value::as_str).for_each(add),
        _ => {
            for value in schema["enum"].as_array().into_iter().flatten().chain(schema.get("const")) {
                add(match value {
                    Value::Null => "null",
                    Value::Bool(_) => "boolean",
                    Value::Number(_) => "number",
                    Value::String(_) => "string",
                    Value::Array(_) => "array",
                    Value::Object(_) => "object",
                });
            }
        }
    }
    let target = schema["$ref"].as_str().and_then(|r| root.pointer(r.strip_prefix('#')?));
    let parts = ["anyOf", "oneOf", "allOf"].into_iter().filter_map(|k| schema[k].as_array()).flatten();
    for part in target.into_iter().chain(parts) {
        collect_types(part, root, out, depth + 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tools() -> Vec<ToolSpec> {
        serde_json::from_value(json!([
            { "name": "lamp", "description": "", "kind": "return_value", "parameters": { "type": "object", "properties": {
                "on": { "type": "boolean" }, "room": { "type": "string" } } } },
            { "name": "book", "description": "", "parameters": { "type": "object",
                "$defs": { "Contact": { "type": "object" }, "Size": { "enum": ["small", "large"] } },
                "properties": {
                    "people": { "type": "integer" }, "tip": { "type": "number" },
                    "tags": { "type": "array" }, "contact": { "$ref": "#/$defs/Contact" },
                    "size": { "$ref": "#/$defs/Size" }, "note": { "type": "string" },
                    "until": { "anyOf": [{ "type": "integer" }, { "type": "null" }] },
                    "who": { "type": ["string", "null"] }, "any": {} } } },
        ]))
        .unwrap()
    }

    /// Read `text` in pieces of `n` characters.
    fn read(form: CallForm, text: &str, n: usize, end: End) -> (String, Vec<ToolCall>) {
        let (tools, mut reader) = (tools(), CallReader::new(form));
        let chars: Vec<char> = text.chars().collect();
        let mut pieces = Vec::new();
        for piece in chars.chunks(n) {
            pieces.extend(reader.push(&piece.iter().collect::<String>(), &tools));
        }
        pieces.extend(reader.finish(end, &tools));
        let (mut said, mut calls) = (String::new(), Vec::new());
        for piece in pieces {
            match piece {
                Piece::Text(t) => said.push_str(&t),
                Piece::Call(c) => calls.push(c),
            }
        }
        (said, calls)
    }

    const TWO: &str = "One moment.\n\n<tool_call>\n<function=lamp>\n<parameter=on>\nTrue\n</parameter>\n\
        <parameter=room>\n007\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=book>\n\
        <parameter=people>\n4\n</parameter>\n<parameter=note>\na < b, </function> and\n\n  more\n</parameter>\n\
        </function>\n</tool_call>";

    #[test]
    fn calls_in_tags_are_taken_out_however_the_text_is_split() {
        for n in 1..=TWO.len() {
            let (said, calls) = read(CallForm::Tags, TWO, n, End::Finished);
            assert_eq!(said, "One moment.\n\n", "pieces of {n}");
            assert_eq!(calls.len(), 2, "pieces of {n}");
            assert_eq!(json!(calls[0].arguments), json!({ "on": true, "room": "007" }));
            assert_eq!(json!(calls[1].arguments), json!({ "people": 4, "note": "a < b, </function> and\n\n  more" }));
            assert!(calls[0].awaited && !calls[1].awaited);
            assert!(calls.iter().all(|c| !c.failed && c.result.is_none()));
            assert_ne!(calls[0].id, calls[1].id);
        }
    }

    #[test]
    fn nothing_of_a_call_is_said_wherever_the_reply_stops() {
        let first = TWO.find(OPEN).unwrap();
        let ends: Vec<usize> = TWO.match_indices(END_FUNCTION).map(|(i, _)| i + END_FUNCTION.len()).collect();
        for form in [CallForm::Tags, CallForm::Json] {
            for at in first..TWO.len() {
                // (In the second value, `</function>` ends nothing.)
                let whole = ends.iter().filter(|&&e| e <= at).count().saturating_sub(1).max((ends[0] <= at) as usize);
                for end in [End::CutOff, End::Interrupted] {
                    let (said, calls) = read(form, &TWO[..at], 3, end);
                    assert_eq!(said, "One moment.\n\n", "stopped at {at}");
                    let good = calls.iter().filter(|c| !c.failed).count();
                    assert_eq!(good, whole, "stopped at {at}: {calls:?}");
                    // Cut off inside a call, the model is told; not the user.
                    assert!(calls.len() - good <= (end == End::CutOff) as usize);
                }
            }
        }
        let (_, calls) = read(CallForm::Tags, &TWO[..first + 40], 3, End::CutOff);
        assert!(calls[0].result.as_ref().unwrap().contains("length limit"), "{calls:?}");
    }

    #[test]
    fn json_calls_are_read_too() {
        let text = "Yes. <tool_call>\n{\"name\": \"lamp\", \"arguments\": {\"on\": true}}\n</tool_call>\nDone <to";
        for form in [CallForm::Json, CallForm::Tags] {
            for n in 1..text.len() {
                let (said, calls) = read(form, text, n, End::Finished);
                assert_eq!((said.as_str(), calls.len()), ("Yes. Done <to", 1), "pieces of {n}");
                assert_eq!(json!(calls[0].arguments), json!({ "on": true }));
            }
        }
        // As a string, without any, and without the closing tag.
        for (body, arguments) in [
            (r#"{"name": "lamp", "arguments": "{\"on\": false}"}</tool_call>"#, json!({ "on": false })),
            (r#"{"name": "lamp"}</tool_call>"#, json!({})),
            (r#"{"name": "lamp", "arguments": {}}"#, json!({})),
        ] {
            let (_, calls) = read(CallForm::Json, &format!("<tool_call>{body}"), 5, End::Finished);
            assert!(!calls[0].failed);
            assert_eq!(json!(calls[0].arguments), arguments);
        }
    }

    #[test]
    fn only_a_model_that_writes_tags_opens_a_call_with_function() {
        let text = "<function=lamp><parameter=on>false</parameter></function> Right.";
        let (said, calls) = read(CallForm::Tags, text, 4, End::Finished);
        assert_eq!((said.as_str(), json!(calls[0].arguments)), ("Right.", json!({ "on": false })));
        assert_eq!(read(CallForm::Json, text, 4, End::Finished), (text.to_string(), vec![]));
    }

    #[test]
    fn values_get_the_type_of_the_schema() {
        let book = &tools()[1].parameters;
        for (key, text, expected) in [
            ("people", "4", json!(4)),
            ("people", "4.0", json!(4)),
            ("tip", "2.5", json!(2.5)),
            ("tip", "3", json!(3)),
            ("tags", r#"["a", 1]"#, json!(["a", 1])),
            ("contact", "{\"vip\": true,\n\"fax\": null}", json!({ "vip": true, "fax": null })),
            ("size", "large", json!("large")),
            ("note", "42", json!("42")),
            ("note", "true", json!("true")),
            ("note", r#"{"a": 1}"#, json!(r#"{"a": 1}"#)),
            ("note", "", json!("")),
            ("until", "None", json!(null)),
            ("until", "5", json!(5)),
            ("who", "null", json!(null)),
            ("who", "12", json!("12")),
            ("any", "12", json!(12)),
            ("any", "twelve", json!("twelve")),
            ("unknown", "[1]", json!([1])),
        ] {
            assert_eq!(typed(text, Some(book), key), Ok(expected), "{key}: {text}");
        }
        for (key, text) in [("people", "four"), ("people", "4.5"), ("tip", "True"), ("tags", "a, b"), ("contact", "[]")] {
            assert!(typed(text, Some(book), key).is_err(), "{key}: {text}");
        }
    }

    #[test]
    fn a_wrong_call_is_an_error_for_the_model_and_not_said() {
        for (written, why) in [
            ("<function=lamp>\n<parameter=on>\nmaybe\n</parameter>\n</function>", "parameter on of lamp must be of type boolean"),
            ("<function=door>\n</function>", "no tool \"door\". Tools: lamp, book"),
            ("<function=lamp>\n<parameter=on>\nTrue\n</function>", "could not be read"),
            ("<function=book>\n<parameter=note>\na\n<parameter=size>\nlarge\n</parameter>\n</function>", "could not be read"),
            ("<function=lamp>\non\n</function>", "could not be read"),
            ("<function=lamp\n</function>", "could not be read"),
            ("{\"name\": \"lamp\", \"arguments\": {\"on\": tru}}", "could not be read"),
            ("{\"arguments\": {}}", "no name"),
            ("{\"name\": \"lamp\", \"arguments\": [1]}", "not an object"),
            ("lamp on", "could not be read"),
            ("", "could not be read"),
        ] {
            let text = format!("Well. <tool_call>\n{written}\n</tool_call> Next.");
            for n in [1, 4, text.len()] {
                let (said, calls) = read(CallForm::Tags, &text, n, End::Finished);
                assert_eq!((said.as_str(), calls.len()), ("Well. Next.", 1), "{written}");
                let result = calls[0].result.as_ref().unwrap();
                assert!(calls[0].failed && !calls[0].awaited && result.contains(why), "{written}: {result}");
            }
        }
    }
}
