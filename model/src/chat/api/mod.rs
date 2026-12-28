//! api - the chat APIs other than chat completions, on top of the chat completions request the servers run: the
//! Anthropic Messages API (POST /v1/messages, anthropic.rs) and the OpenAI Responses API (POST /v1/responses,
//! responses.rs).
//!
//! Each request is rewritten as a [`Chat`]: OpenAI chat messages and function tools, the shape the servers' prompt
//! builder reads. Each reply (its text, its reasoning and the tool calls it made) is written back in the caller's API,
//! either as one response or as that API's server-sent events: [`MessagesStream`] and [`ResponsesStream`] take the
//! pieces as the model produces them and return the events to write.
//!
//! Tool calls arrive here as OpenAI `tool_calls` entries (with `function.arguments` as a JSON string), as the servers
//! parse them from the model's output.

mod anthropic;
mod responses;

pub use anthropic::{MessagesStream, from_messages, messages_error, messages_reply};
pub use responses::{ResponsesStream, from_responses};

use crate::chat::format::content_text;
use serde_json::{Map, Value, json};
use std::sync::atomic::{AtomicU64, Ordering};

/// The most tokens a reply may take when the request doesn't say, the same for all three APIs. A thinking model can
/// spend a thousand or two before it answers, so a small default ends many replies with nothing but reasoning.
pub const DEFAULT_MAX: usize = 4096;

/// A request in the form the chat completions endpoint takes.
#[derive(Debug, Clone, PartialEq)]
pub struct Chat {
    /// OpenAI chat messages: system, user, assistant (with `tool_calls`) and tool (with `tool_call_id`)
    pub msgs: Vec<Value>,
    /// each one `{"type": "function", "function": {"name", "description", "parameters"}}`
    pub tools: Vec<Value>,
    /// the most tokens to generate
    pub max: usize,
    pub stream: bool,
    /// reasoning on or off; None means the server's default
    pub think: Option<bool>,
    /// the reasoning effort the request named ("low", "medium", "high"), for a model that takes one
    pub effort: Option<String>,
    /// whether the reasoning is sent to the client (otherwise it is generated but not sent)
    pub show_reasoning: bool,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: Option<usize>,
    /// the least probability a token may have, as a share of the likeliest one's (0 for off)
    pub min_p: f32,
    pub seed: Option<u64>,
    /// OpenAI's penalties on the reply's own tokens: presence once a token has appeared, frequency per time
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    /// whether a reply may make more than one tool call (OpenAI's parallel_tool_calls, Anthropic's
    /// tool_choice.disable_parallel_tool_use the other way round). Off, the reply ends at its first finished call
    pub parallel: bool,
    /// the texts that end the reply where one appears in it (OpenAI's stop, Anthropic's stop_sequences), themselves
    /// not sent (serve::Stops)
    pub stops: Vec<String>,
}

/// The sampling a request gets for each value it does not send. The fixed ones are greedy; the server's own
/// (`TORC_TEMPERATURE`, `TORC_TOP_P`, `TORC_TOP_K`, `TORC_MIN_P`, `TORC_PRESENCE_PENALTY`, `TORC_FREQUENCY_PENALTY`)
/// replace them one by one, for clients that send none. A value in the request always wins.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Defaults {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: Option<usize>,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
}

impl Defaults {
    pub const FIXED: Defaults = Defaults {
        temperature: 0.0,
        top_p: 1.0,
        top_k: None,
        min_p: 0.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
    };

    /// The switches, in the fields' order, each with the range its number has to be in.
    pub const SWITCHES: [(&'static str, f64, f64); 6] = [
        ("TORC_TEMPERATURE", 0.0, 100.0),
        ("TORC_TOP_P", 0.0, 1.0),
        ("TORC_TOP_K", 1.0, 1e9),
        ("TORC_MIN_P", 0.0, 1.0),
        ("TORC_PRESENCE_PENALTY", -2.0, 2.0),
        ("TORC_FREQUENCY_PENALTY", -2.0, 2.0),
    ];

    /// The fixed defaults with each switch `get` has a number for in its place. A number out of its range is left
    /// out (`left_out` names those).
    pub fn read(get: &dyn Fn(&str) -> Option<f64>) -> Defaults {
        let f = Self::FIXED;
        let v = |i: usize| {
            let (name, lo, hi) = Self::SWITCHES[i];
            get(name).filter(|x| (lo..=hi).contains(x))
        };
        Defaults {
            temperature: v(0).map_or(f.temperature, |x| x as f32),
            top_p: v(1).map_or(f.top_p, |x| x as f32),
            top_k: v(2).map(|x| x as usize).or(f.top_k),
            min_p: v(3).map_or(f.min_p, |x| x as f32),
            presence_penalty: v(4).map_or(f.presence_penalty, |x| x as f32),
            frequency_penalty: v(5).map_or(f.frequency_penalty, |x| x as f32),
        }
    }

    /// The switches whose number is out of range, which `read` leaves out.
    pub fn left_out(get: &dyn Fn(&str) -> Option<f64>) -> Vec<&'static str> {
        let out = |&(name, lo, hi): &(&'static str, f64, f64)| get(name).is_some_and(|x| !(lo..=hi).contains(&x));
        Self::SWITCHES.iter().filter(|s| out(s)).map(|s| s.0).collect()
    }
}

/// This server's defaults, read from its switches once. A switch whose number is out of range is named on the
/// console, once, and left out.
pub fn defaults() -> Defaults {
    static D: std::sync::OnceLock<Defaults> = std::sync::OnceLock::new();
    *D.get_or_init(|| {
        let given: Vec<Option<f64>> =
            Defaults::SWITCHES.iter().map(|s| crate::switches::num_or_say::<f64>(s.0)).collect();
        let get = |name: &str| Defaults::SWITCHES.iter().position(|s| s.0 == name).and_then(|i| given[i]);
        for name in Defaults::left_out(&get) {
            eprintln!("torc-server: {name} is out of its range and is not used");
        }
        Defaults::read(&get)
    })
}

/// A request's number, or the default when it sends none.
fn number(v: &Value, default: f32) -> f32 {
    v.as_f64().map_or(default, |x| x as f32)
}

/// A request's top_k, or the default when it sends none: a whole number, 0 for no cut, written either way (20, 20.0).
fn top_k(v: &Value, default: Option<usize>) -> Option<usize> {
    v.as_f64().filter(|x| x.fract() == 0.0 && (0.0..=1e9).contains(x)).map(|x| x as usize).or(default)
}

/// The tokens a reply cost, as both APIs report them.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Usage {
    /// the prompt's tokens, including those not read again (`cached`)
    pub prompt: usize,
    /// the prompt's tokens kept from an earlier request
    pub cached: usize,
    /// the tokens generated, including reasoning
    pub output: usize,
    pub reasoning: usize,
}

/// An id no other in this process has: the prefix, the time in ms, and a counter.
pub fn new_id(prefix: &str) -> String {
    static N: AtomicU64 = AtomicU64::new(0);
    let ms = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis());
    format!("{prefix}_{ms:x}{:04x}", N.fetch_add(1, Ordering::Relaxed) & 0xffff)
}

/// A function tool in the chat completions shape.
fn function_tool(name: &Value, description: &Value, parameters: &Value) -> Value {
    let mut f = Map::new();
    f.insert("name".into(), name.clone());
    if !description.is_null() {
        f.insert("description".into(), description.clone());
    }
    f.insert(
        "parameters".into(),
        if parameters.is_null() { json!({"type": "object", "properties": {}}) } else { parameters.clone() },
    );
    json!({"type": "function", "function": Value::Object(f)})
}

/// The system texts, joined and given first as one system message (the prompt builder reads a system message first).
fn with_system(system: Vec<String>, mut msgs: Vec<Value>) -> Vec<Value> {
    let system: Vec<String> = system.into_iter().filter(|s| !s.trim().is_empty()).collect();
    if !system.is_empty() {
        msgs.insert(0, json!({"role": "system", "content": system.join("\n\n")}));
    }
    msgs
}

/// A chat completions request as a [`Chat`] (the servers' own endpoint, so all three APIs reach the model the same
/// way).
pub fn from_chat_completions(req: &Value) -> Chat {
    // thinking is off with chat_template_kwargs.enable_thinking false, "think": false, or reasoning_effort "none" / a
    // reasoning budget of 0, as OpenAI-style clients send it
    let effort_off = matches!(req["reasoning_effort"].as_str(), Some("none" | "minimal"))
        || req["reasoning_budget_tokens"].as_i64() == Some(0);
    let think = req["chat_template_kwargs"]["enable_thinking"].as_bool().or(req["think"].as_bool()).or(if effort_off {
        Some(false)
    } else {
        None
    });
    let d = defaults();
    Chat {
        msgs: req["messages"].as_array().cloned().unwrap_or_default(),
        tools: req["tools"].as_array().cloned().unwrap_or_default(),
        max: req["max_tokens"].as_u64().or(req["max_completion_tokens"].as_u64()).unwrap_or(DEFAULT_MAX as u64)
            as usize,
        stream: req["stream"].as_bool().unwrap_or(false),
        think,
        effort: req["reasoning_effort"]
            .as_str()
            .or(req["chat_template_kwargs"]["reasoning_effort"].as_str())
            .map(str::to_string),
        show_reasoning: true,
        temperature: number(&req["temperature"], d.temperature),
        top_p: number(&req["top_p"], d.top_p),
        top_k: top_k(&req["top_k"], d.top_k),
        min_p: number(&req["min_p"], d.min_p),
        seed: req["seed"].as_u64(),
        presence_penalty: number(&req["presence_penalty"], d.presence_penalty),
        frequency_penalty: number(&req["frequency_penalty"], d.frequency_penalty),
        parallel: req["parallel_tool_calls"].as_bool().unwrap_or(true),
        stops: stop_list(&req["stop"]),
    }
}

/// A request's stop sequences: one text, or a list of them.
fn stop_list(v: &Value) -> Vec<String> {
    match v {
        Value::String(s) => vec![s.clone()],
        Value::Array(a) => a.iter().filter_map(|s| s.as_str().map(str::to_string)).collect(),
        _ => Vec::new(),
    }
}

/// The picture a content part of the Messages or Responses API carries, as the url the vision path reads: an `image`
/// block's source (base64 inline, the usual, or a url, which the vision path refuses by name), or an `input_image`
/// part's image_url. A picture in a form this server does not read (a file id) comes out as an empty url, so that the
/// request is refused for it: left out, the model would answer about the words alone and never say so.
fn picture_url(p: &Value) -> Option<String> {
    let src = &p["source"];
    let url = match (p["type"].as_str(), src["type"].as_str()) {
        (Some("input_image"), _) => p["image_url"].as_str().map(str::to_string),
        // the media type names the bytes, the data is the bytes
        (Some("image"), Some("base64")) => src["data"]
            .as_str()
            .map(|d| format!("data:{};base64,{d}", src["media_type"].as_str().unwrap_or("image/png"))),
        (Some("image"), Some("url")) => src["url"].as_str().map(str::to_string),
        (Some("image"), _) => None,
        _ => return None,
    };
    Some(url.unwrap_or_default())
}

/// A content value in the chat completions shape: its text, or, when it holds a picture, its text and picture parts.
fn content_parts(c: &Value) -> Value {
    match c {
        Value::Array(parts) if parts.iter().any(|p| picture_url(p).is_some()) => parts
            .iter()
            .map(|p| match picture_url(p) {
                Some(url) => json!({"image_url": {"url": url}}),
                None => json!({"type": "text", "text": p["text"].as_str().unwrap_or("")}),
            })
            .collect(),
        _ => Value::String(content_text(c)),
    }
}

/// Splits a tool call into (function name, arguments serialised as JSON text).
fn call_parts(c: &Value) -> (String, String) {
    let name = c["function"]["name"].as_str().unwrap_or("").to_string();
    let args = match &c["function"]["arguments"] {
        Value::String(a) => a.clone(),
        v => v.to_string(),
    };
    (name, args)
}

/// One server-sent event.
fn sse(event: &str, data: &Value) -> String {
    format!("event: {event}\ndata: {data}\n\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The server's own sampling defaults: each switch replaces one fixed value, a number out of range is left out,
    /// and a request's own value wins over either.
    #[test]
    fn the_servers_sampling_defaults() {
        assert_eq!(Defaults::read(&|_| None), Defaults::FIXED);
        let set = |name: &str| match name {
            "TORC_TEMPERATURE" => Some(0.7),
            "TORC_TOP_P" => Some(0.95),
            "TORC_TOP_K" => Some(20.0),
            "TORC_PRESENCE_PENALTY" => Some(1.5),
            _ => None,
        };
        let d = Defaults::read(&set);
        let want =
            Defaults { temperature: 0.7, top_p: 0.95, top_k: Some(20), presence_penalty: 1.5, ..Defaults::FIXED };
        assert_eq!(d, want);
        let bad = |name: &str| match name {
            "TORC_TEMPERATURE" => Some(-1.0),
            "TORC_TOP_P" => Some(1.5),
            "TORC_TOP_K" => Some(0.0),
            "TORC_MIN_P" => Some(2.0),
            "TORC_FREQUENCY_PENALTY" => Some(9.0),
            _ => None,
        };
        assert_eq!(Defaults::read(&bad), Defaults::FIXED);
        assert_eq!(Defaults::left_out(&bad).len(), 5);
        assert!(Defaults::left_out(&set).is_empty());
        assert_eq!(number(&json!(0.2), d.temperature), 0.2);
        assert_eq!(number(&json!(0), d.temperature), 0.0, "a request may ask for greedy");
        assert_eq!(number(&Value::Null, d.temperature), 0.7);
        assert_eq!(top_k(&json!(5), d.top_k), Some(5), "the request's own wins");
        assert_eq!(top_k(&json!(5.0), d.top_k), Some(5));
        assert_eq!(top_k(&Value::Null, d.top_k), Some(20));
        assert_eq!(top_k(&json!(-1), d.top_k), Some(20), "no top_k a sampler can use: the server's");
        assert_eq!(top_k(&json!(5), None), Some(5));
        assert_eq!(top_k(&json!(0), d.top_k), Some(0), "a request may ask for no cut");
        // no switch is set in the tests, so the parsers give the fixed values
        let c = from_chat_completions(&json!({"messages": []}));
        assert_eq!((c.temperature, c.top_p, c.top_k, c.min_p), (0.0, 1.0, None, 0.0));
    }

    #[test]
    fn messages_request() {
        let req = json!({
            "model": "x", "max_tokens": 100, "stream": true, "system": [{"type": "text", "text": "Be brief."}],
            "thinking": {"type": "enabled", "budget_tokens": 1000},
            "tools": [{"name": "Read", "description": "read a file",
                "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}},
                {"type": "web_search_20250305", "name": "web_search"}],
            "messages": [
                {"role": "user", "content": "Read a.txt"},
                {"role": "assistant", "content": [{"type": "thinking", "thinking": "hm", "signature": "s"},
                    {"type": "text", "text": "Reading."},
                    {"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {"path": "a.txt"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "hello"},
                    {"type": "text", "text": "And?"}]}]});
        let c = from_messages(&req);
        assert_eq!(
            c.msgs,
            vec![
                json!({"role": "system", "content": "Be brief."}),
                json!({"role": "user", "content": "Read a.txt"}),
                json!({"role": "assistant", "content": "Reading.", "tool_calls": [{"id": "toolu_1", "type": "function",
                "function": {"name": "Read", "arguments": {"path": "a.txt"}}}]}),
                json!({"role": "tool", "tool_call_id": "toolu_1", "content": "hello"}),
                json!({"role": "user", "content": "And?"}),
            ]
        );
        assert_eq!(c.tools.len(), 1);
        assert_eq!(c.tools[0]["function"]["name"], "Read");
        assert_eq!(c.tools[0]["function"]["parameters"]["properties"]["path"]["type"], "string");
        assert_eq!((c.max, c.stream, c.think, c.show_reasoning), (100, true, Some(true), true));
    }

    #[test]
    fn messages_request_carries_a_picture() {
        // an image block of either source shape has to reach the vision path, which reads content parts and the
        // order of pictures from them: a dropped block would answer about the words alone and never say so
        let c = from_messages(&json!({"max_tokens": 8, "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "before"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "aGk="}},
                {"type": "text", "text": "after"},
                {"type": "image", "source": {"type": "url", "url": "https://x/y.png"}}]},
            {"role": "user", "content": [{"type": "image", "source": {"type": "base64", "data": "aGk="}}]}]}));
        assert_eq!(
            c.msgs[0]["content"],
            json!([
                {"type": "text", "text": "before"},
                {"image_url": {"url": "data:image/jpeg;base64,aGk="}},
                {"type": "text", "text": "after"},
                {"image_url": {"url": "https://x/y.png"}}])
        );
        assert_eq!(c.msgs[1]["content"], json!([{"image_url": {"url": "data:image/png;base64,aGk="}}]));
        assert_eq!(
            crate::chat::format::images_of(&c.msgs),
            ["data:image/jpeg;base64,aGk=", "https://x/y.png", "data:image/png;base64,aGk="],
            "the pictures arrive in the order their blocks did"
        );
    }

    #[test]
    fn a_picture_a_tool_or_the_responses_api_sends_is_not_left_out() {
        let images = |c: &Chat| crate::chat::format::images_of(&c.msgs);
        // a tool's answer with a picture (a screenshot) keeps it, beside its text
        let c = from_messages(&json!({"messages": [{"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1", "is_error": true, "content": [
                {"type": "text", "text": "the page"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aGk="}}]}]}]}));
        assert_eq!(images(&c), ["data:image/png;base64,aGk="]);
        assert_eq!(crate::chat::format::text_of(&c.msgs[0]), "Error: the page");
        // the Responses API's own picture part, in a message and in a call's output
        let part = json!({"type": "input_image", "image_url": "data:image/png;base64,aGk="});
        let c = from_responses(&json!({"input": [
            {"role": "user", "content": [{"type": "input_text", "text": "what is this?"}, part]},
            {"type": "function_call_output", "call_id": "c1", "output": [part]}]}));
        assert_eq!(images(&c).len(), 2);
        assert_eq!(crate::chat::format::text_of(&c.msgs[0]), "what is this?");
        // a picture in a form that is not read is still one, so the request is refused rather than answered without it
        let c = from_responses(
            &json!({"input": [{"role": "user", "content": [{"type": "input_image", "file_id": "f1"}]}]}),
        );
        assert_eq!(images(&c), [""]);
        // the system's words go first, and a picture beside them is not dropped
        let c = from_responses(&json!({"input": [
            {"role": "developer", "content": [{"type": "input_text", "text": "The logo:"}, part]},
            {"role": "user", "content": "Which colour is it?"}]}));
        assert_eq!(images(&c), ["data:image/png;base64,aGk="]);
        assert_eq!(c.msgs[0], json!({"role": "system", "content": "The logo:"}));
        assert_eq!(c.msgs[1]["role"], "user");
        assert_eq!(c.msgs[2..], [json!({"role": "user", "content": "Which colour is it?"})]);
        // words alone stay one text
        let c =
            from_responses(&json!({"input": [{"role": "user", "content": [{"type": "input_text", "text": "hi"}]}]}));
        assert_eq!(c.msgs, [json!({"role": "user", "content": "hi"})]);
    }

    #[test]
    fn responses_request() {
        let req = json!({
            "model": "x", "instructions": "You are a coder.", "stream": true, "reasoning": {"effort": "low"},
            "tools": [{"type": "function", "name": "shell", "description": "run",
                "parameters": {"type": "object", "properties": {"command": {"type": "array"}}}},
                {"type": "web_search"}],
            "input": [
                {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Be careful."}]},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "List files"}]},
                {"type": "reasoning", "summary": []},
                {"type": "function_call", "call_id": "c1", "name": "shell", "arguments": "{\"command\":[\"ls\"]}"},
                {"type": "function_call_output", "call_id": "c1", "output": "a.txt"}]});
        let c = from_responses(&req);
        assert_eq!(
            c.msgs,
            vec![
                json!({"role": "system", "content": "You are a coder.\n\nBe careful."}),
                json!({"role": "user", "content": "List files"}),
                json!({"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
                "function": {"name": "shell", "arguments": "{\"command\":[\"ls\"]}"}}]}),
                json!({"role": "tool", "tool_call_id": "c1", "content": "a.txt"}),
            ]
        );
        assert_eq!(c.tools.len(), 1);
        assert_eq!((c.think, c.show_reasoning), (Some(true), false));
    }

    #[test]
    fn one_tool_call_is_asked_the_three_ways() {
        // more than one call is allowed unless the request says otherwise, in each API's own words
        let m = json!([{"role": "user", "content": "hi"}]);
        let chat = |v: Value| from_chat_completions(&json!({"messages": m, "parallel_tool_calls": v})).parallel;
        assert_eq!((chat(Value::Null), chat(json!(true)), chat(json!(false))), (true, true, false));
        let resp = |v: Value| from_responses(&json!({"input": "hi", "parallel_tool_calls": v})).parallel;
        assert_eq!((resp(Value::Null), resp(json!(true)), resp(json!(false))), (true, true, false));
        let msgs = |tc: Value| from_messages(&json!({"max_tokens": 8, "messages": m, "tool_choice": tc})).parallel;
        assert!(msgs(Value::Null));
        assert!(msgs(json!({"type": "auto"})));
        assert!(msgs(json!({"type": "auto", "disable_parallel_tool_use": false})));
        assert!(!msgs(json!({"type": "any", "disable_parallel_tool_use": true})));
    }

    fn events(s: &str) -> Vec<Value> {
        s.split("\n\n")
            .filter_map(|e| e.lines().find_map(|l| l.strip_prefix("data: ")))
            .map(|d| serde_json::from_str(d).unwrap())
            .collect()
    }

    #[test]
    fn messages_stream() {
        let mut m = MessagesStream::new(true);
        let mut s = m.start("x", 10);
        s += &m.delta(true, "think");
        s += &m.delta(false, "Hi");
        s += &m.delta(false, " there");
        let calls = json!([{"id": "call_0", "type": "function", "function": {"name": "Read", "arguments": "{\"path\":\"a\"}"}}]);
        s += &m.finish(&calls, "tool_calls", None, &Usage { prompt: 10, cached: 4, output: 5, reasoning: 1 });
        let ev = events(&s);
        let types: Vec<&str> = ev.iter().map(|e| e["type"].as_str().unwrap()).collect();
        assert_eq!(
            types,
            [
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop"
            ]
        );
        assert_eq!(ev[4]["index"], 1);
        assert_eq!(ev[8]["content_block"]["type"], "tool_use");
        assert_eq!(ev[8]["index"], 2);
        assert_eq!(ev[9]["delta"]["partial_json"], "{\"path\":\"a\"}");
        assert_eq!(ev[11]["delta"]["stop_reason"], "tool_use");
        assert_eq!(ev[11]["usage"]["input_tokens"], 6);
        assert_eq!(ev[11]["usage"]["cache_read_input_tokens"], 4);
    }

    #[test]
    fn messages_stream_hides_reasoning() {
        let mut m = MessagesStream::new(false);
        let s =
            m.delta(true, "secret") + &m.delta(false, "ok") + &m.finish(&json!([]), "stop", None, &Usage::default());
        let ev = events(&s);
        assert!(ev.iter().all(|e| e["content_block"]["type"] != "thinking"));
        assert_eq!(ev[0]["index"], 0);
        assert_eq!(ev.iter().find(|e| e["type"] == "message_delta").unwrap()["delta"]["stop_reason"], "end_turn");
    }

    #[test]
    fn responses_stream() {
        let mut r = ResponsesStream::new("x", true, true);
        let mut s = r.start();
        s += &r.delta(true, "plan");
        s += &r.delta(false, "Done");
        let calls = json!([{"function": {"name": "shell", "arguments": "{}"}}]);
        s += &r.finish(&calls, "tool_calls", &Usage { prompt: 3, cached: 0, output: 2, reasoning: 1 });
        let ev = events(&s);
        let seqs: Vec<u64> = ev.iter().map(|e| e["sequence_number"].as_u64().unwrap()).collect();
        assert_eq!(seqs, (0..ev.len() as u64).collect::<Vec<_>>());
        let last = ev.last().unwrap();
        assert_eq!(last["type"], "response.completed");
        let out = last["response"]["output"].as_array().unwrap();
        assert_eq!(
            out.iter().map(|o| o["type"].as_str().unwrap()).collect::<Vec<_>>(),
            ["reasoning", "message", "function_call"]
        );
        assert_eq!(out[1]["content"][0]["text"], "Done");
        assert_eq!(out[2]["arguments"], "{}");
        assert_eq!(last["response"]["usage"]["total_tokens"], 5);
    }

    #[test]
    fn responses_whole() {
        let mut r = ResponsesStream::new("x", false, false);
        assert_eq!(r.start() + &r.delta(true, "hidden") + &r.delta(false, "Hello"), "");
        let v: Value = serde_json::from_str(&r.finish(&json!([]), "length", &Usage::default())).unwrap();
        assert_eq!(v["status"], "incomplete");
        assert_eq!(v["incomplete_details"]["reason"], "max_output_tokens");
        assert_eq!(v["output"].as_array().unwrap().len(), 1);
        assert_eq!(v["output"][0]["content"][0]["text"], "Hello");
    }
}
