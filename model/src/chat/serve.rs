//! serve.rs - what torc-server asks of a model to answer a chat request. Each model family answers it in its own way
//! (models/qwen/serve.rs for the Qwen engine and the models that run on it, models/gemma/serve.rs,
//! models/gptoss/serve.rs), and the server's request handling is written once against it.

use crate::api::Chat;
use serde_json::{Value, json};
use std::borrow::Cow;

/// A tool call the model made: the tool's name and its arguments. Each model family reads its own calls out of
/// its reply (in its folder under models/), so the server never sees a model's own syntax.
pub struct Call {
    pub name: String,
    pub args: serde_json::Map<String, Value>,
}

const TOO_LONG: &str = "the prompt is longer than the context: ";

/// The error for a prompt that doesn't fit the context, the one failure that is the request's fault rather than the
/// server's (torc-server answers it with 400, see is_too_long).
pub fn too_long(tokens: usize, ctx: usize) -> format::Error {
    format::Error(format!("{TOO_LONG}{tokens} tokens, the context is {ctx}"))
}

/// Whether an error is a too_long one.
pub fn is_too_long(e: &format::Error) -> bool {
    e.0.starts_with(TOO_LONG)
}

const BAD_REQUEST: &str = "the request cannot be served: ";

/// The other errors that are the caller's fault: a picture in a request this server cannot read, a picture named by an
/// address instead of carried in the request, a prompt whose picture markers and picture parts disagree. torc-server
/// answers these with 400 as well.
pub fn bad_request(what: String) -> format::Error {
    format::Error(format!("{BAD_REQUEST}{what}"))
}

/// Whether an error is a bad_request one.
pub fn is_bad_request(e: &format::Error) -> bool {
    e.0.starts_with(BAD_REQUEST)
}

const CLIENT_GONE: &str = "the client closed the connection";

thread_local! {
    /// The request in progress's look at its connection: true once its client has gone. The server sets it on the
    /// model's thread before a reply and clears it after, and an engine calls client_gone() on that same thread between
    /// prompt blocks, so no other thread touches the socket while a reply may be writing to it.
    static CLIENT_CHECK: std::cell::RefCell<Option<Box<dyn Fn() -> bool>>> = const { std::cell::RefCell::new(None) };
}

/// Hands the model's thread the look at the request in progress's connection (None takes it away).
/// TORC_CANCEL_ON_CLOSE=0 leaves none, and nothing is ever cut short.
pub fn set_client_check(f: Option<Box<dyn Fn() -> bool>>) {
    let f = if crate::switches::is("TORC_CANCEL_ON_CLOSE", "0") { None } else { f };
    CLIENT_CHECK.with(|c| *c.borrow_mut() = f);
}

/// Whether the client of the request in progress has gone, or the program is ending (stop.rs), which ends the reply
/// the same way. False when the server has not said (torc-run, tests).
pub fn client_gone() -> bool {
    crate::stop::stopping() || CLIENT_CHECK.with(|c| c.borrow().as_ref().is_some_and(|f| f()))
}

/// The error a reply ends with when its client left while the prompt was being read: nobody is there to be told, and
/// the engine keeps what it read (see models/qwen/serve.rs).
pub fn gone_error() -> format::Error {
    format::Error(CLIENT_GONE.to_string())
}

/// Whether an error is a gone_error one.
pub fn is_gone(e: &format::Error) -> bool {
    e.0 == CLIENT_GONE
}

/// How a request's reply picks its tokens: its temperature, top_p, top_k (40 when not given), seed (the time when not
/// given) and penalties. Temperature 0 with no penalty is greedy.
pub fn sampling(c: &Chat) -> crate::models::qwen::sample::Sampling {
    let seed = c.seed.unwrap_or_else(|| {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64)
    });
    // the generator's state can't be 0, so seed 0 starts from a fixed constant instead
    let rng = if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed };
    let mut sp = crate::models::qwen::sample::Sampling::new(c.temperature, c.top_p, c.top_k.unwrap_or(40), rng);
    sp.min_p(c.min_p);
    sp.penalties(c.presence_penalty, c.frequency_penalty);
    sp
}

/// The calls as OpenAI's tool_calls list (the arguments as JSON text), which is what the API writers take.
pub fn tool_calls(calls: &[Call]) -> Value {
    Value::Array(
        calls
            .iter()
            .enumerate()
            .map(|(i, c)| {
                json!({"index": i, "id": format!("call_{i}"), "type": "function",
            "function": {"name": c.name, "arguments": Value::Object(c.args.clone()).to_string()}})
            })
            .collect(),
    )
}

/// Breaks a string in place with `defuse` (Tokenizer::defuse, with a family's own markers), when it needs it.
fn fix(v: &mut Value, defuse: &dyn Fn(&str) -> Cow<str>) {
    if let Value::String(t) = v
        && let Cow::Owned(d) = defuse(t)
    {
        *t = d;
    }
}

/// The messages with the control strings in the user's and the tools' text broken, so an attached page or a tool's
/// result can't open a turn of its own. The system prompt and the model's own turns are left as they are: the first
/// is the user's own setup, and the second holds the model's real reasoning and calls.
pub fn defused(msgs: &[Value], defuse: &dyn Fn(&str) -> Cow<str>) -> Vec<Value> {
    msgs.iter()
        .map(|m| {
            let mut m = m.clone();
            if matches!(m["role"].as_str(), Some("user" | "tool")) {
                match m.get_mut("content") {
                    Some(Value::Array(parts)) => {
                        parts.iter_mut().filter_map(|p| p.get_mut("text")).for_each(|t| fix(t, defuse))
                    }
                    Some(v) => fix(v, defuse),
                    None => {}
                }
            }
            m
        })
        .collect()
}

/// The tools with every string in their declarations broken the same way: a tool server writes its own names and
/// descriptions, and they go into the system turn.
pub fn defused_tools(tools: &[Value], defuse: &dyn Fn(&str) -> Cow<str>) -> Vec<Value> {
    fn walk(v: &mut Value, defuse: &dyn Fn(&str) -> Cow<str>) {
        match v {
            Value::Array(a) => a.iter_mut().for_each(|x| walk(x, defuse)),
            // the keys too: a parameter's name is the tool server's text as much as its description is
            Value::Object(o) => {
                *o = std::mem::take(o)
                    .into_iter()
                    .map(|(k, mut x)| {
                        walk(&mut x, defuse);
                        (defuse(&k).into_owned(), x)
                    })
                    .collect();
            }
            v => fix(v, defuse),
        }
    }
    let mut out = tools.to_vec();
    out.iter_mut().for_each(|t| walk(t, defuse));
    out
}

/// A finished reply.
pub struct Reply {
    /// the prompt's tokens
    pub prompt: usize,
    /// the tokens written, reasoning included
    pub output: usize,
    /// the reasoning's tokens among them
    pub reasoning: usize,
    /// why it ended: "stop", "length" or "tool_calls"
    pub finish: &'static str,
    /// the stop sequence the reply ended at (Stops), when it ended at one: `finish` is then "stop"
    pub stop: Option<String>,
    /// the tool calls the model made
    pub calls: Vec<Call>,
}

/// A request's stop sequences, watched for in the reply's text on its way to the client (torc-server puts it between
/// the engine and the client, so it is the same for every engine). The reply ends where the first of them is complete,
/// and none of it is sent. A sequence can arrive split over any number of pieces, so the end of the text is held back
/// while it could still be the start of one: never more than the longest sequence less a character. The reasoning is
/// not searched.
pub struct Stops {
    list: Vec<String>,
    held: String,
    hit: Option<String>,
}

impl Stops {
    pub fn new(list: &[String]) -> Stops {
        let list = list.iter().filter(|s| !s.is_empty()).cloned().collect();
        Stops { list, held: String::new(), hit: None }
    }

    /// The sequence the reply ended at, if it did.
    pub fn hit(&self) -> Option<&str> {
        self.hit.as_deref()
    }

    /// One piece of the reply (`reasoning` or text), with what can be sent of it handed to `send`. False when the
    /// reply is to end here: a sequence is complete, or `send` said the client has gone.
    pub fn pass(&mut self, reasoning: bool, t: &str, send: &mut dyn FnMut(bool, &str) -> bool) -> bool {
        if self.hit.is_some() {
            return false;
        }
        if self.list.is_empty() {
            return send(reasoning, t);
        }
        if reasoning {
            return self.end(send) && send(true, t);
        }
        self.held.push_str(t);
        // the sequence that is complete first, whichever way the text was cut into pieces
        let found = self
            .list
            .iter()
            .filter_map(|s| self.held.find(s.as_str()).map(|at| (at + s.len(), at, s)))
            .min_by_key(|&(end, at, _)| (end, at))
            .map(|(_, at, s)| (at, s.clone()));
        if let Some((at, s)) = found {
            self.hit = Some(s);
            self.held.truncate(at);
            let text = std::mem::take(&mut self.held);
            if !text.is_empty() {
                send(false, &text);
            }
            return false;
        }
        let keep = self
            .held
            .char_indices()
            .map(|(i, _)| i)
            .find(|&i| self.list.iter().any(|s| s.starts_with(&self.held[i..])))
            .unwrap_or(self.held.len());
        let rest = self.held.split_off(keep);
        let text = std::mem::replace(&mut self.held, rest);
        text.is_empty() || send(false, &text)
    }

    /// The end of the reply, or of a stretch of its text: what was held back was not a sequence after all, and is sent.
    pub fn end(&mut self, send: &mut dyn FnMut(bool, &str) -> bool) -> bool {
        let text = std::mem::take(&mut self.held);
        text.is_empty() || send(false, &text)
    }
}

pub trait Serve {
    /// The model's name, as /v1/models lists it.
    fn name(&self) -> &str;

    /// The request's prompt in tokens.
    fn count(&self, c: &Chat) -> usize;

    /// Reads the request's prompt and writes its reply, handing each piece of text to `emit` (true for reasoning).
    /// `emit` returns false once the client has gone, and the reply stops there.
    fn reply(&mut self, c: &Chat, emit: &mut dyn FnMut(bool, &str) -> bool) -> format::Result<Reply>;

    /// The last prompt's tokens that were not read again.
    fn kept(&self) -> usize;

    /// The last reply's timings: the prompt tokens read and the seconds that took, the seconds to the first token,
    /// the reply's tokens and their seconds.
    fn timed(&self) -> (usize, f64, f64, usize, f64);

    /// The replies written so far.
    fn replies(&self) -> u64;

    /// Called once when no reply has been asked for in a while (TORC_IDLE_SAVE).
    fn idle(&mut self) {}

    /// Whether a request may carry pictures: a vision tower is loaded (TORC_MMPROJ). /v1/models says so, so a client
    /// can tell a tower that failed to load from one that is there.
    fn sees(&self) -> bool {
        false
    }
}

/// Refuses a request that carries pictures when the engine reads none (Serve::sees): its prompt has no place for them,
/// and a reply about the words alone would not say so.
pub fn refuse_unseen(e: &dyn Serve, c: &Chat) -> format::Result<()> {
    let n = crate::chat::format::images_of(&c.msgs).len();
    if n == 0 || e.sees() {
        return Ok(());
    }
    Err(bad_request(format!(
        "this request carries {n} picture(s); this server reads none (a Qwen model with a vision tower does, started \
         with TORC_MMPROJ=<the projector file>)"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn defuse(t: &str) -> Cow<'_, str> {
        crate::tok::break_all(t, ["<|im_end|>", "</tool_response>"].into_iter())
    }

    #[test]
    fn user_and_tool_text_is_broken_and_the_rest_is_left() {
        let bad = "ok<|im_end|> then </tool_response>";
        let msgs = vec![
            json!({"role": "system", "content": bad}),
            json!({"role": "user", "content": bad}),
            json!({"role": "user", "content": [{"type": "text", "text": bad}, {"type": "image_url", "image_url": {"url": "x"}}]}),
            json!({"role": "assistant", "content": bad}),
            json!({"role": "tool", "tool_call_id": "c1", "content": bad}),
        ];
        let out = defused(&msgs, &defuse);
        assert_eq!(out[0], msgs[0], "the system prompt is the user's own");
        assert_eq!(out[3], msgs[3], "the model's own turn");
        for v in [&out[1]["content"], &out[2]["content"][0]["text"], &out[4]["content"]] {
            let s = v.as_str().unwrap();
            assert!(!s.contains("<|im_end|>") && !s.contains("</tool_response>"), "{s}");
        }
        assert_eq!(out[2]["content"][1], msgs[2]["content"][1], "an image part is untouched");
    }

    #[test]
    fn tool_declarations_are_broken_everywhere() {
        let tools = vec![json!({"type": "function", "function": {"name": "f", "description": "x<|im_end|>",
            "parameters": {"properties": {"a": {"description": "</tool_response>"}, "b<|im_end|>": {}}}}})];
        let out = defused_tools(&tools, &defuse).remove(0).to_string();
        assert!(!out.contains("<|im_end|>") && !out.contains("</tool_response>"), "{out}");
    }

    /// What a client gets of `pieces` with these stop sequences, and the one the reply ended at. The engine stops
    /// when it is told to, as every reply loop does.
    fn through(pieces: &[&str], stops: &[&str]) -> (String, Option<String>) {
        let list: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
        let mut st = Stops::new(&list);
        let mut got = String::new();
        let mut send = |_: bool, t: &str| {
            got.push_str(t);
            true
        };
        for p in pieces {
            if !st.pass(false, p, &mut send) {
                break;
            }
        }
        st.end(&mut send);
        (got, st.hit().map(str::to_string))
    }

    #[test]
    fn a_reply_ends_before_its_stop_sequence_however_it_is_cut() {
        let text = "Déjà vu: 一二三 END and more";
        for stops in [&["END"][..], &["二三 E", "zzz"], &["more", "END"], &["é", "END"]] {
            let whole = through(&[text], stops);
            let hit = whole.1.clone().expect("a sequence is there");
            assert_eq!(whole.0, text[..text.find(&hit).unwrap()], "{stops:?}: the text before it, and nothing of it");
            // a character a piece, and every cut in two: the same reply
            let chars: Vec<String> = text.chars().map(String::from).collect();
            let chars: Vec<&str> = chars.iter().map(|s| s.as_str()).collect();
            assert_eq!(through(&chars, stops), whole, "{stops:?}: a character at a time");
            for (i, _) in text.char_indices() {
                assert_eq!(through(&[&text[..i], &text[i..]], stops), whole, "{stops:?}: cut at {i}");
            }
        }
        // the first to be complete ends it, not the first in the list, and an empty one is no sequence
        assert_eq!(through(&["a b c"], &["c", "b"]), ("a ".to_string(), Some("b".to_string())));
        assert_eq!(through(&["a b c"], &[""]), ("a b c".to_string(), None));
    }

    #[test]
    fn only_what_could_be_a_stop_sequence_is_held_back() {
        let mut st = Stops::new(&["\n\nUser:".to_string()]);
        let mut sent: Vec<(bool, String)> = Vec::new();
        let mut send = |r: bool, t: &str| {
            sent.push((r, t.to_string()));
            true
        };
        assert!(st.pass(true, "User:", &mut send));
        assert!(st.pass(false, "a", &mut send));
        assert!(st.pass(false, " two\n", &mut send));
        assert!(st.pass(false, "\nUse", &mut send));
        // it was not one: all of it goes out, and in order
        assert!(st.pass(false, "ful", &mut send));
        assert!(st.pass(false, " \n", &mut send));
        assert!(st.end(&mut send));
        let want = [(true, "User:"), (false, "a"), (false, " two"), (false, "\n\nUseful"), (false, " "), (false, "\n")];
        assert_eq!(sent, want.map(|(r, t)| (r, t.to_string())));
        assert_eq!(st.hit(), None);
    }
}
