//! chat.rs - Ling 3.0's chat format, written from the Bailing V3 chat template its GGUF ships with: each turn is
//! `<role>SYSTEM</role>`, `<role>HUMAN</role>`, `<role>ASSISTANT</role>` or `<role>OBSERVATION</role>`, its text, and
//! the turn end `<|role_end|>`. The system turn carries the tools and one more line, `detailed thinking on|off`, which
//! is how the template asks for reasoning; an assistant turn then opens with its reasoning between `<think>` tags, and
//! its calls are `<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value>` blocks.

use crate::chat::format::{calls_of, props, text_of, tojson, value};
use crate::serve::Call;
use serde_json::{Map, Value};

/// The tags a call is written between: tokens in Ling's vocabulary.
pub const CALL_TAGS: (&str, &str) = ("<tool_call>", "</tool_call>");
/// What ends a turn, and the end of sequence the file names: both stop a reply.
pub const STOP_TAGS: [&str; 2] = ["<|role_end|>", "<|endoftext|>"];
/// The turn end, written after every turn.
const END: &str = "<|role_end|>";

/// The system block's `detailed thinking` line: on when the reply is to reason. The template only writes it when the
/// system message itself does not already name one.
fn thinking(think: bool) -> &'static str {
    if think { "detailed thinking on" } else { "detailed thinking off" }
}

/// The prompt, as the template renders it. `think` is what the request asks for (its `thinking` flag, or the model's
/// default): the system turn gets its `detailed thinking` line, and the reply's opener (`<think>` or an empty
/// `<think></think>`) comes from the caller, so the prompt ends at `<role>ASSISTANT</role>`.
pub fn prompt(msgs: &[Value], tools: &[Value], think: bool) -> String {
    let named = |t: &str| t.contains("detailed thinking on") || t.contains("detailed thinking off");
    let first = msgs.first().filter(|m| m["role"].as_str() == Some("system"));
    let mut s = String::from("<role>SYSTEM</role>");
    if !tools.is_empty() {
        if let Some(m) = first {
            s += &text_of(m);
            s += "\n";
        }
        s += "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with \
              function signatures within <tools></tools> XML tags:\n<tools>";
        for t in tools {
            s += "\n";
            s += &tojson(t);
        }
        s += "\n</tools>\n\nIf none of the functions can be used, point it out. If the given question lacks the \
              parameters required by the function, also point it out.\nIf you need to use a function, for each \
              function call, output the function name and arguments within the following XML format:\n<tool_call>\
              {function-name}\n<arg_key>{arg-key-1}</arg_key>\n<arg_value>{arg-value-1}</arg_value>\n\
              <arg_key>{arg-key-2}</arg_key>\n<arg_value>{arg-value-2}</arg_value>\n...\n</tool_call>\n";
        let sys = first.map(text_of);
        if !named(sys.as_deref().unwrap_or("")) {
            s += thinking(think);
        }
    } else if let Some(m) = first {
        let body = text_of(m);
        s += &body;
        if !named(&body) {
            s += "\n";
            s += thinking(think);
        }
    } else {
        s += thinking(think);
    }
    s += END;
    // the calls of a turn come after its text, and the tools' answers share one OBSERVATION turn
    for (i, m) in msgs.iter().enumerate() {
        let body = text_of(m);
        match m["role"].as_str().unwrap_or("user") {
            "system" if i > 0 => s += &format!("<role>SYSTEM</role>{body}{END}"),
            "system" => {}
            "assistant" => {
                s += "<role>ASSISTANT</role>";
                // the template writes `m.content` as it stands, and puts the reasoning in only when the turn has it
                match body.split_once("</think>") {
                    Some((r, c)) => {
                        let r = r.rsplit("<think>").next().unwrap_or("").trim_matches('\n');
                        s += &format!("\n<think>{r}</think>{}", c.trim_matches('\n'));
                    }
                    None => s += &format!("\n{body}"),
                }
                for (n, (name, args)) in calls_of(m).into_iter().enumerate() {
                    if n > 0 || !body.is_empty() {
                        s += "\n";
                    }
                    s += &format!("<tool_call>{name}");
                    for (k, v) in args {
                        let v = match v {
                            Value::String(x) => x,
                            v => tojson(&v),
                        };
                        s += &format!("<arg_key>{k}</arg_key>\n<arg_value>{v}</arg_value>");
                    }
                    s += "\n</tool_call>";
                }
                s += END;
            }
            "tool" => {
                let group = |j: usize| msgs.get(j).is_some_and(|m| m["role"].as_str() == Some("tool"));
                if i == 0 || !group(i - 1) {
                    s += "<role>OBSERVATION</role>";
                }
                s += &format!("\n<tool_response>\n{body}\n</tool_response>");
                if i + 1 == msgs.len() || !group(i + 1) {
                    s += END;
                }
            }
            _ => s += &format!("<role>HUMAN</role>{body}{END}"),
        }
    }
    // the generation prompt: the assistant turn's role tag, with the opener for the caller to follow
    s + "<role>ASSISTANT</role>"
}

/// The calls in a reply: the name straight after `<tool_call>`, then `<arg_key>`/`<arg_value>` pairs. The template
/// writes a string value as it is and anything else as JSON, so a value is read back by its schema. A body that is not
/// a call is left out.
pub fn read(bodies: &[String], tools: &[Value]) -> Vec<Call> {
    bodies
        .iter()
        .filter_map(|b| {
            let (name, mut rest) = match b.find("<arg_key>") {
                Some(i) => (b[..i].trim(), &b[i..]),
                None => (b.trim(), ""),
            };
            if name.is_empty() || name.contains(char::is_whitespace) {
                return None;
            }
            let props = props(tools, name);
            let mut args = Map::new();
            while let Some(k0) = rest.find("<arg_key>").map(|i| i + 9) {
                let Some(k1) = rest[k0..].find("</arg_key>").map(|i| k0 + i) else { break };
                let Some(v0) = rest[k1..].find("<arg_value>").map(|i| k1 + i + 11) else { break };
                let v1 = rest[v0..].find("</arg_value>").map_or(rest.len(), |i| v0 + i);
                let key = rest[k0..k1].trim();
                args.insert(key.to_string(), value(props, key, &rest[v0..v1]));
                rest = &rest[(v1 + 12).min(rest.len())..];
            }
            Some(Call { name: name.to_string(), args })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::format::fixtures::{chat, named, plain, tools, typed_tools};
    use serde_json::json;

    // The prompt, pinned byte for byte, as the chat template the model ships with renders it: the system turn carries
    // the tools and the `detailed thinking` line, an assistant turn keeps its own calls, the tools' answers share one
    // OBSERVATION turn, and the prompt ends at the assistant's role tag — the opener comes from the caller. The four
    // strings below were written out from the template separately, not from this module.
    const PLAIN_ON: &str = concat!(
        "<role>SYSTEM</role>Be brief.\ndetailed thinking on<|role_end|><role>HUMAN</role>What is the ",
        "weather in Paris?<|role_end|><role>ASSISTANT</role>\nIt is 17C with light rain.<|role_end|><",
        "role>HUMAN</role>Thanks<|role_end|><role>ASSISTANT</role>"
    );

    const PLAIN_OFF: &str = concat!(
        "<role>SYSTEM</role>Be brief.\ndetailed thinking off<|role_end|><role>HUMAN</role>What is the",
        " weather in Paris?<|role_end|><role>ASSISTANT</role>\nIt is 17C with light rain.<|role_end|>",
        "<role>HUMAN</role>Thanks<|role_end|><role>ASSISTANT</role>"
    );

    const WITH_TOOLS: &str = concat!(
        "<role>SYSTEM</role>Be brief.\n# Tools\n\nYou may call one or more functions to assist with t",
        "he user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:",
        "\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description",
        "\": \"Get the weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {",
        "\"type\": \"string\"}}, \"required\": [\"city\"]}}}\n</tools>\n\nIf none of the functions ca",
        "n be used, point it out. If the given question lacks the parameters required by the function",
        ", also point it out.\nIf you need to use a function, for each function call, output the func",
        "tion name and arguments within the following XML format:\n<tool_call>{function-name}\n<arg_k",
        "ey>{arg-key-1}</arg_key>\n<arg_value>{arg-value-1}</arg_value>\n<arg_key>{arg-key-2}</arg_ke",
        "y>\n<arg_value>{arg-value-2}</arg_value>\n...\n</tool_call>\ndetailed thinking on<|role_end|",
        "><role>HUMAN</role>What is the weather in Paris?<|role_end|><role>ASSISTANT</role>\n<tool_ca",
        "ll>get_weather<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n</tool_call><|role_end|",
        "><role>OBSERVATION</role>\n<tool_response>\n17C, light rain\n</tool_response><|role_end|><ro",
        "le>ASSISTANT</role>\nIt is 17C with light rain.<|role_end|><role>HUMAN</role>Thanks<|role_en",
        "d|><role>ASSISTANT</role>"
    );

    const SYS_THINKING: &str = "<role>SYSTEM</role>Be brief.\ndetailed thinking off<|role_end|><role>ASSISTANT</role>";

    #[test]
    fn the_prompt_text() {
        assert_eq!(prompt(&plain(), &[], true), PLAIN_ON);
        // thinking off asks for it in the system turn; the rest of the prompt is the same
        assert_eq!(prompt(&plain(), &[], false), PLAIN_OFF);
        // a system message that names the thinking itself is left as it was written
        let sys = vec![json!({"role": "system", "content": "Be brief.\ndetailed thinking off"})];
        assert_eq!(prompt(&sys, &[], true), SYS_THINKING);
    }

    #[test]
    fn the_prompt_text_with_tools() {
        assert_eq!(prompt(&chat(), &tools(), true), WITH_TOOLS);
    }

    // the calls, read back by the schema: a string value as it stands, an integer as a number
    #[test]
    fn the_calls() {
        let one = vec!["get_weather<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n".to_string()];
        assert_eq!(named(&read(&one, &tools())), vec![("get_weather".into(), json!({"city": "Paris"}))]);
        let two = vec![
            "Read<arg_key>path</arg_key>\n<arg_value>/tmp/a</arg_value>\n".to_string(),
            "calc<arg_key>n</arg_key>\n<arg_value>3</arg_value>\n<arg_key>note</arg_key>\n\
             <arg_value>three</arg_value>\n"
                .to_string(),
        ];
        assert_eq!(
            named(&read(&two, &typed_tools())),
            vec![("Read".into(), json!({"path": "/tmp/a"})), ("calc".into(), json!({"n": 3, "note": "three"}))]
        );
        // a body that is not a call is left out
        assert!(read(&["text with a space in it".to_string()], &tools()).is_empty());
    }
}
