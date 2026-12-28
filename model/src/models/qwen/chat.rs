//! chat.rs - the Qwen models' chat format: ChatML, with tools written the way the Qwen3.5 / 3.6 chat template writes
//! them (its XML dialect), and the reader of the calls a reply makes in it.

use crate::chat::format::{props, text_of, text_of_pics, tojson, tool_answers, value};
use crate::serve::Call;
use serde_json::{Map, Value};

/// The tags a call is written between: tokens in the Qwen vocabularies.
pub const CALL_TAGS: (&str, &str) = ("<tool_call>", "</tool_call>");

/// The call format that follows the tools: the Qwen3.5 / 3.6 chat template's own text (THIRD-PARTY-NOTICES.md).
const TOOL_CALL_RULES: &str = "\n\n\
If you choose to call a function ONLY reply in the following format with NO suffix:\n\n\
<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n\
<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n\
</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified \
format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n\
- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural \
language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question \
like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

/// The ChatML text of the messages, ending with the assistant's turn opened. With tools, it writes them the way the
/// Qwen3.5 / 3.6 template does: the tools and the call format go in the system message, followed by the caller's own
/// system text; the assistant's calls become <tool_call> blocks; and consecutive tool answers become one user turn of
/// <tool_response> blocks.
pub fn prompt(msgs: &[Value], tools: &[Value]) -> String {
    let mut s = String::new();
    let mut i = 0;
    if !tools.is_empty() {
        let mut sys = String::from("# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for t in tools {
            sys += "\n";
            sys += &tojson(t);
        }
        sys += "\n</tools>";
        sys += TOOL_CALL_RULES;
        if msgs.first().is_some_and(|m| m["role"].as_str() == Some("system")) {
            let u = text_of(&msgs[0]);
            if !u.trim().is_empty() {
                sys += "\n\n";
                sys += u.trim();
            }
            i = 1;
        }
        s += &format!("<|im_start|>system\n{sys}<|im_end|>\n");
    }
    s + &chatml(msgs, i)
}

/// The Qwen4 reasoning effort a request asks for: off, low, high or xhigh, high by default; thinking off is effort
/// off. The prompt says it, and with effort off the reply opens with its think block already closed.
pub fn effort4(think: bool, effort: Option<&str>) -> &'static str {
    if !think {
        return "off";
    }
    match effort {
        Some("off") | Some("none") | Some("minimal") => "off",
        Some("low") => "low",
        Some("xhigh") => "xhigh",
        _ => "high",
    }
}

/// The Qwen4-35B-A3B release template: its first system block is always written, opening with the reasoning-effort
/// line (`Reasoning effort is set to off|low|high|xhigh.`); the tools follow in the same block, with the release's
/// shorter call format, and the caller's own system text stays an ordinary system turn.
pub fn prompt4(msgs: &[Value], tools: &[Value], think: bool, effort: Option<&str>) -> String {
    let effort = effort4(think, effort);
    let mut s = format!("<|im_start|>system\nReasoning effort is set to {effort}.");
    if !tools.is_empty() {
        s += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided \
              with function signatures within <tools></tools> XML tags:\n<tools>";
        for t in tools {
            s += "\n";
            s += &tojson(t);
        }
        s += "\n</tools>\n\nIf you choose to call a function, use exactly this format:\n\
              <tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n\
              </function>\n</tool_call>";
    }
    s += "<|im_end|>\n";
    s + &chatml4(msgs)
}

/// Where a prompt's system turns end: the byte after the last of the system blocks it opens with, or None when it
/// opens with none. A Qwen4 prompt opens with two when the caller sends a system message (the effort line's block,
/// then the caller's own), and the server's system prompt mark belongs after both.
pub fn system_end(base: &str) -> Option<usize> {
    system_ends(base).1
}

/// Where the first of a prompt's opening system blocks ends, and where the last does (system_end). The first is None
/// when the prompt opens with fewer than two. A Qwen4 prompt's first block holds the effort line and the tools, which
/// stay the same between chats whose own system message differs.
pub fn system_ends(base: &str) -> (Option<usize>, Option<usize>) {
    const OPEN: &str = "<|im_start|>system\n";
    const CLOSE: &str = "<|im_end|>\n";
    let (mut first, mut end) = (None, 0);
    while let Some(rest) = base[end..].strip_prefix(OPEN) {
        let Some(c) = rest.find(CLOSE) else { break };
        if end > 0 && first.is_none() {
            first = Some(end);
        }
        end += OPEN.len() + c + CLOSE.len();
    }
    (first, (end > 0).then_some(end))
}

/// The messages as the Qwen4 release template writes them: every assistant turn opens with its reasoning in a think
/// block (empty when there is none), its calls follow its text with nothing between them, and each tool answer is a
/// turn of its own. Ends with the assistant's turn opened.
fn chatml4(msgs: &[Value]) -> String {
    let mut s = String::new();
    for m in msgs {
        let role = match m["role"].as_str().unwrap_or("user") {
            "developer" => "system",
            r => r,
        };
        match role {
            "assistant" => {
                let reasoning = m["reasoning_content"].as_str().or(m["reasoning"].as_str()).unwrap_or("").trim();
                let mut body = format!("<think>{reasoning}</think>{}", text_of_pics(m).trim());
                for c in m["tool_calls"].as_array().map(|v| v.as_slice()).unwrap_or(&[]) {
                    body += "<tool_call>\n<function=";
                    body += c["function"]["name"].as_str().unwrap_or("");
                    body += ">\n";
                    body += &params(&c["function"]["arguments"]);
                    body += "</function>\n</tool_call>";
                }
                s += &format!("<|im_start|>assistant\n{body}<|im_end|>\n");
            }
            "tool" => s += &format!("<|im_start|>tool\n{}\n<|im_end|>\n", text_of_pics(m)),
            r => s += &format!("<|im_start|>{r}\n{}<|im_end|>\n", text_of_pics(m)),
        }
    }
    s + "<|im_start|>assistant\n"
}

/// A call's arguments as <parameter=KEY> blocks: from a JSON string, as OpenAI sends them, or an object. A string
/// value is written as it is, anything else as JSON.
fn params(args: &Value) -> String {
    let args = match args {
        Value::String(a) => serde_json::from_str::<Value>(a).unwrap_or(Value::Null),
        v => v.clone(),
    };
    let mut s = String::new();
    if let Value::Object(o) = args {
        for (k, v) in o {
            s += &format!("<parameter={k}>\n");
            s += &match v {
                Value::String(x) => x,
                v => tojson(&v),
            };
            s += "\n</parameter>\n";
        }
    }
    s
}

/// The messages themselves: the loop every Qwen-family prompt shares (its turns, the call and answer blocks, the
/// opened assistant turn), starting at message `i`.
fn chatml(msgs: &[Value], mut i: usize) -> String {
    let mut s = String::new();
    // Qwen3.5 / 3.6 chat template: an assistant turn that follows the final user message is rendered with an
    // (empty) think block, and every turn before that message is rendered with no reasoning at all
    let lastq = msgs.iter().rposition(|m| m["role"].as_str() == Some("user")).unwrap_or(0);
    while i < msgs.len() {
        let m = &msgs[i];
        let role = m["role"].as_str().unwrap_or("user");
        if role == "tool" {
            s += &format!("<|im_start|>user\n{}<|im_end|>\n", tool_answers(msgs, &mut i, text_of_pics));
            continue;
        }
        let mut body = text_of_pics(m);
        if role == "assistant" {
            let tn = body.trim().len();
            for (k, c) in m["tool_calls"].as_array().map(|v| v.as_slice()).unwrap_or(&[]).iter().enumerate() {
                body += match (k, tn) {
                    (0, 0) => "<tool_call>\n<function=",
                    (0, _) => "\n\n<tool_call>\n<function=",
                    _ => "\n<tool_call>\n<function=",
                };
                body += c["function"]["name"].as_str().unwrap_or("");
                body += ">\n";
                // the arguments: a JSON string, as OpenAI sends them, or an object
                let args = match &c["function"]["arguments"] {
                    Value::String(a) => serde_json::from_str::<Value>(a).unwrap_or(Value::Null),
                    v => v.clone(),
                };
                if let Value::Object(o) = args {
                    for (k, v) in o {
                        body += &format!("<parameter={k}>\n");
                        body += &match v {
                            Value::String(x) => x,
                            v => tojson(&v),
                        };
                        body += "\n</parameter>\n";
                    }
                }
                body += "</function>\n</tool_call>";
            }
        }
        let think = if role == "assistant" && i > lastq { "<think>\n\n</think>\n\n" } else { "" };
        s += &format!("<|im_start|>{role}\n{think}{body}<|im_end|>\n");
        i += 1;
    }
    s + "<|im_start|>assistant\n"
}

/// The calls in the bodies of a reply's <tool_call> blocks: <function=NAME> followed by <parameter=KEY>\nVALUE\n
/// </parameter> blocks. A body that is not a call is left out.
pub fn read(bodies: &[String], tools: &[Value]) -> Vec<Call> {
    let find = |s: &str, w: &str| s.find(w);
    bodies
        .iter()
        .filter_map(|b| {
            let f = find(b, "<function=")? + 10;
            let gt = f + find(&b[f..], ">")?;
            let name = &b[f..gt];
            let props = props(tools, name);
            let mut args = Map::new();
            let mut p = gt + 1;
            while let Some(q) = find(&b[p..], "<parameter=") {
                let q = p + q + 11;
                let Some(kg) = find(&b[q..], ">").map(|x| q + x) else { break };
                let v0 = kg + 1;
                let Some(ve) = find(&b[v0..], "</parameter>").map(|x| v0 + x) else { break };
                p = ve + 12;
                let v = b[v0..ve].strip_prefix('\n').unwrap_or(&b[v0..ve]);
                let v = v.strip_suffix('\n').unwrap_or(v);
                let key = &b[q..kg];
                args.insert(key.to_string(), value(props, key, v));
            }
            Some(Call { name: name.to_string(), args })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::format::fixtures::{chat, plain, tools, typed_tools, want};
    use crate::serve::tool_calls;
    use serde_json::json;

    // The prompt text, pinned byte for byte. A slip in a template doesn't crash: the model just answers worse.
    #[test]
    fn the_prompt_text() {
        assert_eq!(
            prompt(&plain(), &[]),
            want(
                r##""<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nWhat is the weather in Paris?<|im_end|>\n<|im_start|>assistant\nIt is 17C with light rain.<|im_end|>\n<|im_start|>user\nThanks<|im_end|>\n<|im_start|>assistant\n""##
            ),
            "plain"
        );
        assert_eq!(
            prompt(&chat(), &tools()),
            want(
                r##""<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get the weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>\n\nBe brief.<|im_end|>\n<|im_start|>user\nWhat is the weather in Paris?<|im_end|>\n<|im_start|>assistant\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n17C, light rain\n</tool_response><|im_end|>\n<|im_start|>assistant\nIt is 17C with light rain.<|im_end|>\n<|im_start|>user\nThanks<|im_end|>\n<|im_start|>assistant\n""##
            ),
            "tools"
        );
    }

    // The Qwen4 release template: the effort line block first, always; the caller's system text stays its own turn.
    #[test]
    fn the_prompt_text_qwen4() {
        // the release's own template rendered with jinja2 (add_generation_prompt, less the opener the server adds)
        assert_eq!(
            prompt4(&plain(), &[], true, None),
            want(
                r##""<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nWhat is the weather in Paris?<|im_end|>\n<|im_start|>assistant\n<think></think>It is 17C with light rain.<|im_end|>\n<|im_start|>user\nThanks<|im_end|>\n<|im_start|>assistant\n""##
            ),
            "plain"
        );
        assert_eq!(
            prompt4(&plain(), &[], false, None),
            want(
                r##""<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nWhat is the weather in Paris?<|im_end|>\n<|im_start|>assistant\n<think></think>It is 17C with light rain.<|im_end|>\n<|im_start|>user\nThanks<|im_end|>\n<|im_start|>assistant\n""##
            ),
            "thinking off"
        );
        assert_eq!(
            prompt4(&plain(), &[], false, Some("xhigh")),
            prompt4(&plain(), &[], true, Some("off")),
            "thinking off is effort off whatever effort is named"
        );
        assert_eq!(
            prompt4(&chat(), &tools(), true, Some("low")),
            want(
                r##""<|im_start|>system\nReasoning effort is set to low.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get the weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nWhat is the weather in Paris?<|im_end|>\n<|im_start|>assistant\n<think></think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\n17C, light rain\n<|im_end|>\n<|im_start|>assistant\n<think></think>It is 17C with light rain.<|im_end|>\n<|im_start|>user\nThanks<|im_end|>\n<|im_start|>assistant\n""##
            ),
            "tools"
        );
    }

    /// The system prompt's mark goes after the caller's own system text in every format, so that a new chat with the
    /// same system prompt reads only its own messages. Qwen4 writes the effort line's block before it.
    #[test]
    fn the_system_turns_end_after_the_callers_text() {
        let after = |p: &str| p[system_end(p).expect("a system turn")..].to_string();
        let user = "<|im_start|>user\nWhat is the weather in Paris?";
        assert!(after(&prompt(&plain(), &[])).starts_with(user), "plain");
        assert!(after(&prompt(&chat(), &tools())).starts_with(user), "tools");
        for (think, effort) in [(true, None), (false, None), (true, Some("xhigh"))] {
            let p = prompt4(&plain(), &[], think, effort);
            assert!(after(&p).starts_with(user), "Qwen4, thinking {think}, effort {effort:?}");
            assert!(p[..system_end(&p).unwrap()].ends_with("Be brief.<|im_end|>\n"));
        }
        assert!(after(&prompt4(&chat(), &tools(), true, Some("low"))).starts_with(user), "Qwen4 with tools");
        // no system message from the caller: Qwen4's own block is all there is, the other format has none
        let bare = vec![json!({"role": "user", "content": "Hello"})];
        assert!(after(&prompt4(&bare, &[], true, None)).starts_with("<|im_start|>user\nHello"));
        assert_eq!(system_end(&prompt(&bare, &[])), None);
        // a block that is never closed is not a system turn
        assert_eq!(system_end("<|im_start|>system\nBe brief."), None);
        // the first block's end: only where the caller's system message follows a block of the format's own
        let p = prompt4(&chat(), &tools(), true, Some("low"));
        let (first, last) = system_ends(&p);
        assert!(p[..first.unwrap()].ends_with("</tool_call><|im_end|>\n"));
        assert!(p[first.unwrap()..last.unwrap()].ends_with("Be brief.<|im_end|>\n"));
        assert_eq!(system_ends(&prompt4(&bare, &[], true, None)).0, None);
        assert_eq!(system_ends(&prompt(&plain(), &[])).0, None);
    }

    /// A picture in a tool's answer has its marker in the prompt, in both families' formats: the server refuses a
    /// request whose pictures and markers do not match.
    #[test]
    fn a_picture_in_a_tools_answer_is_marked() {
        let pic = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}});
        let msgs = vec![
            json!({"role": "user", "content": "Take a screenshot"}),
            json!({"role": "tool", "content": [{"type": "text", "text": "Here:"}, pic]}),
        ];
        let mark = crate::chat::format::VISION_MARK;
        assert_eq!(prompt4(&msgs, &[], true, None).matches(mark).count(), 1);
        assert_eq!(chatml(&msgs, 0).matches(mark).count(), 1);
    }

    #[test]
    fn calls_as_openai_writes_them() {
        let bodies = vec![
            "\n<function=Read>\n<parameter=path>\na/b.txt\n</parameter>\n</function>\n".to_string(),
            "\n<function=calc>\n<parameter=n>\n42\n</parameter>\n<parameter=opts>\n{\"a\": 1, \"b\": [true, null]}\n</parameter>\n<parameter=tags>\n[\"x\", \"y\"]\n</parameter>\n<parameter=note>\n123\n</parameter>\n<parameter=any>\ntrue\n</parameter>\n<parameter=mode>\nfast\n</parameter>\n<parameter=bad>\nnot json\n</parameter>\n</function>\n".to_string(),
            "<function=unknown_tool><parameter=k>{\"k\":1}</parameter></function>".to_string(),
            "\n<function=Write>\n<parameter=text>\nline one\nline two\n\n  indented \"quoted\" \\ back\n</parameter>\n<parameter=path>\nC:\\x\\y.txt\n</parameter>\n</function>\n".to_string(),
            "no function here".to_string(),
            "\n<function=now>\n</function>\n".to_string(),
        ];
        let want: Value = serde_json::from_str(r##"[{"index":0,"id":"call_0","type":"function","function":{"name":"Read","arguments":"{\"path\":\"a/b.txt\"}"}},{"index":1,"id":"call_1","type":"function","function":{"name":"calc","arguments":"{\"n\":42,\"opts\":{\"a\":1,\"b\":[true,null]},\"tags\":[\"x\",\"y\"],\"note\":\"123\",\"any\":\"true\",\"mode\":\"fast\",\"bad\":\"not json\"}"}},{"index":2,"id":"call_2","type":"function","function":{"name":"unknown_tool","arguments":"{\"k\":\"{\\\"k\\\":1}\"}"}},{"index":3,"id":"call_3","type":"function","function":{"name":"Write","arguments":"{\"text\":\"line one\\nline two\\n\\n  indented \\\"quoted\\\" \\\\ back\",\"path\":\"C:\\\\x\\\\y.txt\"}"}},{"index":4,"id":"call_4","type":"function","function":{"name":"now","arguments":"{}"}}]"##).unwrap();
        assert_eq!(tool_calls(&read(&bodies, &typed_tools())), want);
        assert_eq!(tool_calls(&read(&bodies, &typed_tools())).to_string(), want.to_string());
    }
}
