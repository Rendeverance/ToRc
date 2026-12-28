//! template.rs - a chat template of the user's own: `TORC_CHAT_TEMPLATE` names a Jinja file, and the prompt is then
//! what that file renders instead of the model family's own format (models/*/chat.rs). It is read as the model makers'
//! templates are written for transformers: `messages`, `tools`, `add_generation_prompt`, `enable_thinking`,
//! `reasoning_effort`, `bos_token` and `eos_token`; blocks trimmed as transformers trims them; `tojson` as Python
//! writes JSON; the Python methods those templates call on text, lists and maps (minijinja-contrib's pycompat);
//! `raise_exception` and `strftime_now`.
//!
//! Only the prompt changes. The reply is read as the model family's is, so its tool calls have to come back in that
//! family's format.

use minijinja::value::{Kwargs, Value as V};
use minijinja::{Environment, Error, ErrorKind};
use serde_json::{Value, json};
use std::sync::OnceLock;

/// A loaded template.
pub struct Template {
    env: Environment<'static>,
    /// the file, for messages
    pub path: String,
}

/// The name the one template has in its environment.
const NAME: &str = "chat";

/// A prompt as a template wrote it: the text up to where the reply's own opening begins, that opening (a think block
/// the template opens, or closes at once; empty when it opens none), and whether the reply starts as reasoning.
#[derive(Debug, PartialEq)]
pub struct Rendered {
    pub base: String,
    pub opener: String,
    pub thinks: bool,
}

impl Template {
    /// The template in `source`. Err with what the template's parser said.
    pub fn new(source: &str, path: &str) -> Result<Template, String> {
        let mut env = Environment::new();
        let mut syntax = minijinja::syntax::SyntaxConfig::builder();
        syntax.trim_blocks(true).lstrip_blocks(true);
        env.set_syntax(syntax.build().map_err(|e| e.to_string())?);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_filter("tojson", tojson);
        env.add_function("raise_exception", |text: String| -> Result<V, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, text))
        });
        env.add_function("strftime_now", |format: String| strftime(&format, now()));
        env.add_template_owned(NAME, without_generation(source)).map_err(|e| format!("{e:#}"))?;
        Ok(Template { env, path: path.to_string() })
    }

    fn text(&self, ctx: &Value) -> Result<String, String> {
        let ctx: V = serde_json::from_value(ctx.clone()).map_err(|e| e.to_string())?;
        let t = self.env.get_template(NAME).map_err(|e| e.to_string())?;
        t.render(ctx).map_err(|e| format!("{e:#}"))
    }

    /// The prompt for these messages and tools. The template is rendered with the reply's turn opened and without
    /// it: what the first adds to the second is the turn's opening, and a think tag in that opening is where the
    /// reply's own part begins (Rendered). Err with what the template said (its own raise_exception, or a fault).
    pub fn render(
        &self,
        msgs: &[Value],
        tools: &[Value],
        think: bool,
        effort: Option<&str>,
        tokens: (&str, &str),
    ) -> Result<Rendered, String> {
        let mut ctx = json!({
            "messages": msgs.iter().map(message).collect::<Vec<_>>(),
            "add_generation_prompt": true,
            "enable_thinking": think,
            "bos_token": tokens.0,
            "eos_token": tokens.1,
        });
        // templates ask `if tools`: none is left undefined, as transformers leaves it
        if !tools.is_empty() {
            ctx["tools"] = Value::Array(tools.to_vec());
        }
        if let Some(e) = effort {
            ctx["reasoning_effort"] = json!(e);
        }
        let full = self.text(&ctx)?;
        ctx["add_generation_prompt"] = json!(false);
        let closed = self.text(&ctx)?;
        Ok(split(full, &closed))
    }
}

/// The template without transformers' `{% generation %}` and `{% endgeneration %}` tags, which mark the assistant's
/// text for training and write nothing: each becomes a comment with the same whitespace signs, so what is trimmed
/// around it stays as it was.
fn without_generation(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(at) = rest.find("{%") {
        let Some(len) = rest[at..].find("%}") else { break };
        let inner = &rest[at + 2..at + len];
        let sign = |c: Option<char>| c.filter(|c| *c == '-' || *c == '+');
        let (lead, trail) = (sign(inner.chars().next()), sign(inner.chars().last()));
        let word = inner.trim_matches(['-', '+']).trim();
        out += &rest[..at];
        if word == "generation" || word == "endgeneration" {
            out += &format!(
                "{{#{} {}#}}",
                lead.map_or(String::new(), String::from),
                trail.map_or(String::new(), String::from)
            );
        } else {
            out += &rest[at..at + len + 2];
        }
        rest = &rest[at + len + 2..];
    }
    out + rest
}

/// Where a reply's opening begins in a prompt: at the first think tag of what the opened turn adds to the closed
/// one. A template whose two renderings do not share their start gives the whole text as the base.
fn split(full: String, closed: &str) -> Rendered {
    let added = if full.starts_with(closed) { closed.len() } else { full.len() };
    let at = ["<think>", "</think>"].iter().filter_map(|tag| full[added..].find(tag)).min();
    match at {
        Some(at) => {
            let opener = full[added + at..].to_string();
            // open when its last think tag is the opening one
            let thinks = opener.rfind("<think>").is_some_and(|o| opener.rfind("</think>").is_none_or(|c| c < o));
            Rendered { base: full[..added + at].to_string(), opener, thinks }
        }
        None => Rendered { base: full, opener: String::new(), thinks: false },
    }
}

/// A message as the templates expect one: a call's arguments as a map (OpenAI sends them as JSON text), and content
/// given in parts as its text (a picture part as the family's own marker, which the server fills in).
fn message(m: &Value) -> Value {
    let mut m = m.clone();
    // (get_mut throughout: indexing a value to change it adds the key where there is none, and panics on a message
    // that is no object)
    if m["content"].is_array() {
        let text = Value::String(super::format::text_of_pics(&m));
        if let Some(c) = m.get_mut("content") {
            *c = text;
        }
    }
    if let Some(calls) = m.get_mut("tool_calls").and_then(Value::as_array_mut) {
        for c in calls {
            if let Some(text) = c["function"]["arguments"].as_str() {
                let args: Value = serde_json::from_str(text).unwrap_or_else(|_| json!({}));
                c["function"]["arguments"] = args;
            }
        }
    }
    m
}

/// `tojson` as transformers has it: Python's json.dumps with non-ASCII text left as it is, and `indent` when asked.
fn tojson(value: V, kwargs: Kwargs) -> Result<V, Error> {
    let indent: Option<usize> = kwargs.get("indent")?;
    // (transformers' own filter takes these two as well; they change nothing here)
    let _: Option<bool> = kwargs.get("ensure_ascii")?;
    let _: Option<bool> = kwargs.get("sort_keys")?;
    kwargs.assert_all_used()?;
    let json =
        serde_json::to_value(&value).map_err(|e| Error::new(ErrorKind::InvalidOperation, format!("tojson: {e}")))?;
    Ok(V::from_safe_string(match indent {
        Some(n) => pretty(&json, n, 0),
        None => super::format::tojson(&json),
    }))
}

/// A value as Python's json.dumps writes it with an indent of n.
fn pretty(v: &Value, n: usize, depth: usize) -> String {
    let pad = |d: usize| " ".repeat(n * d);
    match v {
        Value::Object(m) if !m.is_empty() => {
            let rows: Vec<String> = m
                .iter()
                .map(|(k, x)| format!("{}{}: {}", pad(depth + 1), Value::String(k.clone()), pretty(x, n, depth + 1)))
                .collect();
            format!("{{\n{}\n{}}}", rows.join(",\n"), pad(depth))
        }
        Value::Array(a) if !a.is_empty() => {
            let rows: Vec<String> =
                a.iter().map(|x| format!("{}{}", pad(depth + 1), pretty(x, n, depth + 1))).collect();
            format!("[\n{}\n{}]", rows.join(",\n"), pad(depth))
        }
        _ => super::format::tojson(v),
    }
}

/// Seconds since 1970, UTC.
fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// The time `secs` (UTC) in a strftime format: %Y %m %d %H %M %S %y %j, the English names %b %B %a %A, and %%.
/// Anything else is an error, so a template does not get a date it did not ask for.
fn strftime(format: &str, secs: u64) -> Result<String, Error> {
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    const DAYS: [&str; 7] = ["Thursday", "Friday", "Saturday", "Sunday", "Monday", "Tuesday", "Wednesday"];
    let days = secs / 86_400;
    // the civil date of a day count (Howard Hinnant's days_from_civil, turned round)
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (day, month) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    let year = yoe + era * 400 + i64::from(month <= 2);
    let leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
    let before: i64 = [31, 28 + i64::from(leap), 31, 30, 31, 30, 31, 31, 30, 31, 30][..month as usize - 1].iter().sum();
    let (h, mi, s) = (secs % 86_400 / 3_600, secs % 3_600 / 60, secs % 60);
    let mut out = String::new();
    let mut it = format.chars();
    while let Some(c) = it.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match it.next() {
            Some('Y') => out += &year.to_string(),
            Some('y') => out += &format!("{:02}", year % 100),
            Some('m') => out += &format!("{month:02}"),
            Some('d') => out += &format!("{day:02}"),
            Some('j') => out += &format!("{:03}", before + day),
            Some('H') => out += &format!("{h:02}"),
            Some('M') => out += &format!("{mi:02}"),
            Some('S') => out += &format!("{s:02}"),
            Some('B') => out += MONTHS[month as usize - 1],
            Some('b') => out += &MONTHS[month as usize - 1][..3],
            Some('A') => out += DAYS[(days % 7) as usize],
            Some('a') => out += &DAYS[(days % 7) as usize][..3],
            Some('%') => out.push('%'),
            other => {
                let what = other.map_or("a lone %".to_string(), |c| format!("%{c}"));
                return Err(Error::new(ErrorKind::InvalidOperation, format!("strftime_now: {what} is not read here")));
            }
        }
    }
    Ok(out)
}

/// The template `TORC_CHAT_TEMPLATE` names, read once: None when the switch is not set, Err with why the file could
/// not be read or is not a template.
pub fn own() -> Option<&'static Result<Template, String>> {
    static OWN: OnceLock<Option<Result<Template, String>>> = OnceLock::new();
    OWN.get_or_init(|| {
        let path = crate::switches::get("TORC_CHAT_TEMPLATE").filter(|p| !p.trim().is_empty())?;
        Some(
            std::fs::read_to_string(&path).map_err(|e| format!("cannot read {path}: {e}")).and_then(|text| {
                Template::new(&text, &path).map_err(|e| format!("{path} is not a chat template: {e}"))
            }),
        )
    })
    .as_ref()
}

#[cfg(test)]
mod tests {
    use super::{Rendered, Template, strftime};
    use crate::chat::format::fixtures;
    use serde_json::json;

    /// ChatML with a think block opened or closed by enable_thinking, written the way the makers write theirs.
    const CHATML: &str = "\
{%- if tools %}
    {{- '<|im_start|>system\\n# Tools\\n' }}
    {%- for tool in tools %}
        {{- tool | tojson }}{{ '\\n' }}
    {%- endfor %}
    {{- '<|im_end|>\\n' }}
{%- endif %}
{%- for message in messages %}
    {%- if message.role == 'assistant' and message.tool_calls %}
        {{- '<|im_start|>assistant\\n' }}
        {%- for call in message.tool_calls %}
            {{- call.function.name }}:{% for k, v in call.function.arguments.items() %}{{ k }}={{ v }}{% endfor %}
        {%- endfor %}
        {{- '<|im_end|>\\n' }}
    {%- else %}
        {{- '<|im_start|>' + message.role + '\\n' + message.content.strip() + '<|im_end|>\\n' }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\\n' }}
    {%- if enable_thinking %}{{ '<think>\\n' }}{% else %}{{ '<think>\\n\\n</think>\\n\\n' }}{% endif %}
{%- endif %}";

    fn render(t: &Template, tools: bool, think: bool) -> Rendered {
        let tools = if tools { fixtures::tools() } else { Vec::new() };
        t.render(&fixtures::chat(), &tools, think, None, ("", "")).unwrap()
    }

    #[test]
    fn a_template_writes_the_prompt_and_its_opener() {
        let t = Template::new(CHATML, "test").unwrap();
        let r = render(&t, true, true);
        let tool = "{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get the \
                    weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \
                    \"string\"}}, \"required\": [\"city\"]}}}";
        let want = format!(
            "<|im_start|>system\n# Tools\n{tool}\n<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n\
             <|im_start|>user\nWhat is the weather in Paris?<|im_end|>\n<|im_start|>assistant\nget_weather:city=Paris\
             <|im_end|>\n<|im_start|>tool\n17C, light rain<|im_end|>\n<|im_start|>assistant\nIt is 17C with light \
             rain.<|im_end|>\n<|im_start|>user\nThanks<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(r, Rendered { base: want.clone(), opener: "<think>\n".into(), thinks: true });
        // thinking off: the block is opened and closed by the template, and the reply does not start as reasoning
        let r = render(&t, true, false);
        assert_eq!(r, Rendered { base: want, opener: "<think>\n\n</think>\n\n".into(), thinks: false });
        // without tools none are defined, and the tools block is not written
        assert!(render(&t, false, true).base.starts_with("<|im_start|>system\nBe brief."));
    }

    #[test]
    fn a_template_that_opens_no_think_block_gives_no_opener() {
        let t = Template::new("{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}>", "test").unwrap();
        let r = t.render(&fixtures::plain(), &[], true, None, ("", "")).unwrap();
        assert_eq!((r.opener.as_str(), r.thinks), ("", false));
        assert!(r.base.ends_with("[user]Thanks>"), "{}", r.base);
    }

    /// A message reaches the template with the keys it came with: one without calls has no `tool_calls`, and a
    /// message that is no object is passed on as it is instead of stopping the server.
    #[test]
    fn a_message_keeps_its_own_keys() {
        let source = "{% for m in messages %}{{ 'calls' if 'tool_calls' in m else 'none' }};{% endfor %}";
        let t = Template::new(source, "test").unwrap();
        let msgs = [
            serde_json::json!({"role": "user", "content": "Hi"}),
            serde_json::json!({"role": "user", "content": [{"type": "text", "text": "Hi"}]}),
            serde_json::json!({"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "function": {"name": "f", "arguments": "{\"a\": 1}"}}]}),
        ];
        assert_eq!(t.render(&msgs, &[], true, None, ("", "")).unwrap().base, "none;none;calls;");
        assert_eq!(super::message(&serde_json::json!("hi")), serde_json::json!("hi"));
    }

    #[test]
    fn what_the_makers_templates_call_is_there() {
        let source = "{{ bos_token }}{{ messages[0].content.split(' ')[0].upper() }}|{{ reasoning_effort }}|\
                      {{ {'a': 'é<', 'b': [1, 2]} | tojson }}|{{ {'a': 1} | tojson(indent=2) }}|\
                      {% if messages[0].content is string %}text{% endif %}|{{ messages | length }}";
        let t = Template::new(source, "test").unwrap();
        let r = t.render(&fixtures::plain(), &[], false, Some("low"), ("<s>", "</s>")).unwrap();
        assert_eq!(r.base, "<s>BE|low|{\"a\": \"é<\", \"b\": [1, 2]}|{\n  \"a\": 1\n}|text|4");
        // a picture part reaches the template as the family's marker in the text
        let pic = json!({"role": "user", "content": [{"type": "text", "text": "look "},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}]});
        let t = Template::new("{{ messages[0].content }}", "test").unwrap();
        let r = t.render(&[pic], &[], false, None, ("", "")).unwrap();
        assert_eq!(r.base, format!("look {}", crate::chat::format::VISION_MARK));
    }

    #[test]
    fn a_templates_own_error_and_a_broken_template_are_said() {
        let t = Template::new("{{ raise_exception('only user turns') }}", "test").unwrap();
        let e = t.render(&fixtures::plain(), &[], false, None, ("", "")).unwrap_err();
        assert!(e.contains("only user turns"), "{e}");
        assert!(Template::new("{% for m in messages %}", "test").is_err());
    }

    /// transformers' generation tags write nothing, and what they trim is still trimmed.
    #[test]
    fn generation_tags_are_passed_over() {
        let plain = "a\n{%- if true %}\nb\n{% endif -%}\n c";
        let tagged = "a\n{%- generation %}\nb\n{% endgeneration -%}\n c";
        let render = |s: &str| Template::new(s, "test").unwrap().render(&[], &[], false, None, ("", "")).unwrap().base;
        assert_eq!(render(tagged), render(plain));
        assert_eq!(render(tagged), "ab\nc");
        // a tag that only looks like one is the parser's to refuse
        assert!(Template::new("{% generations %}", "test").is_err());
    }

    #[test]
    fn dates_are_written_in_the_formats_templates_ask_for() {
        // 27 December 2026 20:30:05 UTC, a Sunday
        let t = 1_798_403_405;
        assert_eq!(strftime("%d %b %Y", t).unwrap(), "27 Dec 2026");
        assert_eq!(strftime("%Y-%m-%d %H:%M:%S", t).unwrap(), "2026-12-27 20:30:05");
        assert_eq!(strftime("%A, %B %d (%j) 100%%", t).unwrap(), "Sunday, December 27 (361) 100%");
        assert_eq!(strftime("%Y-%m-%d", 951_782_400).unwrap(), "2000-02-29");
        assert!(strftime("%Z", t).is_err());
    }
}
