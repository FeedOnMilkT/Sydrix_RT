//! The model's own Jinja chat template, rendered like transformers' `apply_chat_template`.
//!
//! transformers compiles templates with `trim_blocks`, `lstrip_blocks` and loop controls, exposes
//! Python string / dict methods (`startswith`, `split`, `items` …) and a `tojson` filter that is
//! `json.dumps(x, ensure_ascii=False)`: `", "` / `": "` separators, insertion key order, no HTML
//! escaping. minijinja's pycompat callback covers the methods; `tojson` is reimplemented here so
//! tool schemas render byte-identically (key order is kept: minijinja `preserve_order`).
//! [`python_semantics`] gives the few tests, filters and output formats on which minijinja and
//! Jinja2 still disagree.

use std::cell::Cell;
use std::path::Path;

use minijinja::value::{Kwargs, ValueKind};
use minijinja::{Environment, Error, ErrorKind, Value, context};

use crate::{ChatError, Result};

/// Options a request can set on top of the messages.
#[derive(Debug, Clone, Default)]
pub struct RenderOptions {
    /// OpenAI `tools` array (rendered with `tojson`; build it with [`json_to_value`] to keep the
    /// request's key order).
    pub tools: Option<Value>,
    /// End with the assistant header so the model writes the reply.
    pub add_generation_prompt: bool,
    /// Extra template variables (`chat_template_kwargs`, e.g. `enable_thinking`).
    pub extra: Vec<(String, Value)>,
}

pub struct ChatTemplate {
    env: Environment<'static>,
    bos_token: String,
    eos_token: String,
}

const NAME: &str = "chat";

fn io(path: &Path) -> impl FnOnce(std::io::Error) -> ChatError + '_ {
    move |source| ChatError::Io {
        path: path.to_path_buf(),
        source,
    }
}

/// A special-token entry of tokenizer_config.json: a string or `{"content": ...}`.
fn token_text(v: Option<&serde_json::Value>) -> String {
    match v {
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(serde_json::Value::Object(o)) => o
            .get("content")
            .and_then(|c| c.as_str())
            .unwrap_or_default()
            .to_string(),
        _ => String::new(),
    }
}

impl ChatTemplate {
    /// Reads `chat_template.jinja` when present, otherwise `tokenizer_config.json`'s
    /// `chat_template` (a string, or a list of `{name, template}` where `default` is used).
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let config_path = dir.join("tokenizer_config.json");
        let text = std::fs::read_to_string(&config_path).map_err(io(&config_path))?;
        let config: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| ChatError::Template(format!("{}: {e}", config_path.display())))?;
        let jinja_path = dir.join("chat_template.jinja");
        let source = if jinja_path.is_file() {
            std::fs::read_to_string(&jinja_path).map_err(io(&jinja_path))?
        } else {
            match &config["chat_template"] {
                serde_json::Value::String(s) => s.clone(),
                serde_json::Value::Array(list) => list
                    .iter()
                    .find(|t| t["name"] == "default")
                    .and_then(|t| t["template"].as_str())
                    .ok_or_else(|| ChatError::Template("no 'default' chat template".into()))?
                    .to_string(),
                _ => {
                    return Err(ChatError::Template(format!(
                        "no chat template in {}",
                        dir.display()
                    )));
                }
            }
        };
        Self::new(
            source,
            token_text(config.get("bos_token")),
            token_text(config.get("eos_token")),
        )
    }

    pub fn new(source: String, bos_token: String, eos_token: String) -> Result<Self> {
        let mut env = Environment::new();
        env.set_syntax(
            minijinja::syntax::SyntaxConfig::builder()
                .trim_blocks(true)
                .lstrip_blocks(true)
                .build()
                .map_err(|e| ChatError::Template(e.to_string()))?,
        );
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_filter("tojson", tojson);
        python_semantics(&mut env);
        env.add_function(
            "raise_exception",
            |msg: String| -> std::result::Result<Value, Error> {
                Err(Error::new(ErrorKind::InvalidOperation, msg))
            },
        );
        env.add_template_owned(NAME, source)
            .map_err(|e| ChatError::Template(format!("{e:#}")))?;
        Ok(Self {
            env,
            bos_token,
            eos_token,
        })
    }

    /// `messages`: the OpenAI-style message list (see [`json_to_value`]).
    ///
    /// The arguments of a call that a model wrote badly are text, not an object. Some templates
    /// take that and some fail, which would end the conversation for good, since every later
    /// request holds the same call. For those the text becomes the one argument of the call.
    pub fn render(&self, messages: &Value, options: &RenderOptions) -> Result<String> {
        self.render_as_is(messages, options)
            .or_else(|e| match object_arguments(messages) {
                Some(messages) => self.render_as_is(&messages, options),
                None => Err(e),
            })
    }

    fn render_as_is(&self, messages: &Value, options: &RenderOptions) -> Result<String> {
        let template = self
            .env
            .get_template(NAME)
            .map_err(|e| ChatError::Template(format!("{e:#}")))?;
        let base = context! {
            messages => messages,
            tools => options.tools.clone().unwrap_or(Value::from(())),
            add_generation_prompt => options.add_generation_prompt,
            bos_token => &self.bos_token,
            eos_token => &self.eos_token,
        };
        let extra: std::collections::BTreeMap<String, Value> =
            options.extra.iter().cloned().collect();
        let extra = Value::from(extra);
        template
            .render(context! { ..extra, ..base })
            .map_err(|e| ChatError::Template(format!("{e:#}")))
    }
}

/// What a template sees differently in minijinja than in Jinja2, as far as the templates of models
/// show it:
///
/// - `none is iterable` is false in Python (a template guards `tools | length` with it);
/// - `is sequence` is true for strings and mappings in Python, which have a length and items;
/// - floats print as `repr(float)` does (`1e-07`, not `0.0000001`), by `{{ }}` and by `|string`.
///   A float inside a list or a map still prints minijinja's way; templates write those with
///   `tojson`.
///
/// Not covered: `trim` and `strip` treat the control characters `\x1c` to `\x1f` as text, Python
/// as blanks; `~` joins a float the minijinja way.
fn python_semantics(env: &mut Environment<'static>) {
    env.add_test("iterable", |v: &Value| !v.is_none() && v.try_iter().is_ok());
    env.add_test("sequence", |v: &Value| {
        v.is_undefined()
            || matches!(
                v.kind(),
                ValueKind::Seq | ValueKind::String | ValueKind::Map
            )
    });
    env.add_filter("string", |v: &Value| match python_float_of(v) {
        Some(text) => Value::from(text),
        None if v.kind() == ValueKind::String => v.clone(),
        None => Value::from(v.to_string()),
    });
    env.set_formatter(|out, state, value| match python_float_of(value) {
        Some(text) => out
            .write_str(&text)
            .map_err(|_| Error::from(ErrorKind::WriteFailure)),
        None => minijinja::escape_formatter(out, state, value),
    });
}

/// A float that is no integer, as Python writes it.
fn python_float_of(v: &Value) -> Option<String> {
    if v.kind() != ValueKind::Number || v.is_integer() {
        return None;
    }
    f64::try_from(v.clone()).ok().map(python_float)
}

/// `messages` with an object for the arguments of every tool call, or `None` if nothing changes.
fn object_arguments(messages: &Value) -> Option<Value> {
    let changed = Cell::new(false);
    let object = |arguments: &Value| match arguments.as_str() {
        None => arguments.clone(),
        Some(text) => {
            changed.set(true);
            let named = (!text.trim().is_empty()).then(|| ("arguments", arguments.clone()));
            Value::from_pairs(named)
        }
    };
    let call = |call: &Value| {
        let call = with_item(call, "function", |f| with_item(f, "arguments", object));
        with_item(&call, "arguments", object)
    };
    let out: Vec<Value> = (messages.try_iter().ok()?)
        .map(|message| {
            with_item(&message, "tool_calls", |calls| match calls.try_iter() {
                Ok(calls) => calls.map(|c| call(&c)).collect(),
                Err(_) => calls.clone(),
            })
        })
        .collect();
    changed.get().then(|| Value::from(out))
}

/// A map with `change` applied to the item `key`; anything without such an item stays as it is.
fn with_item(map: &Value, key: &str, change: impl Fn(&Value) -> Value) -> Value {
    let keys = match map.kind() {
        ValueKind::Map => map.try_iter().ok(),
        _ => None,
    };
    let Some(keys) = keys else {
        return map.clone();
    };
    Value::from_pairs(keys.map(|k| {
        let item = map.get_item(&k).unwrap_or_default();
        let item = if k.as_str() == Some(key) {
            change(&item)
        } else {
            item
        };
        (k, item)
    }))
}

/// Converts JSON to a template value keeping object key order (`serde_json::Value` sorts keys;
/// the order of tool schemas is visible in the prompt). Parse request bodies into
/// `serde_json::value::RawValue` or a string to keep it.
pub fn json_to_value(json: &str) -> Result<Value> {
    serde_json::from_str::<Value>(json).map_err(|e| ChatError::Invalid(format!("bad JSON: {e}")))
}

/// Python `json.dumps(value, ensure_ascii=False)` (transformers' `tojson`; `indent` honoured, and
/// `ensure_ascii`, which some templates spell out although `False` is the default).
fn tojson(value: &Value, kwargs: Kwargs) -> std::result::Result<Value, Error> {
    let indent: Option<usize> = kwargs.get("indent")?;
    let ascii: Option<bool> = kwargs.get("ensure_ascii")?;
    kwargs.assert_all_used()?;
    let mut out = String::new();
    write_json(
        value,
        Style {
            indent,
            ascii: ascii.unwrap_or(false),
        },
        0,
        &mut out,
    )?;
    Ok(Value::from_safe_string(out))
}

#[derive(Clone, Copy)]
struct Style {
    indent: Option<usize>,
    /// Escape everything outside ASCII as `\uXXXX`.
    ascii: bool,
}

fn write_json(
    v: &Value,
    style: Style,
    depth: usize,
    out: &mut String,
) -> std::result::Result<(), Error> {
    let indent = style.indent;
    let newline = |out: &mut String, depth: usize| {
        if let Some(n) = indent {
            out.push('\n');
            out.extend(std::iter::repeat_n(' ', n * depth));
        }
    };
    let item_sep = if indent.is_some() { "," } else { ", " };
    match v.kind() {
        ValueKind::Undefined | ValueKind::None => out.push_str("null"),
        ValueKind::Bool => out.push_str(if v.is_true() { "true" } else { "false" }),
        ValueKind::Number => {
            if v.is_integer() {
                out.push_str(&v.to_string());
            } else {
                let f = f64::try_from(v.clone())?;
                out.push_str(&python_float(f));
            }
        }
        ValueKind::String => write_json_str(v.as_str().unwrap_or_default(), style.ascii, out),
        ValueKind::Seq | ValueKind::Iterable => {
            let items: Vec<Value> = v.try_iter()?.collect();
            out.push('[');
            for (k, item) in items.iter().enumerate() {
                if k > 0 {
                    out.push_str(item_sep);
                }
                newline(out, depth + 1);
                write_json(item, style, depth + 1, out)?;
            }
            if !items.is_empty() {
                newline(out, depth);
            }
            out.push(']');
        }
        ValueKind::Map => {
            let keys: Vec<Value> = v.try_iter()?.collect();
            out.push('{');
            for (k, key) in keys.iter().enumerate() {
                if k > 0 {
                    out.push_str(item_sep);
                }
                newline(out, depth + 1);
                write_json_str(&key.to_string(), style.ascii, out);
                out.push_str(": ");
                write_json(&v.get_item(key)?, style, depth + 1, out)?;
            }
            if !keys.is_empty() {
                newline(out, depth);
            }
            out.push('}');
        }
        _ => {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                format!("tojson: cannot serialize {}", v.kind()),
            ));
        }
    }
    Ok(())
}

/// Python's `repr(float)`: shortest round-trip digits, always with a `.` or exponent.
fn python_float(f: f64) -> String {
    if f.is_nan() {
        return "NaN".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "Infinity" } else { "-Infinity" }.into();
    }
    let s = format!("{f:?}"); // Rust Debug is shortest round-trip, e.g. "1.0", "1e-7"
    // Python switches to exponent form at 1e16 and below 1e-4; Rust's Debug at different points.
    let abs = f.abs();
    if abs != 0.0 && !(1e-4..1e16).contains(&abs) {
        let e = format!("{f:e}"); // "1e-7", "1.5e20"
        let (mant, exp) = e.split_once('e').unwrap_or((&e, "0"));
        let exp: i32 = exp.parse().unwrap_or(0);
        let sign = if exp < 0 { '-' } else { '+' };
        return format!("{mant}e{sign}{:02}", exp.abs());
    }
    if s.contains('e') {
        // Rust printed an exponent where Python would not: expand.
        return format!("{f}").trim_end_matches(".0").to_string() + ".0";
    }
    s
}

fn write_json_str(s: &str, ascii: bool, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c if ascii && !c.is_ascii() => {
                // UTF-16, so outside the BMP a surrogate pair, as Python writes it.
                for unit in c.encode_utf16(&mut [0; 2]) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dumps(json: &str) -> Result<String> {
        dumps_with(json, false)
    }

    fn dumps_with(json: &str, ascii: bool) -> Result<String> {
        let v = json_to_value(json)?;
        let style = Style {
            indent: None,
            ascii,
        };
        let mut out = String::new();
        write_json(&v, style, 0, &mut out).map_err(|e| ChatError::Template(e.to_string()))?;
        Ok(out)
    }

    #[test]
    fn tojson_matches_python_json_dumps() -> Result<()> {
        // json.dumps(json.loads(s), ensure_ascii=False)
        assert_eq!(
            dumps(r#"{"b":1,"a":[true,null,"x\"y\n"],"中":"文","f":0.5,"g":2.0,"t":"<>&'"}"#)?,
            r#"{"b": 1, "a": [true, null, "x\"y\n"], "中": "文", "f": 0.5, "g": 2.0, "t": "<>&'"}"#
        );
        assert_eq!(dumps("[]")?, "[]");
        assert_eq!(dumps("{}")?, "{}");
        assert_eq!(dumps(r#""\u0001""#)?, r#""\u0001""#);
        // ensure_ascii=True
        assert_eq!(
            dumps_with(r#"{"中": "é🦀"}"#, true)?,
            r#"{"\u4e2d": "\u00e9\ud83e\udd80"}"#
        );
        assert_eq!(python_float(1e-7), "1e-07");
        assert_eq!(python_float(1.5e20), "1.5e+20");
        assert_eq!(python_float(123.25), "123.25");
        Ok(())
    }

    #[test]
    fn a_badly_written_call_does_not_end_the_conversation() -> Result<()> {
        let render = |source: &str, messages: &str| {
            ChatTemplate::new(source.into(), String::new(), String::new())?
                .render(&json_to_value(messages)?, &RenderOptions::default())
        };
        let each = "{% for m in messages %}{% for c in m.tool_calls %}";
        let end = "{{ c.id }};{% endfor %}{% endfor %}";
        let picky = format!(
            "{each}{{% for k, v in c.function.arguments.items() %}}{{{{ k }}}}={{{{ v }}}},{{% endfor %}}{end}"
        );
        let easy = format!("{each}{{{{ c.function.arguments }}}},{end}");
        let messages = r#"[{"role":"user","content":"x"},{"role":"assistant","tool_calls":[
            {"id":1,"function":{"name":"f","arguments":"<arg_key>a"}},
            {"id":2,"function":{"name":"f","arguments":{"b":2}}},
            {"id":3,"function":{"name":"f","arguments":""}}]}]"#;
        assert_eq!(render(&picky, messages)?, "arguments=<arg_key>a,1;b=2,2;3;");
        assert_eq!(render(&easy, messages)?, "<arg_key>a,1;{'b': 2},2;,3;");
        // What is wrong with the template itself is still said.
        assert!(render("{{ raise_exception('no') }}", messages).is_err());
        assert!(render("{{ raise_exception('no') }}", "[]").is_err());
        Ok(())
    }

    /// The expected texts are what Jinja2 (transformers' environment) prints for the same
    /// templates.
    #[test]
    fn tests_and_floats_are_as_in_jinja2() -> Result<()> {
        let render = |source: &str, messages: &str| {
            ChatTemplate::new(source.into(), String::new(), String::new())?
                .render(&json_to_value(messages)?, &RenderOptions::default())
        };
        // `tools is iterable and tools | length > 0` with no tools.
        let guarded = "{{ none is iterable and none | length > 0 }}|{{ [] is iterable }}|{{ 'a' is iterable }}";
        assert_eq!(render(guarded, "[]")?, "False|True|True");
        let sequences = "{{ 'a' is sequence }}|{{ {'k': 1} is sequence }}|{{ [1] is sequence }}|{{ 1 is sequence }}|{{ none is sequence }}";
        assert_eq!(render(sequences, "[]")?, "True|True|True|False|False");
        let floats = "{% for f in messages %}{{ f|string }}={{ f }};{% endfor %}";
        assert_eq!(
            render(
                floats,
                "[1e-7, 1e16, 2.5, 100.0, -0.5, 3, 0.0001, 12345678.5]"
            )?,
            "1e-07=1e-07;1e+16=1e+16;2.5=2.5;100.0=100.0;-0.5=-0.5;3=3;0.0001=0.0001;12345678.5=12345678.5;"
        );
        let others = "{{ true|string }}|{{ none|string }}|{{ 'x'|string }}|{{ [1, 'a']|string }}";
        assert_eq!(render(others, "[]")?, "True|None|x|[1, 'a']");
        Ok(())
    }

    #[test]
    fn python_string_methods_and_namespace() -> Result<()> {
        let t = ChatTemplate::new(
            "{{ [1, 'é'] | tojson(ensure_ascii=False) }}{%- set ns = namespace(n=0) %}{% for m in messages[::-1] %}{% if m.content.startswith('a') %}{% set ns.n = ns.n + 1 %}{% endif %}{% endfor %}{{ ns.n }}|{{ 'x</think>\\ny'.split('</think>')[-1].lstrip('\\n') }}|{{ '\\nz\\n'.strip('\\n') }}".into(),
            String::new(),
            String::new(),
        )?;
        let messages = json_to_value(r#"[{"content":"ab"},{"content":"b"},{"content":"ac"}]"#)?;
        assert_eq!(
            t.render(&messages, &RenderOptions::default())?,
            "[1, \"é\"]2|y|z"
        );
        Ok(())
    }
}
