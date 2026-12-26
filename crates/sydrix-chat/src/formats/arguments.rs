//! Typing the arguments of tool calls whose values are written as bare text (`<arg_value>42
//! </arg_value>`): whether `42` is a number or a string can only be told from the tool's schema.
//!
//! Some templates write a scalar with Python's `str`, so a boolean is `True` and null is `None`
//! ([`ToolSchemas::argument_from_python`]).

use serde_json::Value;
use sydrix_guide::{Grammar, Id};

/// The parameter schemas of the request's tools.
#[derive(Debug, Clone, Default)]
pub struct ToolSchemas {
    /// Tool name and its `parameters` object.
    tools: Vec<(String, Value)>,
}

impl ToolSchemas {
    /// From the OpenAI `tools` array (`{"type": "function", "function": {name, parameters}}`;
    /// a bare `{name, parameters}` is read too).
    pub fn from_value(tools: &minijinja::Value) -> Self {
        let Ok(Value::Array(list)) = serde_json::to_value(tools) else {
            return Self::default();
        };
        let tools = list
            .into_iter()
            .filter_map(|tool| {
                let function = tool.get("function").unwrap_or(&tool);
                let name = function.get("name")?.as_str()?.to_string();
                let parameters = function.get("parameters").cloned().unwrap_or(Value::Null);
                Some((name, parameters))
            })
            .collect();
        Self { tools }
    }

    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    /// Every tool's name and the schema of its parameters.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Value)> {
        self.tools
            .iter()
            .map(|(name, value)| (name.as_str(), value))
    }

    fn parameter(&self, tool: &str, parameter: &str) -> Option<&Value> {
        let (_, parameters) = self.tools.iter().find(|(name, _)| name == tool)?;
        parameters.get("properties")?.get(parameter)
    }

    /// Whether `tool`'s `parameter` is a string whatever its text is, so that the start of the text
    /// is the start of the value.
    pub fn is_text(&self, tool: &str, parameter: &str) -> bool {
        let mut allowed = Allowed::default();
        if let Some(schema) = self.parameter(tool, parameter) {
            allowed.collect(schema);
        }
        allowed.values.is_empty()
            && !allowed.types.is_empty()
            && allowed.types.iter().all(|t| t == "string")
    }

    /// The value of `tool`'s `parameter` as JSON text, typed by the schema (see [`typed`]).
    pub fn argument(&self, tool: &str, parameter: &str, text: &str) -> String {
        typed(text, self.parameter(tool, parameter), false)
    }

    /// As [`Self::argument`] for text that a template wrote with Python's `str`: `True`, `False`
    /// and `None` are the JSON `true`, `false` and `null` where the schema allows that type. A
    /// parameter without a schema keeps them as strings: there is no telling.
    pub fn argument_from_python(&self, tool: &str, parameter: &str, text: &str) -> String {
        typed(text, self.parameter(tool, parameter), true)
    }
}

/// Types, `enum` and `const` values that a schema allows, looking into `anyOf` / `oneOf`.
#[derive(Default)]
struct Allowed {
    types: Vec<String>,
    values: Vec<Value>,
}

impl Allowed {
    fn collect(&mut self, schema: &Value) {
        match schema.get("type") {
            Some(Value::String(t)) => self.types.push(t.clone()),
            Some(Value::Array(ts)) => {
                self.types
                    .extend(ts.iter().filter_map(Value::as_str).map(str::to_string));
            }
            _ => {}
        }
        if let Some(Value::Array(values)) = schema.get("enum") {
            self.values.extend(values.iter().cloned());
        }
        if let Some(value) = schema.get("const") {
            self.values.push(value.clone());
        }
        for key in ["anyOf", "oneOf"] {
            if let Some(Value::Array(branches)) = schema.get(key) {
                branches.iter().for_each(|b| self.collect(b));
            }
        }
    }

    fn allows_type(&self, value: &Value) -> bool {
        self.types.iter().any(|t| match (t.as_str(), value) {
            ("null", Value::Null)
            | ("boolean", Value::Bool(_))
            | ("number", Value::Number(_))
            | ("string", Value::String(_))
            | ("array", Value::Array(_))
            | ("object", Value::Object(_)) => true,
            ("integer", Value::Number(n)) => {
                n.is_i64() || n.is_u64() || n.as_f64().is_some_and(|f| f.fract() == 0.0)
            }
            _ => false,
        })
    }

    fn allows_string(&self) -> bool {
        self.types.iter().any(|t| t == "string")
    }
}

/// `text` as JSON text of a value of the parameter's `schema`:
///
/// - the text is a string if the schema allows one and the text is not valid JSON of another
///   allowed type (or an `enum` / `const` value), and it is then kept as written, unquoted and
///   unescaped, as the chat template writes strings;
/// - else valid JSON is that value (kept as the model wrote it) and anything else a string;
/// - no usable schema: valid JSON that is not a string is that value, else a string.
///
/// `python`: the Python spelling of a literal counts as the JSON value, if the schema allows it.
fn typed(text: &str, schema: Option<&Value>, python: bool) -> String {
    let mut allowed = Allowed::default();
    if let Some(schema) = schema {
        allowed.collect(schema);
    }
    if python {
        let literal = match text.trim() {
            "True" => Some("true"),
            "False" => Some("false"),
            "None" => Some("null"),
            _ => None,
        };
        let json = literal.and_then(|l| Some((l, serde_json::from_str::<Value>(l).ok()?)));
        if let Some((literal, json)) = json
            && (allowed.allows_type(&json) || allowed.values.contains(&json))
        {
            return literal.to_string();
        }
    }
    let string = || Value::String(text.to_string()).to_string();
    let json = serde_json::from_str::<Value>(text).ok();
    let value = || text.trim().to_string();
    if let Some(json) = &json
        && allowed.values.contains(json)
        && !json.is_string()
    {
        return value();
    }
    if allowed.values.contains(&Value::String(text.to_string())) {
        return string();
    }
    match json {
        Some(json) if allowed.types.is_empty() => {
            if json.is_string() {
                string()
            } else {
                value()
            }
        }
        Some(json) if allowed.allows_type(&json) && !json.is_string() => value(),
        Some(_) if allowed.allows_string() => string(),
        Some(_) => value(),
        None => string(),
    }
}

/// How a family writes a value as bare text.
#[derive(Debug, Clone, Copy)]
pub(super) struct Bare {
    /// What stands between the value and the text around it.
    pub frame: &'static str,
    /// What follows the value.
    pub end: &'static str,
    /// Literals are spelled as in Python (they may be as in JSON all the same).
    pub python: bool,
}

/// `true`, `false` and `null` as Python writes them.
fn in_python(value: &Value) -> Option<&'static str> {
    match value {
        Value::Bool(true) => Some("True"),
        Value::Bool(false) => Some("False"),
        Value::Null => Some("None"),
        _ => None,
    }
}

/// What [`typed`] reads as a value of the parameter's `schema`, up to the end of it: bare text
/// where a string is allowed, else JSON. References are looked up in `root`.
pub(super) fn bare(grammar: &mut Grammar, schema: &Value, root: &Value, style: &Bare) -> Id {
    let Bare { frame, end, python } = *style;
    let only = match (schema.get("enum"), schema.get("const")) {
        (Some(Value::Array(values)), _) => values.as_slice(),
        (_, Some(value)) => std::slice::from_ref(value),
        _ => &[],
    };
    if !only.is_empty() && !only.iter().any(|v| v.is_array() || v.is_object()) {
        let mut options: Vec<Id> = Vec::new();
        for value in only {
            let text = match value {
                Value::String(text) => text.clone(),
                other => other.to_string(),
            };
            let python = in_python(value).filter(|_| python).map(str::to_string);
            for text in [Some(text), python].into_iter().flatten() {
                options.push(grammar.literal(&format!("{frame}{text}{frame}{end}")));
            }
        }
        return grammar.choice(&options);
    }
    let mut allowed = Allowed::default();
    allowed.collect(schema);
    // `typed` does not follow references, and takes what it cannot tell for a string.
    let unknown = allowed.types.is_empty() || schema.to_string().contains("\"$ref\"");
    if unknown || allowed.allows_string() {
        return grammar.text_until(end);
    }
    let mut values = vec![grammar.json(schema, root)];
    if python {
        for value in [Value::Bool(true), Value::Bool(false), Value::Null] {
            if let Some(text) = in_python(&value).filter(|_| allowed.allows_type(&value)) {
                values.push(grammar.literal(text));
            }
        }
    }
    let (space, value, end) = (
        grammar.space(),
        grammar.choice(&values),
        grammar.literal(end),
    );
    grammar.seq(&[space, value, space, end])
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn typed_by(text: &str, schema: Value) -> String {
        typed(text, Some(&schema), false)
    }

    #[test]
    fn strings_stay_as_written() {
        let s = json!({"type": "string"});
        assert_eq!(typed_by("42", s.clone()), r#""42""#);
        assert_eq!(typed_by("true", s.clone()), r#""true""#);
        assert_eq!(typed_by("null", s.clone()), r#""null""#);
        assert_eq!(typed_by(r#""q""#, s.clone()), r#""\"q\"""#);
        assert_eq!(typed_by("  a\n  b ", s.clone()), r#""  a\n  b ""#);
        assert_eq!(typed_by("", s), r#""""#);
    }

    #[test]
    fn other_declared_types_are_json_when_they_parse() {
        assert_eq!(typed_by("42", json!({"type": "integer"})), "42");
        assert_eq!(typed_by(" 2.5\n", json!({"type": "number"})), "2.5");
        assert_eq!(typed_by("true", json!({"type": "boolean"})), "true");
        assert_eq!(
            typed_by(r#"["a", 1]"#, json!({"type": "array"})),
            r#"["a", 1]"#
        );
        assert_eq!(
            typed_by(r#"{"b": 1, "a": 2}"#, json!({"type": "object"})),
            r#"{"b": 1, "a": 2}"#
        );
        // Broken JSON, or a value of another type: the client checks.
        assert_eq!(typed_by("[1,", json!({"type": "array"})), r#""[1,""#);
        assert_eq!(typed_by("many", json!({"type": "integer"})), r#""many""#);
        assert_eq!(typed_by("2.5", json!({"type": "integer"})), "2.5");
    }

    #[test]
    fn unions_enums_and_consts() {
        let s_or_i = json!({"type": ["string", "integer"]});
        assert_eq!(typed_by("7", s_or_i.clone()), "7");
        assert_eq!(typed_by("seven", s_or_i.clone()), r#""seven""#);
        assert_eq!(typed_by("7.5", s_or_i), r#""7.5""#);
        let any = json!({"anyOf": [{"type": "null"}, {"type": "string"}]});
        assert_eq!(typed_by("null", any.clone()), "null");
        assert_eq!(typed_by("nil", any), r#""nil""#);
        let one = json!({"oneOf": [{"type": "boolean"}, {"type": "array"}]});
        assert_eq!(typed_by("false", one.clone()), "false");
        assert_eq!(typed_by("[1]", one), "[1]");
        // A string enum whose members look like numbers stays strings.
        let e = json!({"type": "string", "enum": ["1", "2"]});
        assert_eq!(typed_by("1", e), r#""1""#);
        let e = json!({"enum": [1, "x", null]});
        assert_eq!(typed_by("1", e.clone()), "1");
        assert_eq!(typed_by("x", e.clone()), r#""x""#);
        assert_eq!(typed_by("null", e), "null");
        assert_eq!(typed_by("5", json!({"const": 5})), "5");
        assert_eq!(typed_by("a", json!({"const": "a"})), r#""a""#);
    }

    #[test]
    fn without_a_schema_json_that_is_not_a_string_wins() {
        assert_eq!(typed("42", None, false), "42");
        assert_eq!(typed("[1]", None, false), "[1]");
        assert_eq!(typed("null", None, false), "null");
        assert_eq!(typed("hello", None, false), r#""hello""#);
        assert_eq!(typed(r#""q""#, None, false), r#""\"q\"""#);
        assert_eq!(typed("{}", Some(&json!({"description": "x"})), false), "{}");
        assert_eq!(typed("1", Some(&json!(true)), false), "1");
    }

    #[test]
    fn python_literals_need_a_schema_that_allows_them() {
        let by = |text: &str, schema: Value| typed(text, Some(&schema), true);
        assert_eq!(by("True", json!({"type": "boolean"})), "true");
        assert_eq!(by("False\n", json!({"type": ["boolean", "null"]})), "false");
        assert_eq!(by("None", json!({"type": ["boolean", "null"]})), "null");
        assert_eq!(
            by(
                "None",
                json!({"anyOf": [{"type": "null"}, {"type": "string"}]})
            ),
            "null"
        );
        assert_eq!(by("True", json!({"enum": [true, "x"]})), "true");
        // Strings stay strings, and so does anything the schema does not allow.
        assert_eq!(by("True", json!({"type": "string"})), r#""True""#);
        assert_eq!(by("None", json!({"type": "boolean"})), r#""None""#);
        assert_eq!(by("True", json!({"type": "integer"})), r#""True""#);
        assert_eq!(typed("True", None, true), r#""True""#);
        assert_eq!(
            typed("None", Some(&json!({"description": "x"})), true),
            r#""None""#
        );
        // The same text read as JSON is a string.
        assert_eq!(
            typed("True", Some(&json!({"type": "boolean"})), false),
            r#""True""#
        );
        // What JSON already says is unchanged.
        assert_eq!(by("true", json!({"type": "boolean"})), "true");
        assert_eq!(by("7", json!({"type": "integer"})), "7");
    }

    #[test]
    fn schemas_are_found_by_tool_and_parameter() {
        let tools = crate::template::json_to_value(
            r#"[{"type": "function", "function": {"name": "f", "parameters":
                {"type": "object", "properties": {"n": {"type": "string"}}}}},
                {"name": "g", "parameters": {"properties": {"n": {"type": "integer"}}}}]"#,
        );
        let schemas = tools
            .map(|t| ToolSchemas::from_value(&t))
            .unwrap_or_default();
        assert_eq!(schemas.argument("f", "n", "1"), r#""1""#);
        assert_eq!(schemas.argument("g", "n", "1"), "1");
        // Unknown tool or parameter: no schema.
        assert_eq!(schemas.argument("f", "m", "1"), "1");
        assert_eq!(schemas.argument("h", "n", "1"), "1");
        assert_eq!(ToolSchemas::default().argument("f", "n", "x"), r#""x""#);
    }
}
