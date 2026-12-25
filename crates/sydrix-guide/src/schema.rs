//! JSON after a JSON Schema.
//!
//! What decides about the shape of a value is held to: types, members and which of them are
//! required, items, `enum` and `const`, alternatives, references. What only narrows a value down
//! (`pattern`, `minimum`, `maxLength` …) is not: whoever reads the value checks that. A schema
//! that cannot be read allows any value.

use std::collections::HashMap;

use serde_json::Value;

use crate::grammar::{Grammar, Id, Members, Node};

impl Grammar {
    /// A JSON value that fits `schema`, in which references are looked up in `root`.
    ///
    /// Members that an object's schema does not name are only allowed if it says so
    /// (`additionalProperties`), or if it names none at all. JSON Schema allows them unless it is
    /// told otherwise, but a tool has no use for them.
    pub fn json(&mut self, schema: &Value, root: &Value) -> Id {
        let mut compiler = Compiler {
            grammar: self,
            root,
            references: HashMap::new(),
        };
        compiler.value(schema)
    }

    /// Any JSON value.
    pub fn any_json(&mut self) -> Id {
        if let Some(id) = self.any {
            return id;
        }
        // Its parts hold it again, so its place is taken before they are there.
        self.nodes.push(Node::Choice(Box::default()));
        let any = (self.nodes.len() - 1) as Id;
        self.any = Some(any);
        let string = self.json_string();
        let number = self.add(Node::Number { fraction: true });
        let words = ["true", "false", "null"].map(|word| self.literal(word));
        let array = self.json_array(any, false);
        let object = self.json_object(Vec::new(), Some(any));
        let mut options = vec![string, number, array, object];
        options.extend(words);
        self.nodes[any as usize] = Node::Choice(options.into());
        any
    }

    fn json_string(&mut self) -> Id {
        let quote = self.literal("\"");
        let rest = self.add(Node::Str);
        self.seq(&[quote, rest])
    }

    fn json_array(&mut self, item: Id, nonempty: bool) -> Id {
        let (open, comma, end) = (self.literal("["), self.literal(","), self.literal("]"));
        let space = self.space();
        let item = self.seq(&[item, space]);
        let between = self.seq(&[comma, space]);
        let items = self.members(Members {
            members: Vec::new(),
            extra: Some(item),
            between: Some(between),
            end,
            nonempty,
        });
        self.seq(&[open, space, items])
    }

    /// `extra`: the value of members with any other name.
    fn json_object(&mut self, members: Vec<(String, Id, bool)>, extra: Option<Id>) -> Id {
        let (open, comma, end) = (self.literal("{"), self.literal(","), self.literal("}"));
        let space = self.space();
        let between = self.seq(&[comma, space]);
        let members = members
            .into_iter()
            .map(|(name, value, required)| {
                let name = self.literal(&Value::String(name).to_string());
                (self.json_member(name, value), required)
            })
            .collect();
        let extra = extra.map(|value| {
            let name = self.json_string();
            self.json_member(name, value)
        });
        let members = self.members(Members {
            members,
            extra,
            between: Some(between),
            end,
            nonempty: false,
        });
        self.seq(&[open, space, members])
    }

    fn json_member(&mut self, name: Id, value: Id) -> Id {
        let (colon, space) = (self.literal(":"), self.space());
        self.seq(&[name, space, colon, space, value, space])
    }
}

struct Compiler<'a> {
    grammar: &'a mut Grammar,
    root: &'a Value,
    /// `$ref` and what it stands for.
    references: HashMap<String, Id>,
}

impl Compiler<'_> {
    fn value(&mut self, schema: &Value) -> Id {
        if let Some(Value::String(to)) = schema.get("$ref") {
            return self.reference(to);
        }
        if let Some(value) = schema.get("const") {
            return self.one_of(std::slice::from_ref(value));
        }
        if let Some(Value::Array(values)) = schema.get("enum") {
            return self.one_of(values);
        }
        // With a type of their own beside them, alternatives only add conditions to it.
        let shaped = schema.get("type").is_some() || schema.get("properties").is_some();
        for key in ["anyOf", "oneOf", "allOf"] {
            if let Some(Value::Array(branches)) = schema.get(key)
                && !shaped
            {
                return match branches.as_slice() {
                    [one] => self.value(one),
                    // A value that fits several schemas at once.
                    _ if key == "allOf" => self.grammar.any_json(),
                    [] => self.grammar.any_json(),
                    _ => {
                        let options: Vec<Id> = branches.iter().map(|b| self.value(b)).collect();
                        self.grammar.choice(&options)
                    }
                };
            }
        }
        let mut options = match schema.get("type") {
            Some(Value::String(name)) => vec![self.of_type(name, schema)],
            Some(Value::Array(names)) if !names.is_empty() => names
                .iter()
                .map(|name| self.of_type(name.as_str().unwrap_or_default(), schema))
                .collect(),
            _ if schema.get("properties").is_some() => vec![self.object(schema)],
            _ if schema.get("items").is_some() => vec![self.array(schema)],
            _ => return self.grammar.any_json(),
        };
        if schema.get("nullable") == Some(&Value::Bool(true)) {
            options.push(self.grammar.literal("null"));
        }
        self.grammar.choice(&options)
    }

    fn reference(&mut self, to: &str) -> Id {
        if let Some(&id) = self.references.get(to) {
            return id;
        }
        let root = self.root;
        let Some(schema) = to.strip_prefix('#').and_then(|path| root.pointer(path)) else {
            return self.grammar.any_json();
        };
        // What it stands for may refer to it again.
        self.grammar.nodes.push(Node::Choice(Box::default()));
        let id = (self.grammar.nodes.len() - 1) as Id;
        self.references.insert(to.to_owned(), id);
        let value = self.value(schema);
        self.grammar.nodes[id as usize] = Node::Choice([value].into());
        id
    }

    fn one_of(&mut self, values: &[Value]) -> Id {
        let written = |value: &Value| !value.is_array() && !value.is_object();
        if values.is_empty() || !values.iter().all(written) {
            return self.grammar.any_json();
        }
        let options: Vec<Id> = (values.iter())
            .map(|value| self.grammar.literal(&value.to_string()))
            .collect();
        self.grammar.choice(&options)
    }

    fn of_type(&mut self, name: &str, schema: &Value) -> Id {
        match name {
            "string" => self.grammar.json_string(),
            "number" => self.grammar.add(Node::Number { fraction: true }),
            "integer" => self.grammar.add(Node::Number { fraction: false }),
            "boolean" => {
                let words = ["true", "false"].map(|word| self.grammar.literal(word));
                self.grammar.choice(&words)
            }
            "null" => self.grammar.literal("null"),
            "array" => self.array(schema),
            "object" => self.object(schema),
            _ => self.grammar.any_json(),
        }
    }

    fn array(&mut self, schema: &Value) -> Id {
        let item = match schema.get("items") {
            Some(items) if schema.get("prefixItems").is_none() => self.value(items),
            _ => self.grammar.any_json(),
        };
        let nonempty = schema.get("minItems").and_then(Value::as_u64) >= Some(1);
        self.grammar.json_array(item, nonempty)
    }

    fn object(&mut self, schema: &Value) -> Id {
        let required = |name: &str| {
            matches!(schema.get("required"), Some(Value::Array(names))
                if names.iter().any(|n| n.as_str() == Some(name)))
        };
        let mut members = Vec::new();
        if let Some(Value::Object(properties)) = schema.get("properties") {
            for (name, property) in properties {
                members.push((name.clone(), self.value(property), required(name)));
            }
        }
        let extra = match schema.get("additionalProperties") {
            Some(Value::Bool(false)) => None,
            Some(other @ Value::Object(_)) => Some(self.value(other)),
            Some(Value::Bool(true)) => Some(self.grammar.any_json()),
            _ if members.is_empty() || schema.get("patternProperties").is_some() => {
                Some(self.grammar.any_json())
            }
            _ => None,
        };
        self.grammar.json_object(members, extra)
    }
}
