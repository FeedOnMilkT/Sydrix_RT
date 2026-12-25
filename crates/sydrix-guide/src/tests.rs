use serde_json::{Value, json};

use crate::{Grammar, Matcher, Members, Step, Tag, Vocabulary};

/// A grammar for a JSON value of this schema, and nothing after it.
fn json_grammar(schema: &Value) -> Grammar {
    let mut g = Grammar::new();
    let value = g.json(schema, schema);
    let end = g.literal(";"); // a number does not say where it ends
    let whole = g.seq(&[value, end]);
    g.start_with(whole);
    g
}

/// How far a text fits, and where it leads.
fn follow(g: &Grammar, text: &str) -> (usize, Matcher) {
    let mut at = g.begin();
    for (i, &byte) in text.as_bytes().iter().enumerate() {
        match at.step(g, byte) {
            Step::Same => {}
            Step::Next(next) => at = next,
            Step::No => return (i, at),
        }
    }
    (text.len(), at)
}

fn fits(g: &Grammar, text: &str) -> bool {
    let (n, at) = follow(g, &format!("{text};"));
    n == text.len() + 1 && at.is_complete()
}

/// The part of the text that fits.
fn head<'a>(g: &Grammar, text: &'a str) -> &'a str {
    &text[..follow(g, text).0]
}

#[test]
fn a_tag_is_found_wherever_it_begins() {
    let find = |tag: &str, text: &str| {
        let tag = Tag::new(tag);
        let mut at = 0;
        text.bytes().position(|b| {
            at = tag.next(at, b);
            at == tag.len()
        })
    };
    assert_eq!(find("</a>", "x</a>"), Some(4));
    assert_eq!(find("</a>", "<</</a>"), Some(6));
    assert_eq!(find("aab", "aaaab"), Some(4));
    assert_eq!(find("abab", "abaabab"), Some(6));
    assert_eq!(find("</a>", "</a"), None);
}

#[test]
fn any_json_is_json() {
    let g = json_grammar(&json!({}));
    for good in [
        "0",
        "-12",
        "3.25e-7",
        "1E5",
        "true",
        "null",
        r#""""#,
        r#""a\n\"\\\u00e9 é 中""#,
        "[]",
        "[ ]",
        "{}",
        r#"[1, [2,{"a" : [ ] , "b":-0.5}],"x"]"#,
        "{\n  \"a\": {\n    \"b\": [\n      1\n    ]\n  }\n}",
    ] {
        assert!(fits(&g, good), "{good}");
        assert!(serde_json::from_str::<Value>(good).is_ok(), "{good}");
    }
    for (bad, ok) in [
        ("01", "0"),
        ("1.;", "1."),
        ("--1", "-"),
        ("+1", ""),
        ("nul;", "nul"),
        ("[1,]", "[1,"),
        ("[1 2]", "[1 "),
        ("[1}", "[1"),
        ("{1", "{"),
        (r#"{"a"}"#, r#"{"a""#),
        (r#"{"a":1,}"#, r#"{"a":1,"#),
        (r#""\x""#, r#""\"#),
        (r#""\u12g4""#, r#""\u12"#),
        ("\"a\nb\"", "\"a"),
        (r#""a"b"#, r#""a""#),
    ] {
        assert_eq!(head(&g, bad), ok, "{bad}");
    }
}

/// The tool with which the models had most trouble.
fn edit() -> Value {
    json!({"type": "object", "properties": {
        "path": {"type": "string"},
        "edits": {"type": "array", "minItems": 1, "items": {"type": "object",
            "properties": {"oldText": {"type": "string"}, "newText": {"type": "string"}},
            "required": ["oldText", "newText"]}},
        "limit": {"type": "integer"},
    }, "required": ["path", "edits"]})
}

#[test]
fn members_come_in_any_order_once_and_all_that_are_required() {
    let g = json_grammar(&edit());
    let one = r#"[{"oldText": "a", "newText": "b"}]"#;
    assert!(fits(&g, &format!(r#"{{"path": "x", "edits": {one}}}"#)));
    assert!(fits(
        &g,
        &format!(r#"{{ "limit":3,"edits":{one},"path":"x" }}"#)
    ));
    // Real mistakes, and the byte at which they are noticed.
    for (ok, bad) in [
        // Closed before the path was there.
        (r#"{"edits": [{"oldText": "a", "newText": "b"}]"#, "}"),
        // One level too high.
        (r#"{""#, r#"newText": "b""#),
        // The list as a string.
        (r#"{"path": "x", "edits": "#, r#""[{\"oldText\""#),
        // Closed the wrong way round.
        (r#"{"edits": [{"oldText": "a", "newText": "b"}"#, "}"),
        // Not a list.
        (r#"{"path": "x", "edits": "#, r#"{"oldText""#),
    ] {
        assert_eq!(head(&g, &format!("{ok}{bad}")), ok);
    }
    assert_eq!(head(&g, r#"{"path": "x", "path"#), r#"{"path": "x", ""#);
    assert_eq!(head(&g, r#"{"path": "x", "edits": []"#).len(), 24);
    assert_eq!(head(&g, r#"{"limit": 2.5"#), r#"{"limit": 2"#);
}

#[test]
fn nothing_is_left_to_say_after_the_last_member() {
    let g = json_grammar(&json!({"properties": {"a": {"type": "null"}}}));
    assert!(fits(&g, "{}"));
    assert!(fits(&g, r#"{"a": null}"#));
    assert_eq!(head(&g, r#"{"a": null,"#), r#"{"a": null"#);
}

#[test]
fn alternatives_enums_and_more_types() {
    let g = json_grammar(&json!({"anyOf": [{"type": "integer"}, {"type": "null"},
        {"enum": ["on", "off", 1.5, false]}, {"const": "one"}]}));
    for good in [
        "7", "null", r#""on""#, r#""off""#, r#""one""#, "1.5", "false",
    ] {
        assert!(fits(&g, good), "{good}");
    }
    assert_eq!(head(&g, r#""ox""#), r#""o"#);
    assert_eq!(head(&g, "true"), "");
    let g = json_grammar(&json!({"type": ["string", "null"]}));
    assert!(fits(&g, "null") && fits(&g, r#""null""#) && !fits(&g, "1"));
    let g = json_grammar(&json!({"type": "boolean", "nullable": true}));
    assert!(fits(&g, "null") && fits(&g, "true") && !fits(&g, "1"));
    // Conditions beside a type do not replace it.
    let g = json_grammar(
        &json!({"type": "object", "properties": {"a": {"type": "null"}},
        "anyOf": [{"required": ["a"]}]}),
    );
    assert!(fits(&g, r#"{"a": null}"#) && !fits(&g, "1"));
}

#[test]
fn members_without_a_name_in_the_schema() {
    let numbers = json_grammar(
        &json!({"type": "object", "properties": {"a": {"type": "string"}},
        "additionalProperties": {"type": "number"}}),
    );
    assert!(fits(&numbers, r#"{"a": "x", "b": 1, "c": 2}"#));
    assert!(!fits(&numbers, r#"{"b": "x"}"#));
    let any = json_grammar(&json!({"type": "object"}));
    assert!(fits(&any, r#"{"b": [true], "c": {}}"#));
    let none = json_grammar(&json!({"type": "object", "additionalProperties": false}));
    assert!(fits(&none, "{}") && head(&none, r#"{"a""#) == "{");
}

#[test]
fn references_may_go_in_circles() {
    let tree = json!({"$ref": "#/$defs/node", "$defs": {"node": {"type": "object",
        "properties": {"v": {"type": "integer"}, "next": {"$ref": "#/$defs/node"}},
        "required": ["v"]}}});
    let g = json_grammar(&tree);
    assert!(fits(&g, r#"{"v": 1, "next": {"v": 2, "next": {"v": 3}}}"#));
    assert_eq!(head(&g, r#"{"next": {}"#), r#"{"next": {"#);
    // One that leads nowhere allows nothing, but does not hang.
    let g = json_grammar(&json!({"$ref": "#"}));
    assert!(!fits(&g, "1"));
    let g = json_grammar(&json!({"anyOf": [{"$ref": "#"}, {"$ref": "#"}, {"type": "null"}]}));
    assert!(fits(&g, "null"));
    let g = json_grammar(&json!({"$ref": "http://example.com/schema"}));
    assert!(fits(&g, "[1]"));
}

#[test]
fn white_space_ends_some_time() {
    let g = json_grammar(&json!({}));
    let blanks = |n: usize| format!("[{}1]", " ".repeat(n));
    assert!(fits(&g, &blanks(64)));
    assert!(!fits(&g, &blanks(65)));
}

#[test]
fn more_members_than_can_be_counted_are_all_allowed() {
    let names: serde_json::Map<String, Value> = (0..100)
        .map(|i| (format!("k{i:03}"), json!({"type": "integer"})))
        .collect();
    let g = json_grammar(&json!({"type": "object", "properties": names, "required": ["k001"]}));
    assert!(fits(&g, r#"{"k099": 1, "k000": 2}"#));
    assert!(!fits(&g, r#"{"k100": 1}"#));
}

/// `<k>a</k>…` up to the tag, like the calls of some models.
fn tagged() -> Grammar {
    let mut g = Grammar::new();
    let (space, end) = (g.space(), g.literal("</call>"));
    let name = g.literal("f");
    let member = |g: &mut Grammar, key: &str| {
        let open = g.literal(key);
        let text = g.text_until("</v>");
        (g.seq(&[open, text, space]), true)
    };
    let members = vec![member(&mut g, "<a>"), member(&mut g, "<b>")];
    let members = g.members(Members {
        members,
        extra: None,
        between: None,
        end,
        nonempty: false,
    });
    let whole = g.seq(&[name, space, members]);
    g.start_with(whole);
    g
}

#[test]
fn free_text_ends_at_its_tag() {
    let g = tagged();
    let text = "f\n<b>x < </v </a> \"</v>\n<a></v></call>";
    let (n, at) = follow(&g, text);
    assert!(n == text.len() && at.is_complete());
    assert_eq!(head(&g, "f<a>1</v><a>"), "f<a>1</v><");
    assert_eq!(head(&g, "f<a>1</v></call>"), "f<a>1</v><");
}

#[test]
fn a_matcher_knows_where_it_is() {
    let g = tagged();
    assert!(!follow(&g, "f\n").1.in_members());
    assert!(follow(&g, "f\n<").1.in_members());
    let g = json_grammar(&json!({"type": "object"}));
    assert!(!follow(&g, "{").1.in_members());
    assert!(follow(&g, "{}").1.in_members());
    assert!(follow(&g, r#"{"a""#).1.after_string());
    assert!(follow(&g, "{\"a\" \t").1.after_string());
    // No string holds a bare newline: whoever writes one knows that the string has ended.
    assert!(!follow(&g, "{\"a\" \n").1.after_string());
    assert!(!follow(&g, r#"{"a":"#).1.after_string());
    assert!(!follow(&g, r#"{"a": "x"#).1.after_string());
}

fn vocabulary(tokens: &[&str]) -> Vocabulary {
    Vocabulary::new((tokens.iter()).map(|t| Some(t.as_bytes().to_vec()).filter(|t| t != b"-")))
}

#[test]
fn a_mask_holds_the_tokens_that_fit() {
    let tokens = [
        "-", "\"", "\"\"\"", "\\\"", "a", "ab", "\"}", "\"},", "\"}]", "}", "\n", "\\", "\"]",
        "\", \"", "é", "\"}];x",
    ];
    let words = vocabulary(&tokens);
    let allowed = |g: &Grammar, text: &str| -> Vec<&str> {
        let (n, at) = follow(g, text);
        assert_eq!(n, text.len());
        let mask = words.mask(g, &at, 2);
        assert_eq!(mask.len(), 2);
        (0..64)
            .filter(|t| mask[t / 32] >> (t % 32) & 1 == 1)
            .map(|t| tokens[t])
            .collect()
    };
    let g = json_grammar(&json!({"type": "array", "items": {"type": "object",
        "properties": {"old": {"type": "string"}, "new": {"type": "string"}},
        "required": ["old", "new"]}}));
    // The string ends, but the object needs its other member: `"}` does not fit.
    assert_eq!(
        allowed(&g, r#"[{"old": "x"#),
        ["\"", "\\\"", "a", "ab", "}", "\\", "\", \"", "é"]
    );
    assert_eq!(
        allowed(&g, r#"[{"old": "x", "new": "y"#),
        [
            "\"", "\\\"", "a", "ab", "\"}", "\"},", "\"}]", "}", "\\", "é", "\"}];x"
        ]
    );
    assert_eq!(allowed(&g, r#"[{"old": "x""#), ["\n"]);
    assert!(words.text(0).is_none() && words.text(-1).is_none() && words.text(99).is_none());
    assert_eq!(words.text(3), Some(&b"\\\""[..]));
    // The engine may count more tokens than the tokenizer has, or fewer.
    let (_, at) = follow(&g, r#"[{"old": "x"#);
    assert_eq!(words.mask(&g, &at, 5)[1..], [0; 4]);
    assert!(words.mask(&g, &at, 0).is_empty());
}

/// Whatever the place, a mask is the tokens that `step` lets through one by one, and it is never
/// empty as long as every byte is a token.
#[test]
fn masks_agree_with_the_matcher_and_there_always_is_a_way() {
    let mut tokens: Vec<Option<Vec<u8>>> = (0..=255_u8).map(|b| Some(vec![b])).collect();
    for text in [
        "\"path\": \"",
        "\"}",
        "\"}]",
        "}}",
        "], ",
        "{\"",
        "old",
        "Text",
        "\": ",
        "\\n",
        "true",
        "12",
        "  ",
        "edits",
        "\", \"",
        "null",
        "e5",
        ".5",
        "[{\"",
        "\\\"\\\"",
        ";",
    ] {
        tokens.push(Some(text.as_bytes().to_vec()));
    }
    let words = Vocabulary::new(tokens.iter().cloned());
    let schema = edit();
    let g = json_grammar(
        &json!({"type": "object", "required": ["t", "any"], "properties": {
        "t": schema, "any": {}, "e": {"enum": ["path", "pat", 12, null]}}}),
    );
    // A walk that always takes some token of the mask; the numbers are any that repeat late.
    let (mut at, mut random) = (g.begin(), 1_u64);
    for step in 0..3000 {
        if at.is_complete() {
            at = g.begin();
        }
        let mask = words.mask(&g, &at, tokens.len().div_ceil(32));
        let mut fitting = Vec::new();
        for (id, token) in tokens.iter().enumerate() {
            let mut place = Some(at.clone());
            for &byte in token.iter().flatten() {
                place = place.and_then(|p| match p.step(&g, byte) {
                    _ if p.is_complete() => Some(p),
                    Step::Same => Some(p),
                    Step::Next(next) => Some(next),
                    Step::No => None,
                });
            }
            assert_eq!(
                mask[id / 32] >> (id % 32) & 1 == 1,
                place.is_some(),
                "{token:?}"
            );
            fitting.extend(place);
        }
        assert!(!fitting.is_empty(), "a dead end after {step} tokens");
        random = random
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        at = fitting.swap_remove((random >> 33) as usize % fitting.len());
    }
}
