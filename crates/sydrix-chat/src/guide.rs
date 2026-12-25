//! Holding the tool calls of a reply to the schemas of the tools (ADR-022).
//!
//! The model writes freely. The guide reads along, and once a call has come to its arguments it
//! refuses the first token that the format or the tool's schema has no place for; the caller then
//! draws another one among those that fit ([`CallGuide::mask`]).
//!
//! It is there to repair form and must not harm what is said, so there are places where it lets a
//! call go, which then is what it was without a guide: an error that the agent reports, and that
//! the model can put right.
//!
//! - Before the arguments. A text may talk about calls; `<tool_call>` alone does not make one.
//! - When text goes on after the quote that has just ended a string. The quote was meant as part of
//!   the text, and is written already: whatever fits there would leave the text cut short. Not
//!   after a bare newline, which no string holds: then the brackets that are missing are asked for.
//! - When a further member has been begun, by a comma say, that nothing asked for, and then does
//!   not come: a list that should have ended there, or an argument that the tool does not know. The
//!   comma is written already, and whatever fits after it would be made up.
//! - After [`MAX_REFUSED`] tokens in one call: the model wants something else altogether.

use std::sync::Arc;

use sydrix_guide::{Grammar, Matcher, Step, Tag, Vocabulary};

use crate::formats::{CallSyntax, ToolSchemas};

/// Tokens refused in one call before the guide gives up on it.
const MAX_REFUSED: u32 = 64;

/// Follows one reply.
pub struct CallGuide {
    vocabulary: Arc<Vocabulary>,
    grammar: Grammar,
    open: Tag,
    close: Tag,
    place: Place,
    /// Tokens refused in this call.
    refused: u32,
}

#[derive(Debug, Clone)]
enum Place {
    /// Not in a call; so much of the tag that opens one has been there.
    Outside(usize),
    Call(Matcher),
    /// In a call that the guide has let go; so much of the tag that closes it has been there.
    LetGo(usize),
}

impl CallGuide {
    /// For a reply that may call `tools`; `None` if there are none.
    pub fn new(
        vocabulary: Arc<Vocabulary>,
        syntax: &CallSyntax,
        tools: &ToolSchemas,
    ) -> Option<Self> {
        if tools.is_empty() {
            return None;
        }
        let mut grammar = Grammar::new();
        let call = (syntax.grammar)(&mut grammar, tools);
        grammar.start_with(call);
        Some(Self {
            vocabulary,
            grammar,
            open: Tag::new(syntax.open),
            close: Tag::new(syntax.close),
            place: Place::Outside(0),
            refused: 0,
        })
    }

    /// Whether the token may come next. If not, nothing has changed, and one of [`Self::mask`]
    /// must come instead.
    pub fn accept(&mut self, token: i32) -> bool {
        // One that is not text, like the end of the turn, reads as nothing: it has no place in a
        // call, and leaves other text as it is.
        let text = self.vocabulary.text(token);
        let not_text = [0];
        let bytes = match (text, &self.place) {
            (Some(text), _) => text,
            (None, Place::Call(_)) => &not_text,
            (None, _) => return true,
        };
        // Within this token a string may still end or not; one that ended before it has ended.
        let string_ended = matches!(&self.place, Place::Call(m) if m.after_string());
        // And one that begins a member within it can still be another one.
        let unasked = matches!(&self.place, Place::Call(m) if m.unasked());
        let mut place = self.place.clone();
        let mut closed = false;
        for &byte in bytes {
            place = match place {
                Place::Outside(at) => match self.open.next(at, byte) {
                    at if at == self.open.len() => Place::Call(self.grammar.begin()),
                    at => Place::Outside(at),
                },
                Place::LetGo(at) => match self.close.next(at, byte) {
                    at if at == self.close.len() => {
                        closed = true;
                        Place::Outside(0)
                    }
                    at => Place::LetGo(at),
                },
                Place::Call(matcher) => match matcher.step(&self.grammar, byte) {
                    Step::Same => Place::Call(matcher),
                    Step::Next(next) if next.is_complete() => {
                        closed = true;
                        Place::Outside(0)
                    }
                    Step::Next(next) => Place::Call(next),
                    Step::No => {
                        let text_goes_on = string_ended
                            && matcher.after_string()
                            && !matches!(byte, 0 | b'{' | b'}' | b'[' | b']' | b',' | b':');
                        let made_up = unasked && matcher.unasked();
                        if matcher.in_members()
                            && !text_goes_on
                            && !made_up
                            && self.refused < MAX_REFUSED
                        {
                            self.refused += 1;
                            return false;
                        }
                        Place::LetGo(self.close.next(0, byte))
                    }
                },
            };
        }
        self.place = place;
        if closed {
            self.refused = 0;
        }
        true
    }

    /// The tokens that may come next, as `words` words of 32 bits: bit t % 32 of word t / 32 for
    /// token t.
    pub fn mask(&self, words: usize) -> Vec<u32> {
        match &self.place {
            Place::Call(matcher) => self.vocabulary.mask(&self.grammar, matcher, words),
            _ => vec![u32::MAX; words],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::{function_xml, ling, qwen3};
    use serde_json::json;

    /// Every byte is a token, and so are some longer texts; the last one is no text.
    const LONGER: [&str; 11] = [
        "<tool_call>",
        "</tool_call>",
        "\"\"\"",
        " \"\"\"",
        "\"}]",
        "\"},",
        "]}",
        "}}",
        "</arg_value>",
        "\" ",
        ", \"",
    ];
    const END: i32 = 256 + LONGER.len() as i32;

    fn tools() -> serde_json::Value {
        let text = json!({"type": "string"});
        let edits = json!({"type": "array", "items": {"type": "object",
            "properties": {"oldText": text, "newText": text}, "required": ["oldText", "newText"]}});
        json!([
            {"type": "function", "function": {"name": "edit", "parameters": {"type": "object",
                "properties": {"path": text, "edits": edits}, "required": ["path", "edits"]}}},
            {"type": "function", "function": {"name": "read", "parameters": {"type": "object",
                "properties": {"path": text, "limit": {"type": "integer"},
                    "mode": {"enum": ["text", "hex"]}}, "required": ["path"]}}},
            {"type": "function", "function": {"name": "read_all"}},
        ])
    }

    fn guide(syntax: &CallSyntax) -> CallGuide {
        guide_for(syntax, &tools())
    }

    fn guide_for(syntax: &CallSyntax, tools: &serde_json::Value) -> CallGuide {
        let tools = match crate::template::json_to_value(&tools.to_string()) {
            Ok(tools) => ToolSchemas::from_value(&tools),
            Err(e) => panic!("{e}"),
        };
        let bytes = (0..=255_u8).map(|b| vec![b]);
        let longer = LONGER.iter().map(|t| t.as_bytes().to_vec());
        let tokens = bytes.chain(longer).map(Some).chain([None]);
        let words = Arc::new(Vocabulary::new(tokens));
        match CallGuide::new(words, syntax, &tools) {
            Some(guide) => guide,
            None => panic!("no tools"),
        }
    }

    fn token(text: &str) -> i32 {
        match LONGER.iter().position(|t| *t == text) {
            Some(at) => 256 + at as i32,
            None => i32::from(text.as_bytes()[0]),
        }
    }

    /// Gives a text to the guide byte by byte; the part before the first byte it refuses.
    fn read<'a>(guide: &mut CallGuide, text: &'a str) -> &'a str {
        let taken = text.bytes().take_while(|&b| guide.accept(i32::from(b)));
        &text[..taken.count()]
    }

    fn allows(guide: &CallGuide, text: &str) -> bool {
        let (mask, t) = (guide.mask(9), token(text) as usize);
        mask[t / 32] >> (t % 32) & 1 == 1
    }

    #[test]
    fn good_calls_pass() {
        let mut g = guide(&qwen3::FORMAT.calls);
        for text in [
            "Let me see.\n<tool_call>\n{\"name\": \"read\", \"arguments\": {\"path\": \"a b\"}}\n</tool_call>",
            "\n<tool_call>\n{\"name\": \"read\", \"arguments\": {\"limit\": 5, \"mode\": \"hex\", \"path\": \"\"}}\n</tool_call>",
            "<tool_call>{\"name\":\"read_all\",\"arguments\":{}}</tool_call> and </tool_call> {",
            "<tool_call>\n{\"name\": \"edit\", \"arguments\": {\"edits\": [{\"newText\": \"\\\"\\\"\\\"\\n</tool_call>\", \"oldText\": \"x\"}], \"path\": \"a\"}}\n</tool_call>",
        ] {
            assert_eq!(read(&mut g, text), text);
            assert!(g.accept(END), "{text}");
        }
        let mut g = guide(&ling::FORMAT.calls);
        for text in [
            "<tool_call>read\n<arg_key>path</arg_key>\n<arg_value> a \"</arg_value>\n</tool_call>",
            "<tool_call>read<arg_key>limit</arg_key><arg_value>5</arg_value><arg_key>path</arg_key><arg_value></arg_value></tool_call>",
            "<tool_call>read_all\n</tool_call>\n<tool_call>read_all<arg_key>x</arg_key>\n<arg_value>1</arg_value></tool_call>",
            "<tool_call>edit\n<arg_key>path</arg_key>\n<arg_value>a</arg_value>\n<arg_key>edits</arg_key>\n<arg_value>[{\"oldText\": \"</arg_value>\", \"newText\": \"\\\"\"}]</arg_value>\n</tool_call>",
        ] {
            assert_eq!(read(&mut g, text), text);
            assert!(g.accept(END), "{text}");
        }
    }

    #[test]
    fn wrong_calls_are_refused_where_they_go_wrong() {
        for (good, bad, instead) in [
            // The path is missing.
            (r#""edits": [{"oldText": "a", "newText": "b"}]"#, "}", ","),
            // One level too high.
            ("\"", "newText", "e"),
            (r#""path": "a", "edits": "#, "\"[{", "["),
            // The end of the turn, wherever.
            (r#""path": "a"#, "", "b"),
        ] {
            let mut g = guide(&qwen3::FORMAT.calls);
            let good = format!("<tool_call>\n{{\"name\": \"edit\", \"arguments\": {{{good}");
            assert_eq!(read(&mut g, &format!("{good}{bad}")), good);
            assert!(!g.accept(END));
            assert!(allows(&g, instead), "{good}");
            assert_eq!(g.mask(9)[END as usize / 32] >> (END % 32) & 1, 0);
            assert!(g.accept(token(instead)));
        }
        let mut g = guide(&ling::FORMAT.calls);
        let good = "<tool_call>read\n<arg_key>limit</arg_key>\n<arg_value>1";
        assert_eq!(read(&mut g, &format!("{good}.5</arg_value>")), good);
        assert_eq!(
            read(&mut g, "</arg_value>\n<arg_key>m"),
            "</arg_value>\n<arg_key>m"
        );
        assert_eq!(
            read(&mut g, "ode</arg_key><arg_value>raw"),
            "ode</arg_key><arg_value>"
        );
        // The path is missing here too.
        assert_eq!(
            read(&mut g, "hex</arg_value></tool_call>"),
            "hex</arg_value><"
        );
    }

    /// The templates that write calls as XML spell literals as Python does.
    #[test]
    fn calls_in_xml() {
        let tools = json!([
            {"type": "function", "function": {"name": "bash", "parameters": {"type": "object",
                "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"},
                    "login": {"type": ["boolean", "null"]}, "shell": {"enum": ["sh", true]}},
                "required": ["command"]}}},
            {"type": "function", "function": {"name": "stop"}},
            {"type": "function", "function": {"name": "edit", "parameters": {"type": "object",
                "properties": {"edits": {"type": "array", "items": {"type": "object",
                    "properties": {"old": {"type": "string"}, "new": {"type": "string"}},
                    "required": ["old", "new"]}}},
                "required": ["edits"]}}},
        ]);
        let begin = "<tool_call>\n<function=bash>\n";
        let ls = "<parameter=command>\nls\n</parameter>\n";
        let end = "</function>\n</tool_call>";
        for good in [
            format!("Go.\n\n{begin}{ls}{end}\n{begin}{ls}{end}"),
            format!(
                "{begin}<parameter=timeout>\n5\n</parameter>\n<parameter=login>\nTrue\n</parameter>\n{ls}{end}"
            ),
            format!(
                "{begin}{ls}<parameter=login>\nnull\n</parameter>\n<parameter=shell>\nTrue\n</parameter>\n{end}"
            ),
            format!("{begin}{ls}</tool_call>"),
            // A value may hold the other tags, and whatever else.
            format!("{begin}<parameter=command>\necho '{end}' <x>\n\n</parameter>{end}"),
            format!("<tool_call>\n<function=stop>\n{end}"),
            // Written about, and of a tool that there is not.
            "Write <tool_call> and <function=name>.".to_string(),
            format!("<tool_call>\n<function=other>\n<x>\n{end}"),
        ] {
            let mut g = guide_for(&function_xml::FORMAT.calls, &tools);
            assert_eq!(read(&mut g, &good), good);
            assert!(g.accept(END), "{good}");
        }
        for (good, bad) in [
            // What Nemotron does: the name of the parameter for the tag, and nothing at all.
            ("<", "command>\nls"),
            ("<", "/function>"),
            ("<parameter=", "path>"),
            ("<parameter=timeout>\n", "soon"),
            ("<parameter=login>\n", "true.\n"),
            ("<parameter=shell>\n", "bash"),
        ] {
            let mut g = guide_for(&function_xml::FORMAT.calls, &tools);
            let good = format!("{begin}{good}");
            let read = read(&mut g, &format!("{good}{bad}")).len();
            assert!(read >= good.len() && read < good.len() + bad.len(), "{bad}");
        }

        // Nemotron forgets the brackets after a long text. They can still come ...
        let edit =
            "<tool_call>\n<function=edit>\n<parameter=edits>\n[{\"old\": \"a\", \"new\": \"b\"";
        let mut g = guide_for(&function_xml::FORMAT.calls, &tools);
        assert_eq!(
            read(&mut g, &format!("{edit}\n</parameter>")),
            format!("{edit}\n")
        );
        assert!(allows(&g, "}") && !allows(&g, "<"));
        let rest = format!("}}]\n</parameter>\n{end}");
        assert_eq!(read(&mut g, &rest), rest);
        // ... but a quote within a text is not made the end of it.
        let mut g = guide_for(&function_xml::FORMAT.calls, &tools);
        let said = format!("{edit} is what I want\"}}]\n</parameter>\n{end}");
        assert_eq!(read(&mut g, &said), said);
    }

    /// What Ling did most often: `"oldText": """…` for a text that begins with a quote.
    #[test]
    fn a_token_that_ends_a_string_too_early_is_refused_whole() {
        let mut g = guide(&ling::FORMAT.calls);
        let good = "<tool_call>edit\n<arg_key>edits</arg_key>\n<arg_value>[{\"oldText\":";
        assert_eq!(read(&mut g, good), good);
        assert!(!g.accept(token(" \"\"\"")));
        assert_eq!(read(&mut g, " \"\\\"x"), " \"\\\"x");
        assert!(!g.accept(token("\"\"\"")) && !g.accept(token("\"}]")));
        assert!(allows(&g, "\"") && allows(&g, "\\") && !allows(&g, "\"},"));
    }

    #[test]
    fn text_that_goes_on_after_its_quote_is_not_cut_short() {
        let begin = "<tool_call>\n{\"name\": \"read\", \"arguments\": {\"path\": \"say ";
        let rest = "hello\" now\"}}\n</tool_call>";
        for quote in ["\"", "\" "] {
            let mut g = guide(&qwen3::FORMAT.calls);
            assert_eq!(read(&mut g, begin), begin);
            assert!(g.accept(token(quote)));
            assert_eq!(read(&mut g, rest), rest);
            // Only that call.
            assert_eq!(read(&mut g, &format!("{begin}\"]")), format!("{begin}\""));
        }
    }

    #[test]
    fn a_member_that_nobody_asked_for_is_not_made_up() {
        let edits = "<tool_call>\n{\"name\": \"edit\", \"arguments\": {\"edits\": [{\"oldText\": \"a\", \"newText\": \"b\"}";
        // Mellum forgets the bracket at the end of the list; also with the brace of another edit.
        for rest in [", \"path\": \"x\"}}", ", \n{\"path\": \"x\"}}"] {
            let mut g = guide(&qwen3::FORMAT.calls);
            let text = format!("{edits}{rest}\n</tool_call>");
            assert_eq!(read(&mut g, &text), text);
        }
        // An argument that the tool does not know, after all that it needs.
        let mut g = guide(&qwen3::FORMAT.calls);
        let read_x = "<tool_call>{\"name\": \"read\", \"arguments\": {\"path\": \"x\"";
        let text = format!("{read_x}, \"lines\": 5}}}}</tool_call>");
        assert_eq!(read(&mut g, &text), text);
        // But one that it does know has to be right, and so does another edit.
        let good = format!("{read_x}, \"limit\": ");
        assert_eq!(read(&mut g, &format!("{good}\"5\"")), good);
        let mut g = guide(&qwen3::FORMAT.calls);
        let good = format!("{edits}, {{\"oldText\": \"c\"");
        assert_eq!(read(&mut g, &format!("{good}}}")), good);
        // A comma that comes with what does not fit can still be left out.
        let mut g = guide(&qwen3::FORMAT.calls);
        assert_eq!(read(&mut g, edits), edits);
        assert!(!g.accept(token(", \"")) && allows(&g, "]") && !allows(&g, "]}"));

        let mut g = guide(&ling::FORMAT.calls);
        let read_x = "<tool_call>read\n<arg_key>path</arg_key>\n<arg_value>x</arg_value>\n";
        let text =
            format!("{read_x}<arg_key>lines</arg_key>\n<arg_value>5</arg_value>\n</tool_call>");
        assert_eq!(read(&mut g, &text), text);
        // The end of the call is not a member.
        assert_eq!(read(&mut g, &format!("{read_x}</x")), format!("{read_x}</"));
        assert!(!g.accept(END) && allows(&g, "t"));
    }

    #[test]
    fn a_text_about_calls_is_left_alone() {
        for syntax in [&qwen3::FORMAT.calls, &ling::FORMAT.calls] {
            for text in [
                "Write <tool_call> before a call and </tool_call> after it.",
                "<tool_call>\n{\"name\": \"other\", \"arguments\": {\"x\"}}\n</tool_call>",
                "<tool_call>other\n<arg_key>x</arg_value></tool_call>",
            ] {
                let mut g = guide(syntax);
                assert_eq!(read(&mut g, text), text);
                assert!(g.accept(END));
            }
            let mut g = guide(syntax);
            assert_eq!(read(&mut g, "<tool_call>"), "<tool_call>");
            assert!(g.accept(END));
        }
    }

    #[test]
    fn a_model_that_insists_is_let_go() {
        let mut g = guide(&qwen3::FORMAT.calls);
        let begin = "<tool_call>{\"name\": \"read\", \"arguments\": {\"path\": ";
        assert_eq!(read(&mut g, begin), begin);
        let refused = (0..200).take_while(|_| !g.accept(token("["))).count();
        assert_eq!(refused, MAX_REFUSED as usize);
        assert_eq!(read(&mut g, "]}}</tool_call>"), "]}}</tool_call>");
        assert_eq!(read(&mut g, &format!("{begin}[")), begin);
    }

    #[test]
    fn without_tools_there_is_no_guide() {
        let words = Arc::new(Vocabulary::new([Some(b"a".to_vec())]));
        assert!(CallGuide::new(words, &ling::FORMAT.calls, &ToolSchemas::default()).is_none());
    }
}
