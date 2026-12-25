//! Grammars over bytes, and the machine that follows a text through one.
//!
//! The machine holds every way in which the text so far can be read, each as a stack of what is
//! still open. There is mostly one; more only while alternatives begin alike.
//!
//! From every place that a matcher can reach, the grammar can be completed. Whoever adds a node
//! must keep it so: a mask that allows nothing would end generation with an error.

/// A node of a [`Grammar`].
pub type Id = u32;

/// White space in one place, in bytes. A model that is kept from what it wants to write can always
/// take one more blank instead, and would go on with that for ever.
const MAX_SPACE: u32 = 64;
/// Members that a [`Members`] can tell apart.
pub(crate) const MAX_MEMBERS: usize = 64;

/// A text to look for in a stream of bytes, such as `</tool_call>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tag {
    text: Box<[u8]>,
    /// How much of the text still fits after its first n bytes when the next one does not.
    back: Box<[usize]>,
}

impl Tag {
    pub fn new(text: &str) -> Self {
        let text: Box<[u8]> = text.as_bytes().into();
        let mut back = vec![0; text.len()];
        let mut fits = 0;
        for i in 1..text.len() {
            while fits > 0 && text[i] != text[fits] {
                fits = back[fits - 1];
            }
            fits += usize::from(text[i] == text[fits]);
            back[i] = fits;
        }
        let back = back.into();
        Self { text, back }
    }

    pub fn len(&self) -> usize {
        self.text.len()
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    /// How many bytes of the tag the stream ends with after `byte`, if it was `at` before (less
    /// than all). The tag is complete at [`Tag::len`].
    pub fn next(&self, mut at: usize, byte: u8) -> usize {
        loop {
            if self.text.get(at) == Some(&byte) {
                return at + 1;
            }
            if at == 0 {
                return 0;
            }
            at = self.back[at - 1];
        }
    }
}

/// Members in any order, each at most once, and then the end: the inside of a JSON object, or the
/// arguments of a call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Members {
    /// What a member looks like, and whether there must be one. At most 64.
    pub members: Vec<(Id, bool)>,
    /// A member that can come any number of times.
    pub extra: Option<Id>,
    /// Between two members.
    pub between: Option<Id>,
    pub end: Id,
    /// At least one member, whichever.
    pub nonempty: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Node {
    Literal(Box<[u8]>),
    Seq(Box<[Id]>),
    Choice(Box<[Id]>),
    Space,
    Members(Members),
    /// Anything, up to and with the tag.
    Text(Tag),
    /// The rest of a JSON string after its opening quote, with the closing one.
    Str,
    /// A JSON number.
    Number {
        fraction: bool,
    },
}

/// What may be written. Build the parts first, then the whole, and name it with
/// [`Grammar::start_with`].
#[derive(Debug, Clone, Default)]
pub struct Grammar {
    pub(crate) nodes: Vec<Node>,
    start: Option<Id>,
    /// [`Grammar::any_json`], once somebody asked for it.
    pub(crate) any: Option<Id>,
}

impl Grammar {
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn add(&mut self, node: Node) -> Id {
        // The same small parts come up again and again.
        let small = matches!(
            node,
            Node::Literal(_) | Node::Space | Node::Str | Node::Number { .. }
        );
        if small && let Some(at) = self.nodes.iter().position(|n| *n == node) {
            return at as Id;
        }
        self.nodes.push(node);
        (self.nodes.len() - 1) as Id
    }

    /// Exactly `text`, which must not be empty.
    pub fn literal(&mut self, text: &str) -> Id {
        debug_assert!(!text.is_empty());
        self.add(Node::Literal(text.as_bytes().into()))
    }

    /// One after another.
    pub fn seq(&mut self, parts: &[Id]) -> Id {
        self.add(Node::Seq(parts.into()))
    }

    /// One of these, at least one.
    pub fn choice(&mut self, options: &[Id]) -> Id {
        debug_assert!(!options.is_empty());
        match options {
            [only] => *only,
            _ => self.add(Node::Choice(options.into())),
        }
    }

    /// Some white space or none.
    pub fn space(&mut self) -> Id {
        self.add(Node::Space)
    }

    /// See [`Members`]. Of more than 64 members the order, the number and the required ones are
    /// not checked.
    pub fn members(&mut self, mut members: Members) -> Id {
        if members.members.len() > MAX_MEMBERS {
            let mut any: Vec<Id> = members.members.drain(..).map(|(id, _)| id).collect();
            any.extend(members.extra);
            members.extra = Some(self.choice(&any));
        }
        self.add(Node::Members(members))
    }

    /// Any text, up to the first `end` and with it.
    pub fn text_until(&mut self, end: &str) -> Id {
        self.add(Node::Text(Tag::new(end)))
    }

    /// The whole text is this.
    pub fn start_with(&mut self, id: Id) {
        self.start = Some(id);
    }

    /// Before the first byte.
    pub fn begin(&self) -> Matcher {
        let mut run = Run::default();
        if let Some(id) = self.start {
            self.settle(Way::new(id), &mut run);
        }
        Matcher {
            ways: run.ways,
            in_members: run.in_members,
            after_string: false,
        }
    }

    /// Follows a way to where it waits for a byte, and splits it where there is a choice.
    fn settle(&self, mut way: Way, run: &mut Run) {
        loop {
            let Some(top) = way.frames.last_mut() else {
                return run.add(way);
            };
            match &self.nodes[top.node as usize] {
                Node::Seq(parts) => {
                    let at = top.at as usize;
                    match parts.get(at) {
                        None => {
                            way.frames.pop();
                        }
                        // Nothing to come back for after the last part.
                        Some(&part) if at + 1 == parts.len() => *top = Frame::new(part),
                        Some(&part) => {
                            top.at += 1;
                            way.frames.push(Frame::new(part));
                        }
                    }
                }
                Node::Choice(options) => {
                    // Back at the same choice without a byte in between: a schema that refers to
                    // nothing but itself.
                    if run.choosing.contains(&top.node) {
                        return;
                    }
                    run.choosing.push(top.node);
                    for &option in options {
                        let mut other = way.clone();
                        other.frames.pop();
                        other.frames.push(Frame::new(option));
                        self.settle(other, run);
                    }
                    run.choosing.pop();
                    return;
                }
                Node::Members(m) => {
                    run.in_members = true;
                    let (place, seen) = (top.at, top.seen);
                    let between = m.between.filter(|_| place == AFTER_MEMBER);
                    top.at = match between {
                        Some(_) => AFTER_BETWEEN,
                        None => AFTER_MEMBER,
                    };
                    let left = |i: usize| seen >> i & 1 == 0;
                    let missing = (m.members.iter().enumerate())
                        .any(|(i, (_, required))| *required && left(i));
                    let may_end = place == AFTER_MEMBER || (place == FIRST && !m.nonempty);
                    if may_end && !missing {
                        let mut other = way.clone();
                        other.frames.pop();
                        other.frames.push(Frame::new(m.end));
                        self.settle(other, run);
                    }
                    let more = m.extra.is_some() || (0..m.members.len()).any(left);
                    if !more {
                        return;
                    }
                    way.unasked |= place != FIRST && !missing;
                    if let Some(between) = between {
                        way.frames.push(Frame::new(between));
                        continue;
                    }
                    let members = m.members.iter().enumerate();
                    let open = members
                        .filter(|(i, _)| left(*i))
                        .map(|(i, m)| (1 << i, m.0));
                    for (bit, member) in open.chain(m.extra.map(|id| (0, id))) {
                        let mut other = way.clone();
                        if let Some(top) = other.frames.last_mut() {
                            top.seen |= bit;
                        }
                        other.frames.push(Frame::new(member));
                        self.settle(other, run);
                    }
                    return;
                }
                Node::Literal(_)
                | Node::Space
                | Node::Text(_)
                | Node::Str
                | Node::Number { .. } => return run.add(way),
            }
        }
    }

    /// Gives a byte to a way that waits for one. Without a place to go on it ends here.
    fn feed(&self, mut way: Way, byte: u8, run: &mut Run) {
        let Some(top) = way.frames.last_mut() else {
            return;
        };
        // Whether the node goes on, is complete with this byte, or was before it.
        let after = match &self.nodes[top.node as usize] {
            Node::Literal(text) => match text.get(top.at as usize) {
                Some(b) if *b == byte && top.at as usize + 1 == text.len() => After::Complete,
                Some(b) if *b == byte => After::At(top.at + 1),
                _ => After::Nowhere,
            },
            Node::Space if is_space(byte) && top.at < MAX_SPACE => After::At(top.at + 1),
            Node::Space => After::Before,
            Node::Text(tag) => match tag.next(top.at as usize, byte) {
                at if at == tag.len() => After::Complete,
                at => After::At(at as u32),
            },
            Node::Str => {
                let after = string(top.at, byte);
                run.after_string |= matches!(after, After::Complete);
                after
            }
            Node::Number { fraction } => number(top.at, byte, *fraction),
            Node::Seq(_) | Node::Choice(_) | Node::Members(_) => After::Nowhere,
        };
        // Brackets, white space and a name that is not complete do not tell yet what is meant.
        way.unasked &= match &self.nodes[top.node as usize] {
            Node::Literal(text) => text.len() == 1 || !matches!(after, After::Complete),
            Node::Space => true,
            _ => false,
        };
        match after {
            After::At(at) => {
                top.at = at;
                run.add(way);
            }
            After::Complete => {
                way.frames.pop();
                self.settle(way, run);
            }
            After::Before => {
                way.frames.pop();
                let mut next = Run::default();
                self.settle(way, &mut next);
                run.in_members |= next.in_members;
                for way in next.ways {
                    self.feed(way, byte, run);
                }
            }
            After::Nowhere => {}
        }
    }
}

enum After {
    /// In the node, at this place of it.
    At(u32),
    Complete,
    /// The byte belongs to what follows.
    Before,
    Nowhere,
}

fn is_space(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | b'\r')
}

/// In a JSON string. Places: 0 in the text, 1 after a backslash, 2..=5 with that many less one hex
/// digits to come.
fn string(at: u32, byte: u8) -> After {
    match (at, byte) {
        (0, b'"') => After::Complete,
        (0, b'\\') => After::At(1),
        (0, 0..0x20) => After::Nowhere,
        (0, _) => After::At(0),
        (1, b'u') => After::At(5),
        (1, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') => After::At(0),
        (3..=5, _) if byte.is_ascii_hexdigit() => After::At(at - 1),
        (2, _) if byte.is_ascii_hexdigit() => After::At(0),
        _ => After::Nowhere,
    }
}

/// In a JSON number. Places: 0 before it, 1 after the sign, 2 after a leading zero, 3 in the whole
/// part, 4 after the point, 5 in the fraction, 6 after the `e`, 7 after its sign, 8 in the exponent.
fn number(at: u32, byte: u8, fraction: bool) -> After {
    match (at, byte) {
        (0, b'-') => After::At(1),
        (0 | 1, b'0') => After::At(2),
        (0 | 1 | 3, b'0'..=b'9') => After::At(3),
        (2 | 3, b'.') if fraction => After::At(4),
        (4 | 5, b'0'..=b'9') => After::At(5),
        (2 | 3 | 5, b'e' | b'E') if fraction => After::At(6),
        (6, b'+' | b'-') => After::At(7),
        (6..=8, b'0'..=b'9') => After::At(8),
        (2 | 3 | 5 | 8, _) => After::Before,
        _ => After::Nowhere,
    }
}

/// Places in [`Members`].
const FIRST: u32 = 0;
const AFTER_MEMBER: u32 = 1;
const AFTER_BETWEEN: u32 = 2;

/// Something that has begun and is not complete.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Frame {
    node: Id,
    /// Where in the node; what that means depends on it.
    at: u32,
    /// The members that there were.
    seen: u64,
}

impl Frame {
    fn new(node: Id) -> Self {
        Self {
            node,
            at: 0,
            seen: 0,
        }
    }
}

/// One way to read the text so far.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Way {
    /// What is on top waits for the next byte; empty: complete.
    frames: Vec<Frame>,
    /// See [`Matcher::unasked`].
    unasked: bool,
}

impl Way {
    fn new(node: Id) -> Self {
        Self {
            frames: vec![Frame::new(node)],
            unasked: false,
        }
    }
}

/// What comes out of one byte.
#[derive(Default)]
struct Run {
    ways: Vec<Way>,
    in_members: bool,
    after_string: bool,
    choosing: Vec<Id>,
}

impl Run {
    fn add(&mut self, way: Way) {
        if !self.ways.contains(&way) {
            self.ways.push(way);
        }
    }
}

/// A place in a text that follows a [`Grammar`]. Only meaningful with that grammar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Matcher {
    ways: Vec<Way>,
    in_members: bool,
    after_string: bool,
}

/// What a byte does to a [`Matcher`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Step {
    /// It fits, and the place is as good as the same.
    Same,
    Next(Matcher),
    /// It does not fit.
    No,
}

impl Matcher {
    /// The text is complete.
    pub fn is_complete(&self) -> bool {
        self.ways.iter().any(|way| way.frames.is_empty())
    }

    /// The text has come to the first [`Members`], or past it.
    pub fn in_members(&self) -> bool {
        self.in_members
    }

    /// Nothing but blanks has come since the end of a JSON string with free text: what comes now
    /// may still be meant as text of it. After a bare newline, which no string holds, it is not.
    pub fn after_string(&self) -> bool {
        self.after_string
    }

    /// A further member has begun of something that was complete without it, and nothing is there
    /// yet that tells which: only the comma before it, a bracket, a part of its name.
    pub fn unasked(&self) -> bool {
        !self.ways.is_empty() && self.ways.iter().all(|way| way.unasked)
    }

    pub fn step(&self, grammar: &Grammar, byte: u8) -> Step {
        // Most of a text is inside strings, where a byte changes nothing.
        if let [way] = self.ways.as_slice()
            && let Some(top) = way.frames.last()
            && top.at == 0
            && !way.unasked
        {
            let same = match &grammar.nodes[top.node as usize] {
                Node::Str => byte >= 0x20 && byte != b'"' && byte != b'\\',
                Node::Text(tag) => tag.next(0, byte) == 0,
                _ => false,
            };
            if same {
                return Step::Same;
            }
        }
        let mut run = Run::default();
        for way in &self.ways {
            grammar.feed(way.clone(), byte, &mut run);
        }
        if run.ways.is_empty() {
            return Step::No;
        }
        Step::Next(Self {
            ways: run.ways,
            in_members: self.in_members || run.in_members,
            after_string: run.after_string || (self.after_string && matches!(byte, b' ' | b'\t')),
        })
    }
}
