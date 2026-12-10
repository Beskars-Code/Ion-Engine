//! What a parsed document is made of. A new kind of block starts with a variant here.

/// The styles a stretch of inline text can carry at once.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Marks {
    pub bold: bool,
    pub italic: bool,
    pub code: bool,
    pub link: bool,
    pub strike: bool,
}

/// One paragraph's text. `spans` covers `text` end to end: each is a byte length and its styles.
#[derive(Default)]
pub(super) struct Inline {
    pub text: String,
    pub spans: Vec<(usize, Marks)>,
}

impl Inline {
    pub fn push(&mut self, text: &str, marks: Marks) {
        self.text.push_str(text);
        match self.spans.last_mut() {
            Some((len, last)) if *last == marks => *len += text.len(),
            _ => self.spans.push((text.len(), marks)),
        }
    }
}

pub(super) enum Block {
    Paragraph(Inline),
    Heading {
        level: u8,
        text: Inline,
    },
    Code {
        language: Option<String>,
        text: String,
    },
    Rule,
    Group(Group),
}

/// A block that lays out other content.
pub(super) enum Group {
    /// `first_number` is set on a numbered list.
    List {
        first_number: Option<u64>,
        items: Vec<Vec<Block>>,
    },
    Quote(Vec<Block>),
    Table {
        head: Vec<Inline>,
        rows: Vec<Vec<Inline>>,
    },
}
