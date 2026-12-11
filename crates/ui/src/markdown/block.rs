use std::cell::OnceCell;

use crate::ui::CachedText;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Marks {
    pub bold: bool,
    pub italic: bool,
    pub code: bool,
    pub link: bool,
    pub strike: bool,
}

#[derive(Default)]
pub(super) struct Inline {
    pub text: String,
    pub spans: Vec<(usize, Marks)>,
    pub layout: OnceCell<CachedText>,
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
        language: Option<CachedText>,
        text: CachedText,
    },
    Rule,
    Group(Group),
}

pub(super) enum Group {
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
