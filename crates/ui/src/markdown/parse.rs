//! Turns markdown source into blocks. An unfinished source, such as a reply still streaming,
//! parses to whatever it holds so far.

use std::mem;

use pulldown_cmark::{CodeBlockKind, Event, Options, Parser, Tag, TagEnd};

use super::block::{Block, Group, Inline, Marks};

pub(super) fn parse(source: &str) -> Vec<Block> {
    let options =
        Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH | Options::ENABLE_TASKLISTS;
    let mut builder = Builder {
        open: vec![Vec::new()],
        ..Builder::default()
    };
    for event in Parser::new_ext(source, options) {
        builder.event(event);
    }
    builder.finish()
}

struct ListDraft {
    first_number: Option<u64>,
    items: Vec<Vec<Block>>,
}

struct CodeDraft {
    language: Option<String>,
    text: String,
}

#[derive(Default)]
struct Builder {
    /// Block lists still being filled, innermost last: the document, then quotes and list items.
    open: Vec<Vec<Block>>,
    lists: Vec<ListDraft>,
    /// Inline text collected since the last block ended.
    inline: Inline,
    /// The styles in force, one entry per open inline tag.
    marks: Vec<Marks>,
    code: Option<CodeDraft>,
    /// Rows of the table being read. The first row is its head.
    table: Vec<Vec<Inline>>,
}

impl Builder {
    fn finish(mut self) -> Vec<Block> {
        self.end_paragraph();
        self.open.into_iter().flatten().collect()
    }

    fn event(&mut self, event: Event) {
        match event {
            Event::Start(tag) => self.start(tag),
            Event::End(tag) => self.end(tag),
            Event::Rule => self.block(Block::Rule),
            Event::Code(code) => {
                let marks = Marks {
                    code: true,
                    ..self.current_marks()
                };
                self.inline.push(&code, marks);
            }
            other => self.text_event(other),
        }
    }

    fn text_event(&mut self, event: Event) {
        match event {
            Event::Text(text)
            | Event::Html(text)
            | Event::InlineHtml(text)
            | Event::InlineMath(text)
            | Event::DisplayMath(text) => self.text(&text),
            Event::SoftBreak => self.text(" "),
            Event::HardBreak => self.text("\n"),
            Event::TaskListMarker(done) => self.text(task_mark(done)),
            _ => {}
        }
    }

    fn text(&mut self, text: &str) {
        if let Some(code) = &mut self.code {
            code.text.push_str(text);
            return;
        }
        let marks = self.current_marks();
        self.inline.push(text, marks);
    }

    fn current_marks(&self) -> Marks {
        self.marks.last().copied().unwrap_or_default()
    }

    fn start(&mut self, tag: Tag) {
        let now = self.current_marks();
        let marked = match tag {
            Tag::Strong => Marks { bold: true, ..now },
            Tag::Emphasis => Marks {
                italic: true,
                ..now
            },
            Tag::Strikethrough => Marks {
                strike: true,
                ..now
            },
            Tag::Link { .. } | Tag::Image { .. } => Marks { link: true, ..now },
            block => return self.start_block(block),
        };
        self.marks.push(marked);
    }

    fn start_block(&mut self, tag: Tag) {
        self.end_paragraph();
        match tag {
            Tag::BlockQuote(_) | Tag::Item => self.open.push(Vec::new()),
            Tag::List(first_number) => self.lists.push(ListDraft {
                first_number,
                items: Vec::new(),
            }),
            Tag::CodeBlock(kind) => self.code = Some(code_draft(&kind)),
            Tag::TableHead | Tag::TableRow => self.table.push(Vec::new()),
            _ => {}
        }
    }

    fn end(&mut self, tag: TagEnd) {
        match tag {
            TagEnd::Emphasis
            | TagEnd::Strong
            | TagEnd::Strikethrough
            | TagEnd::Link
            | TagEnd::Image => {
                self.marks.pop();
            }
            TagEnd::Heading(level) => {
                let text = mem::take(&mut self.inline);
                self.block(Block::Heading {
                    level: level as u8,
                    text,
                });
            }
            TagEnd::CodeBlock => self.end_code(),
            TagEnd::BlockQuote(_) | TagEnd::Item | TagEnd::List(_) => self.end_group(tag),
            other => self.end_table_part(other),
        }
    }

    fn end_code(&mut self) {
        let Some(code) = self.code.take() else {
            return;
        };
        self.block(Block::Code {
            language: code.language,
            text: code.text.trim_end_matches('\n').to_owned(),
        });
    }

    fn end_group(&mut self, tag: TagEnd) {
        self.end_paragraph();
        if let TagEnd::List(_) = tag {
            let Some(list) = self.lists.pop() else {
                return;
            };
            return self.block(Block::Group(Group::List {
                first_number: list.first_number,
                items: list.items,
            }));
        }
        let blocks = self.open.pop().unwrap_or_default();
        match (tag, self.lists.last_mut()) {
            (TagEnd::Item, Some(list)) => list.items.push(blocks),
            _ => self.block(Block::Group(Group::Quote(blocks))),
        }
    }

    fn end_table_part(&mut self, tag: TagEnd) {
        match tag {
            TagEnd::TableCell => {
                let cell = mem::take(&mut self.inline);
                if let Some(row) = self.table.last_mut() {
                    row.push(cell);
                }
            }
            TagEnd::TableHead | TagEnd::TableRow => {}
            TagEnd::Table => {
                let mut rows = mem::take(&mut self.table).into_iter();
                let head = rows.next().unwrap_or_default();
                self.block(Block::Group(Group::Table {
                    head,
                    rows: rows.collect(),
                }));
            }
            _ => self.end_paragraph(),
        }
    }

    /// Closes the text collected so far as a paragraph. Blank text makes none.
    fn end_paragraph(&mut self) {
        let text = mem::take(&mut self.inline);
        if text.text.trim().is_empty() {
            return;
        }
        self.block(Block::Paragraph(text));
    }

    fn block(&mut self, block: Block) {
        if let Some(blocks) = self.open.last_mut() {
            blocks.push(block);
        }
    }
}

fn task_mark(done: bool) -> &'static str {
    if done {
        return "[x] ";
    }
    "[ ] "
}

fn code_draft(kind: &CodeBlockKind) -> CodeDraft {
    let language = match kind {
        CodeBlockKind::Fenced(info) => info.split_whitespace().next().map(str::to_owned),
        CodeBlockKind::Indented => None,
    };
    CodeDraft {
        language,
        text: String::new(),
    }
}
