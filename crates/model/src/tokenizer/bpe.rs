use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fs;
use std::ops::Range;
use std::path::Path;

use fancy_regex::Regex;
use serde::Deserialize;
use serde_json::Value;

use crate::error::{ModelError, Result};

const GPT2_BYTE_LEVEL_REGEX: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

#[derive(Deserialize)]
struct RawTokenizer {
    #[serde(default)]
    added_tokens: Vec<RawAddedToken>,
    #[serde(default)]
    pre_tokenizer: Option<Value>,
    model: RawModel,
}

#[derive(Deserialize)]
struct RawAddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
}

#[derive(Deserialize)]
struct RawModel {
    #[serde(rename = "type")]
    kind: String,
    vocab: HashMap<String, u32>,
    #[serde(default)]
    merges: Vec<RawMerge>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawMerge {
    Joined(String),
    Pair(String, String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SplitBehavior {
    Removed,
    Isolated,
    MergedWithPrevious,
    MergedWithNext,
    Contiguous,
}

enum PreTokenizerStep {
    SplitRegex {
        regex: Regex,
        behavior: SplitBehavior,
        invert: bool,
    },
    SplitLiteral {
        literal: String,
        behavior: SplitBehavior,
        invert: bool,
    },
    ByteLevel {
        add_prefix_space: bool,
        regex: Option<Regex>,
    },
}

pub(crate) struct BpeModel {
    id_to_piece: Vec<Option<String>>,
    merges: HashMap<(usize, usize), Merge>,
    special_tokens: [Vec<(String, u32)>; 256],
    pub(super) max_special_token_bytes: usize,
    special_ids: Vec<bool>,
    pre_tokenizers: Vec<PreTokenizerStep>,
    byte_symbols: [usize; 256],
    symbol_tokens: Vec<Option<u32>>,
    char_to_byte: HashMap<char, u8>,
}

#[derive(Clone, Copy)]
struct Merge {
    rank: usize,
    symbol: usize,
}

struct Symbol {
    id: usize,
    previous: usize,
    next: usize,
}

const NO_SYMBOL: usize = usize::MAX;

#[derive(Default)]
struct BpeScratch {
    symbols: Vec<Symbol>,
    candidates: BinaryHeap<Reverse<(usize, usize, usize)>>,
    changed: Vec<usize>,
}

impl BpeModel {
    pub(crate) fn from_file(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).map_err(|source| ModelError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let raw: RawTokenizer =
            serde_json::from_slice(&bytes).map_err(|source| ModelError::Json {
                path: path.to_path_buf(),
                source,
            })?;
        if raw.model.kind != "BPE" {
            return Err(ModelError::InvalidTokenizer(format!(
                "unsupported tokenizer model type `{}` (expected BPE)",
                raw.model.kind
            )));
        }

        let pre_tokenizers = parse_pre_tokenizer(raw.pre_tokenizer.as_ref())?;
        let mut vocab = raw.model.vocab;
        let mut special_tokens: [Vec<(String, u32)>; 256] = std::array::from_fn(|_| Vec::new());
        for added in raw.added_tokens {
            vocab.entry(added.content.clone()).or_insert(added.id);
            if added.special {
                let first = added.content.as_bytes().first().copied().unwrap_or(0);
                special_tokens[first as usize].push((added.content, added.id));
            }
        }
        for bucket in &mut special_tokens {
            bucket.sort_by_key(|entry| Reverse(entry.0.len()));
        }
        let max_special_token_bytes = special_tokens
            .iter()
            .filter_map(|bucket| bucket.first().map(|(text, _)| text.len()))
            .max()
            .unwrap_or(0);

        let max_id = vocab.values().copied().max().unwrap_or(0) as usize;
        let mut id_to_piece = vec![None; max_id + 1];
        for (piece, &id) in &vocab {
            id_to_piece[id as usize] = Some(piece.clone());
        }
        let mut special_ids = vec![false; max_id + 1];
        for (_, id) in special_tokens.iter().flatten() {
            if let Some(slot) = special_ids.get_mut(*id as usize) {
                *slot = true;
            }
        }

        let (byte_to_char, char_to_byte) = build_byte_unicode_tables();
        let mut symbols = HashMap::new();
        let byte_symbols = byte_to_char.map(|ch| intern_symbol(&mut symbols, &ch.to_string()));
        let merges = parse_merges(raw.model.merges, &mut symbols)?;
        let mut symbol_tokens = vec![None; symbols.len()];
        for (piece, symbol) in symbols {
            symbol_tokens[symbol] = vocab.get(&piece).copied();
        }

        Ok(Self {
            id_to_piece,
            merges,
            special_tokens,
            max_special_token_bytes,
            special_ids,
            pre_tokenizers,
            byte_symbols,
            symbol_tokens,
            char_to_byte,
        })
    }

    pub(crate) fn special_token_id(&self, token: &str) -> Option<u32> {
        let first = token.as_bytes().first().copied().unwrap_or(0);
        self.special_tokens[first as usize]
            .iter()
            .find(|(text, _)| text == token)
            .map(|(_, id)| *id)
    }

    pub(crate) fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        self.encode_from(text, 0, &[], &mut ids, |_, _| {});
        ids
    }

    pub(super) fn encode_from(
        &self,
        text: &str,
        start: usize,
        data: &[Range<usize>],
        ids: &mut Vec<u32>,
        mut boundary: impl FnMut(usize, usize),
    ) {
        let mut scratch = BpeScratch::default();
        let mut scan = start;
        let mut plain_start = start;
        let end = text.len()..text.len();
        let range_index = data.partition_point(|range| range.end <= start);
        for range in data[range_index..].iter().chain(std::iter::once(&end)) {
            let limit = range.start.max(scan);
            while let Some((offset, len, id)) =
                self.find_next_special(&text.as_bytes()[scan..limit])
            {
                let offset = scan + offset;
                self.encode_plain(&text[plain_start..offset], &mut scratch, ids);
                ids.push(id);
                plain_start = offset + len;
                scan = plain_start;
                boundary(plain_start, ids.len());
            }
            scan = range.end;
        }
        self.encode_plain(&text[plain_start..], &mut scratch, ids);
    }

    pub(crate) fn decode(&self, tokens: &[u32], skip_special: bool) -> String {
        let mut raw = Vec::new();
        for &id in tokens {
            self.push_token_bytes(id, skip_special, &mut raw);
        }
        String::from_utf8_lossy(&raw).into_owned()
    }

    pub(crate) fn decode_stream_step(
        &self,
        pending: &mut Vec<u8>,
        token: u32,
        skip_special: bool,
    ) -> String {
        self.push_token_bytes(token, skip_special, pending);
        drain_valid_utf8_prefix(pending)
    }

    fn push_token_bytes(&self, token: u32, skip_special: bool, out: &mut Vec<u8>) {
        let idx = token as usize;
        let is_special = self.special_ids.get(idx).copied().unwrap_or(false);
        if skip_special && is_special {
            return;
        }
        let Some(piece) = self.id_to_piece.get(idx).and_then(|p| p.as_deref()) else {
            return;
        };
        if is_special {
            out.extend_from_slice(piece.as_bytes());
            return;
        }
        for ch in piece.chars() {
            if let Some(&byte) = self.char_to_byte.get(&ch) {
                out.push(byte);
            } else {
                let mut buf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
    }

    fn find_next_special(&self, bytes: &[u8]) -> Option<(usize, usize, u32)> {
        bytes.iter().enumerate().find_map(|(offset, &first)| {
            self.special_tokens[first as usize]
                .iter()
                .find(|(text, _)| !text.is_empty() && bytes[offset..].starts_with(text.as_bytes()))
                .map(|(text, id)| (offset, text.len(), *id))
        })
    }

    fn encode_plain(&self, plain: &str, scratch: &mut BpeScratch, ids: &mut Vec<u32>) {
        if plain.is_empty() {
            return;
        }
        let mut chunks = vec![Cow::Borrowed(plain)];
        for step in &self.pre_tokenizers {
            chunks = apply_pretokenizer_step(chunks, step);
        }
        if chunks.len() < 64 {
            for chunk in &chunks {
                self.encode_chunk(chunk, scratch, ids);
            }
            return;
        }

        const CACHE_ENTRIES: usize = 8_192;
        const CACHE_KEY_BYTES: usize = 64;
        let mut cached = HashMap::<&str, std::ops::Range<usize>>::new();
        for chunk in &chunks {
            if chunk.len() > CACHE_KEY_BYTES {
                self.encode_chunk(chunk, scratch, ids);
                continue;
            }
            if let Some(range) = cached.get(chunk.as_ref()) {
                ids.extend_from_within(range.clone());
                continue;
            }
            let start = ids.len();
            self.encode_chunk(chunk, scratch, ids);
            if cached.len() < CACHE_ENTRIES {
                cached.insert(chunk, start..ids.len());
            }
        }
    }

    fn encode_chunk(&self, chunk: &str, scratch: &mut BpeScratch, ids: &mut Vec<u32>) {
        scratch.symbols.clear();
        scratch
            .symbols
            .extend(chunk.bytes().enumerate().map(|(index, byte)| Symbol {
                id: self.byte_symbols[byte as usize],
                previous: index.checked_sub(1).unwrap_or(NO_SYMBOL),
                next: index + 1,
            }));
        for left in 0..scratch.symbols.len().saturating_sub(1) {
            scratch.queue_merge(&self.merges, left);
        }
        scratch.apply_merges(&self.merges);
        let mut index = 0;
        while let Some(symbol) = scratch.symbols.get(index) {
            if let Some(id) = self.symbol_tokens[symbol.id] {
                if self.special_ids[id as usize] {
                    let end = symbol.next.min(chunk.len());
                    ids.extend(chunk.as_bytes()[index..end].iter().filter_map(|&byte| {
                        self.symbol_tokens[self.byte_symbols[byte as usize]]
                            .filter(|&id| !self.special_ids[id as usize])
                    }));
                } else {
                    ids.push(id);
                }
            }
            index = symbol.next;
        }
    }
}

impl BpeScratch {
    fn queue_merge(&mut self, merges: &HashMap<(usize, usize), Merge>, left: usize) {
        if let Some(symbol) = self.symbols.get(left)
            && let Some(right) = self.symbols.get(symbol.next)
            && let Some(merge) = merges.get(&(symbol.id, right.id))
        {
            self.candidates
                .push(Reverse((merge.rank, left, symbol.next)));
        }
    }

    fn apply_merges(&mut self, merges: &HashMap<(usize, usize), Merge>) {
        while let Some(&Reverse((rank, _, _))) = self.candidates.peek() {
            while let Some(&Reverse((next_rank, left, right))) = self.candidates.peek() {
                if next_rank != rank {
                    break;
                }
                self.candidates.pop();
                self.merge_candidate(merges, rank, left, right);
            }
            while let Some(left) = self.changed.pop() {
                self.queue_merge(merges, left);
            }
        }
    }

    fn merge_candidate(
        &mut self,
        merges: &HashMap<(usize, usize), Merge>,
        rank: usize,
        left: usize,
        right: usize,
    ) {
        if self.symbols[left].next != right {
            return;
        }
        let pair = (self.symbols[left].id, self.symbols[right].id);
        let Some(merge) = merges.get(&pair).filter(|merge| merge.rank == rank) else {
            return;
        };
        let previous = self.symbols[left].previous;
        let next = self.symbols[right].next;
        self.symbols[left].id = merge.symbol;
        self.symbols[left].next = next;
        self.symbols[right].next = NO_SYMBOL;
        if let Some(symbol) = self.symbols.get_mut(next) {
            symbol.previous = left;
        }
        self.changed.extend([previous, left]);
    }
}

fn parse_pre_tokenizer(raw: Option<&Value>) -> Result<Vec<PreTokenizerStep>> {
    let Some(val) = raw else {
        let regex = Regex::new(GPT2_BYTE_LEVEL_REGEX).map_err(|e| {
            ModelError::InvalidTokenizer(format!("default GPT-2 regex compile failed: {e}"))
        })?;
        return Ok(vec![PreTokenizerStep::ByteLevel {
            add_prefix_space: false,
            regex: Some(regex),
        }]);
    };
    let mut steps = Vec::new();
    collect_pretokenizer_steps(val, &mut steps)?;
    Ok(steps)
}

fn collect_pretokenizer_steps(val: &Value, out: &mut Vec<PreTokenizerStep>) -> Result<()> {
    let Some(obj) = val.as_object() else {
        return Ok(());
    };
    match obj.get("type").and_then(Value::as_str) {
        Some("Sequence") => {
            if let Some(arr) = obj.get("pretokenizers").and_then(Value::as_array) {
                for item in arr {
                    collect_pretokenizer_steps(item, out)?;
                }
            }
        }
        Some("Split") => {
            let behavior = match obj
                .get("behavior")
                .and_then(Value::as_str)
                .unwrap_or("Removed")
            {
                "Removed" => SplitBehavior::Removed,
                "Isolated" => SplitBehavior::Isolated,
                "MergedWithPrevious" => SplitBehavior::MergedWithPrevious,
                "MergedWithNext" => SplitBehavior::MergedWithNext,
                "Contiguous" => SplitBehavior::Contiguous,
                other => {
                    return Err(ModelError::InvalidTokenizer(format!(
                        "unsupported Split pre_tokenizer behavior `{other}`"
                    )));
                }
            };
            let invert = obj.get("invert").and_then(Value::as_bool).unwrap_or(false);
            if let Some(pat) = obj
                .get("pattern")
                .and_then(|p| p.get("Regex"))
                .and_then(Value::as_str)
            {
                let regex = Regex::new(pat).map_err(|e| {
                    ModelError::InvalidTokenizer(format!(
                        "invalid Split pre_tokenizer regex `{pat}`: {e}"
                    ))
                })?;
                out.push(PreTokenizerStep::SplitRegex {
                    regex,
                    behavior,
                    invert,
                });
            } else if let Some(lit) = obj
                .get("pattern")
                .and_then(|p| p.get("String"))
                .and_then(Value::as_str)
            {
                out.push(PreTokenizerStep::SplitLiteral {
                    literal: lit.to_owned(),
                    behavior,
                    invert,
                });
            }
        }
        Some("ByteLevel") => {
            let add_prefix_space = obj
                .get("add_prefix_space")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let use_regex = obj
                .get("use_regex")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let regex = if use_regex {
                Some(Regex::new(GPT2_BYTE_LEVEL_REGEX).map_err(|e| {
                    ModelError::InvalidTokenizer(format!("GPT-2 regex compile failed: {e}"))
                })?)
            } else {
                None
            };
            out.push(PreTokenizerStep::ByteLevel {
                add_prefix_space,
                regex,
            });
        }
        _ => {}
    }
    Ok(())
}

fn apply_pretokenizer_step<'a>(
    chunks: Vec<Cow<'a, str>>,
    step: &PreTokenizerStep,
) -> Vec<Cow<'a, str>> {
    let mut out = Vec::with_capacity(chunks.len());
    let mut spans = Vec::new();
    match step {
        PreTokenizerStep::SplitRegex {
            regex,
            behavior,
            invert,
        } => {
            for chunk in chunks {
                let matches = regex
                    .find_iter(&chunk)
                    .flatten()
                    .filter(|m| m.start() < m.end())
                    .map(|m| (m.start(), m.end()));
                emit_split_segments(
                    chunk.len(),
                    matches,
                    *behavior,
                    *invert,
                    &mut spans,
                    &mut out,
                    |start, end| slice_chunk(&chunk, start, end),
                );
            }
        }
        PreTokenizerStep::SplitLiteral {
            literal,
            behavior,
            invert,
        } => {
            if literal.is_empty() {
                return chunks;
            }
            for chunk in chunks {
                let matches = chunk
                    .match_indices(literal.as_str())
                    .map(|(s, m)| (s, s + m.len()));
                emit_split_segments(
                    chunk.len(),
                    matches,
                    *behavior,
                    *invert,
                    &mut spans,
                    &mut out,
                    |start, end| slice_chunk(&chunk, start, end),
                );
            }
        }
        PreTokenizerStep::ByteLevel {
            add_prefix_space,
            regex,
        } => {
            for chunk in chunks {
                if chunk.is_empty() {
                    continue;
                }
                let adjusted = if *add_prefix_space && !chunk.starts_with(' ') {
                    Cow::Owned(format!(" {chunk}"))
                } else {
                    chunk
                };
                if let Some(re) = regex {
                    for m in re.find_iter(&adjusted).flatten() {
                        if m.start() < m.end() {
                            out.push(slice_chunk(&adjusted, m.start(), m.end()));
                        }
                    }
                } else if !adjusted.is_empty() {
                    out.push(adjusted);
                }
            }
        }
    }
    out
}

fn slice_chunk<'a>(text: &Cow<'a, str>, start: usize, end: usize) -> Cow<'a, str> {
    match text {
        Cow::Borrowed(text) => Cow::Borrowed(&text[start..end]),
        Cow::Owned(text) => Cow::Owned(text[start..end].to_owned()),
    }
}

fn emit_split_segments<'a>(
    len: usize,
    matches: impl Iterator<Item = (usize, usize)>,
    behavior: SplitBehavior,
    invert: bool,
    spans: &mut Vec<(usize, usize, bool)>,
    out: &mut Vec<Cow<'a, str>>,
    slice: impl Fn(usize, usize) -> Cow<'a, str>,
) {
    spans.clear();
    let mut cursor = 0usize;
    for (s, e) in matches {
        if s > cursor {
            spans.push((cursor, s, invert));
        }
        if e > s {
            spans.push((s, e, !invert));
        }
        cursor = e;
    }
    if cursor < len {
        spans.push((cursor, len, invert));
    }

    let mut spans = spans.iter().copied().peekable();
    while let Some((start, mut end, delimiter)) = spans.next() {
        if behavior == SplitBehavior::Removed && delimiter {
            continue;
        }
        while let Some((_, next_end, _)) = spans.next_if(|&(_, _, next_delimiter)| match behavior {
            SplitBehavior::MergedWithPrevious => !delimiter && next_delimiter,
            SplitBehavior::MergedWithNext => delimiter && !next_delimiter,
            SplitBehavior::Contiguous => delimiter == next_delimiter,
            _ => false,
        }) {
            end = next_end;
            if behavior != SplitBehavior::Contiguous {
                break;
            }
        }
        out.push(slice(start, end));
    }
}

fn intern_symbol(symbols: &mut HashMap<String, usize>, piece: &str) -> usize {
    if let Some(&id) = symbols.get(piece) {
        return id;
    }
    let id = symbols.len();
    symbols.insert(piece.to_owned(), id);
    id
}

fn parse_merges(
    raw: Vec<RawMerge>,
    symbols: &mut HashMap<String, usize>,
) -> Result<HashMap<(usize, usize), Merge>> {
    let mut map = HashMap::with_capacity(raw.len());
    for (rank, entry) in raw.into_iter().enumerate() {
        let (a, b) = match &entry {
            RawMerge::Pair(a, b) => (a.as_str(), b.as_str()),
            RawMerge::Joined(line) => line.split_once(' ').ok_or_else(|| {
                ModelError::InvalidTokenizer(format!("malformed BPE merge `{line}`"))
            })?,
        };
        let pair = (intern_symbol(symbols, a), intern_symbol(symbols, b));
        let symbol = intern_symbol(symbols, &[a, b].concat());
        map.insert(pair, Merge { rank, symbol });
    }
    Ok(map)
}

fn build_byte_unicode_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    let mut extra = 0u32;
    for byte in 0u16..256 {
        let b = byte as u8;
        let printable = matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
        let code = if printable {
            u32::from(b)
        } else {
            let c = 256 + extra;
            extra += 1;
            c
        };
        let ch = char::from_u32(code).expect("valid byte-level unicode codepoint");
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, b);
    }
    (byte_to_char, char_to_byte)
}

fn drain_valid_utf8_prefix(buf: &mut Vec<u8>) -> String {
    match std::str::from_utf8(buf) {
        Ok(valid) => {
            let out = valid.to_owned();
            buf.clear();
            out
        }
        Err(err) => {
            let valid_up_to = err.valid_up_to();
            let mut out = String::from_utf8(buf.drain(..valid_up_to).collect())
                .expect("valid_up_to guarantees UTF-8");
            if let Some(bad_len) = err.error_len() {
                buf.drain(..bad_len);
                out.push('\u{FFFD}');
            }
            out
        }
    }
}
