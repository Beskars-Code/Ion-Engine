//! Native HuggingFace `tokenizer.json` byte-level BPE encoder and decoder.

use std::collections::HashMap;
use std::fs;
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
    vocab: HashMap<String, u32>,
    id_to_piece: Vec<Option<String>>,
    merges: HashMap<(String, String), usize>,
    special_tokens: Vec<(String, u32)>,
    special_ids: Vec<bool>,
    pre_tokenizers: Vec<PreTokenizerStep>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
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
        let mut special_tokens = Vec::new();
        for added in raw.added_tokens {
            vocab.entry(added.content.clone()).or_insert(added.id);
            if added.special {
                special_tokens.push((added.content, added.id));
            }
        }
        // Longest special token first prevents prefix collisions when splitting.
        special_tokens.sort_by_key(|entry| std::cmp::Reverse(entry.0.len()));

        let max_id = vocab.values().copied().max().unwrap_or(0) as usize;
        let mut id_to_piece = vec![None; max_id + 1];
        for (piece, &id) in &vocab {
            id_to_piece[id as usize] = Some(piece.clone());
        }
        let mut special_ids = vec![false; max_id + 1];
        for (_, id) in &special_tokens {
            if let Some(slot) = special_ids.get_mut(*id as usize) {
                *slot = true;
            }
        }

        let merges = parse_merges(raw.model.merges)?;
        let (byte_to_char, char_to_byte) = build_byte_unicode_tables();

        Ok(Self {
            vocab,
            id_to_piece,
            merges,
            special_tokens,
            special_ids,
            pre_tokenizers,
            byte_to_char,
            char_to_byte,
        })
    }

    pub(crate) fn special_token_id(&self, token: &str) -> Option<u32> {
        self.special_tokens
            .iter()
            .find(|(text, _)| text == token)
            .map(|(_, id)| *id)
    }

    pub(crate) fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut cursor = 0;
        while cursor < text.len() {
            if let Some((tok_len, tok_id)) = self.match_special(&text[cursor..]) {
                ids.push(tok_id);
                cursor += tok_len;
                continue;
            }
            let next_special = self.find_next_special(&text[cursor..]);
            let plain = &text[cursor..cursor + next_special];
            self.encode_plain(plain, &mut ids);
            cursor += next_special;
        }
        ids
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

    fn match_special(&self, slice: &str) -> Option<(usize, u32)> {
        self.special_tokens
            .iter()
            .find(|(text, _)| slice.starts_with(text.as_str()))
            .map(|(text, id)| (text.len(), *id))
    }

    fn find_next_special(&self, slice: &str) -> usize {
        self.special_tokens
            .iter()
            .filter_map(|(text, _)| slice.find(text.as_str()))
            .min()
            .unwrap_or(slice.len())
    }

    fn encode_plain(&self, plain: &str, ids: &mut Vec<u32>) {
        if plain.is_empty() {
            return;
        }
        let mut chunks: Vec<String> = vec![plain.to_owned()];
        for step in &self.pre_tokenizers {
            chunks = apply_pretokenizer_step(chunks, step);
        }
        if chunks.len() < 64 {
            for chunk in &chunks {
                self.encode_chunk(chunk, ids);
            }
            return;
        }

        // Borrow chunk text and reuse IDs already in the output. Keep the cache
        // local to this span and bound both its entries and the keys we hash.
        const CACHE_ENTRIES: usize = 8_192;
        const CACHE_KEY_BYTES: usize = 64;
        let mut cached = HashMap::<&str, std::ops::Range<usize>>::new();
        for chunk in &chunks {
            if chunk.len() > CACHE_KEY_BYTES {
                self.encode_chunk(chunk, ids);
                continue;
            }
            if let Some(range) = cached.get(chunk.as_str()) {
                ids.extend_from_within(range.clone());
                continue;
            }
            let start = ids.len();
            self.encode_chunk(chunk, ids);
            if cached.len() < CACHE_ENTRIES {
                cached.insert(chunk, start..ids.len());
            }
        }
    }

    fn encode_chunk(&self, chunk: &str, ids: &mut Vec<u32>) {
        let mut symbols: Vec<String> = chunk
            .as_bytes()
            .iter()
            .map(|&b| self.byte_to_char[b as usize].to_string())
            .collect();
        self.apply_bpe(&mut symbols);
        for sym in symbols {
            if let Some(&id) = self.vocab.get(&sym) {
                ids.push(id);
            }
        }
    }

    fn apply_bpe(&self, symbols: &mut Vec<String>) {
        while symbols.len() >= 2 {
            let Some((left, right)) = self.best_merge_pair(symbols) else {
                break;
            };
            merge_pair_in_place(symbols, &left, &right);
        }
    }

    fn best_merge_pair(&self, symbols: &[String]) -> Option<(String, String)> {
        let mut best: Option<(usize, &str, &str)> = None;
        for pair in symbols.windows(2) {
            let key = (pair[0].clone(), pair[1].clone());
            let Some(&rank) = self.merges.get(&key) else {
                continue;
            };
            if best.is_none_or(|(best_rank, _, _)| rank < best_rank) {
                best = Some((rank, &pair[0], &pair[1]));
            }
        }
        best.map(|(_, l, r)| (l.to_owned(), r.to_owned()))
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

fn apply_pretokenizer_step(chunks: Vec<String>, step: &PreTokenizerStep) -> Vec<String> {
    let mut out = Vec::with_capacity(chunks.len());
    match step {
        PreTokenizerStep::SplitRegex {
            regex,
            behavior,
            invert,
        } => {
            for chunk in chunks {
                let mut matches = Vec::new();
                for m in regex.find_iter(&chunk).flatten() {
                    if m.start() < m.end() {
                        matches.push((m.start(), m.end()));
                    }
                }
                emit_split_segments(&chunk, &matches, *behavior, *invert, &mut out);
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
                let matches: Vec<(usize, usize)> = chunk
                    .match_indices(literal.as_str())
                    .map(|(s, m)| (s, s + m.len()))
                    .collect();
                emit_split_segments(&chunk, &matches, *behavior, *invert, &mut out);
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
                    format!(" {chunk}")
                } else {
                    chunk
                };
                if let Some(re) = regex {
                    for m in re.find_iter(&adjusted).flatten() {
                        if m.start() < m.end() {
                            out.push(adjusted[m.start()..m.end()].to_owned());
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

/// Applies HuggingFace `tokenizers::SplitDelimiterBehavior` over matched spans `(start, end)`.
fn emit_split_segments(
    text: &str,
    matches: &[(usize, usize)],
    behavior: SplitBehavior,
    invert: bool,
    out: &mut Vec<String>,
) {
    // Build tagged spans: `(start, end, is_match)` covering `0..text.len()`.
    let mut spans: Vec<(usize, usize, bool)> = Vec::with_capacity(matches.len() * 2 + 1);
    let mut cursor = 0usize;
    for &(s, e) in matches {
        if s > cursor {
            spans.push((cursor, s, invert));
        }
        if e > s {
            spans.push((s, e, !invert));
        }
        cursor = e;
    }
    if cursor < text.len() {
        spans.push((cursor, text.len(), invert));
    }

    match behavior {
        SplitBehavior::Removed => {
            for (s, e, is_delim) in spans {
                if !is_delim && e > s {
                    out.push(text[s..e].to_owned());
                }
            }
        }
        SplitBehavior::Isolated => {
            for (s, e, _) in spans {
                if e > s {
                    out.push(text[s..e].to_owned());
                }
            }
        }
        SplitBehavior::MergedWithPrevious => {
            // Match HF `SplitDelimiterBehavior::MergedWithPrevious` strictly within this chunk:
            // attach a delimiter only to an immediately preceding non-delimiter in the same chunk,
            // keeping consecutive delimiters as separate splits (F19).
            let mut prev_can_merge = false;
            for (s, e, is_delim) in spans {
                if e == s {
                    continue;
                }
                if is_delim && prev_can_merge {
                    if let Some(prev) = out.last_mut() {
                        prev.push_str(&text[s..e]);
                    }
                    prev_can_merge = false;
                } else {
                    out.push(text[s..e].to_owned());
                    prev_can_merge = !is_delim;
                }
            }
        }
        SplitBehavior::MergedWithNext => {
            // Match HF `SplitDelimiterBehavior::MergedWithNext`: attach a delimiter only to an
            // immediately following non-delimiter, keeping consecutive delimiters separate (F19).
            let mut i = 0usize;
            while i < spans.len() {
                let (s, e, is_delim) = spans[i];
                if e == s {
                    i += 1;
                    continue;
                }
                if is_delim
                    && i + 1 < spans.len()
                    && !spans[i + 1].2
                    && spans[i + 1].1 > spans[i + 1].0
                {
                    let (ns, ne, _) = spans[i + 1];
                    let mut combined = String::with_capacity((e - s) + (ne - ns));
                    combined.push_str(&text[s..e]);
                    combined.push_str(&text[ns..ne]);
                    out.push(combined);
                    i += 2;
                } else {
                    out.push(text[s..e].to_owned());
                    i += 1;
                }
            }
        }
        SplitBehavior::Contiguous => {
            let mut prev_delim: Option<bool> = None;
            for (s, e, is_delim) in spans {
                if e == s {
                    continue;
                }
                if prev_delim == Some(is_delim)
                    && let Some(prev) = out.last_mut()
                {
                    prev.push_str(&text[s..e]);
                } else {
                    out.push(text[s..e].to_owned());
                    prev_delim = Some(is_delim);
                }
            }
        }
    }
}

fn merge_pair_in_place(symbols: &mut Vec<String>, left: &str, right: &str) {
    let mut merged = Vec::with_capacity(symbols.len());
    let mut i = 0;
    while i < symbols.len() {
        if i + 1 < symbols.len() && symbols[i] == left && symbols[i + 1] == right {
            merged.push(format!("{left}{right}"));
            i += 2;
        } else {
            merged.push(symbols[i].clone());
            i += 1;
        }
    }
    *symbols = merged;
}

fn parse_merges(raw: Vec<RawMerge>) -> Result<HashMap<(String, String), usize>> {
    let mut map = HashMap::with_capacity(raw.len());
    for (rank, entry) in raw.into_iter().enumerate() {
        let pair = match entry {
            RawMerge::Pair(a, b) => (a, b),
            RawMerge::Joined(line) => {
                let (a, b) = line.split_once(' ').ok_or_else(|| {
                    ModelError::InvalidTokenizer(format!("malformed BPE merge `{line}`"))
                })?;
                (a.to_owned(), b.to_owned())
            }
        };
        map.insert(pair, rank);
    }
    Ok(map)
}

/// GPT-2 / Qwen reversible byte-to-unicode table for ByteLevel BPE.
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

/// Drains the longest valid UTF-8 prefix from `buf`, leaving incomplete trailing
/// multi-byte sequences buffered for the next streamed token.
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
