use std::collections::HashMap;

use anyhow::{Context, Result};
use regex::Regex;

use crate::gguf::{GgufFile, GgufValue};

/// Token offset containing both Unicode code-point offsets and UTF-8 byte offsets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenOffset {
    /// Start index in Unicode code points (0-indexed, inclusive).
    pub char_start: usize,
    /// End index in Unicode code points (0-indexed, exclusive).
    pub char_end: usize,
    /// Start index in UTF-8 bytes (0-indexed, inclusive).
    pub byte_start: usize,
    /// End index in UTF-8 bytes (0-indexed, exclusive).
    pub byte_end: usize,
}

/// A segment of text split at special token boundaries with byte offsets.
enum Segment<'a> {
    Text(&'a str, usize),
    Special(u32, usize, usize),
}

/// A minimal byte-level BPE tokenizer.
///
/// Loads vocabulary and merges from GGUF metadata. Implements the same
/// byte-level BPE algorithm used by LLaMA, LFM2, GPT-NeoX, etc.
pub struct BpeTokenizer {
    /// Token ID → token string (may contain raw bytes as escaped sequences).
    vocab: Vec<Vec<u8>>,
    /// Token string → token ID.
    token_to_id: HashMap<Vec<u8>, u32>,
    /// Merge pairs in priority order (highest priority = lowest index).
    /// Maps (token_a, token_b) → priority rank.
    merge_ranks: HashMap<(Vec<u8>, Vec<u8>), usize>,
    /// Special token name → token ID.
    special_tokens: HashMap<String, u32>,
    /// BOS token ID.
    bos_id: Option<u32>,
    /// EOS token ID.
    eos_id: Option<u32>,
    /// GGUF `tokenizer.ggml.add_bos_token`: whether `encode_special` prepends BOS.
    add_bos: bool,
    /// GGUF `tokenizer.ggml.add_eos_token`: whether `encode_special` appends EOS.
    add_eos: bool,
    /// Chat template (Jinja2 format) if present.
    chat_template: Option<String>,
    /// Pre-compiled pretokenizer regex.
    pretokenize_re: Regex,
    /// True for the `refact` pre type (Granite 3.x/Refact/CodeShell/SmolLM;
    /// Granite 4.x is `dbrx` on the LLAMA3 arm and does not set this), where
    /// llama.cpp keeps a digit following a whitespace run bare. The `\s+(?!\S)`
    /// emulation in `pretokenize` must then NOT donate a trailing space to that
    /// digit.
    ///
    /// Keyed on the pre type, not on the bare-`\p{N}` digit shape: `qwen2`
    /// (`\p{N}`) and LLAMA3 (`\p{N}{1,3}`) also lack the leading ` ?` that only
    /// `gpt2`'s ` ?\p{N}+` carries, yet both leave this false. Confirmed right
    /// for LLAMA3, whose token IDs match the reference tokenizer on
    /// whitespace-run-before-digit inputs; `qwen2` is unverified either way.
    digits_split_bare: bool,
    /// GPT-2 byte→unicode mapping (computed once, used in encode).
    byte_to_unicode: [char; 256],
    /// GPT-2 unicode→byte mapping (computed once, used in decode).
    unicode_to_byte: HashMap<char, u8>,
}

impl BpeTokenizer {
    /// Load a tokenizer from GGUF metadata.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        // Extract vocabulary tokens
        let tokens = gguf
            .get_string_array("tokenizer.ggml.tokens")
            .context("missing tokenizer.ggml.tokens")?;

        let vocab_size = tokens.len();

        // Build vocab and reverse mapping
        let mut vocab: Vec<Vec<u8>> = Vec::with_capacity(vocab_size);
        let mut token_to_id: HashMap<Vec<u8>, u32> = HashMap::with_capacity(vocab_size);

        for (id, token_str) in tokens.iter().enumerate() {
            let token_bytes = unescape_token(token_str);
            token_to_id.insert(token_bytes.clone(), id as u32);
            vocab.push(token_bytes);
        }

        // Extract merge rules
        let mut merge_ranks: HashMap<(Vec<u8>, Vec<u8>), usize> = HashMap::new();

        if let Some(merges) = gguf.get_string_array("tokenizer.ggml.merges") {
            for (rank, merge_str) in merges.iter().enumerate() {
                // Each merge is "token_a token_b" separated by a space
                if let Some((a, b)) = merge_str.split_once(' ') {
                    let a_bytes = unescape_token(a);
                    let b_bytes = unescape_token(b);
                    merge_ranks.insert((a_bytes, b_bytes), rank);
                }
            }
        }

        // Extract special tokens
        let mut special_tokens = HashMap::new();

        // Check for token type array to identify special tokens
        if let Some(GgufValue::Array(types)) = gguf.metadata.get("tokenizer.ggml.token_type") {
            for (id, type_val) in types.iter().enumerate() {
                if let GgufValue::I32(t) = type_val {
                    // Type 3 = control token, Type 4 = user-defined special
                    if (*t == 3 || *t == 4) && id < vocab_size {
                        let token_str = &tokens[id];
                        special_tokens.insert(token_str.to_string(), id as u32);
                    }
                }
            }
        }

        // Extract BOS/EOS token IDs
        let bos_id = gguf.get_u32("tokenizer.ggml.bos_token_id");
        let eos_id = gguf.get_u32("tokenizer.ggml.eos_token_id");

        // Whether `encode_special` should add BOS/EOS. Absent keys default to
        // `false`, matching llama.cpp's default for BPE-family tokenizers (the
        // only family cera implements).
        let add_bos = gguf
            .get_bool("tokenizer.ggml.add_bos_token")
            .unwrap_or(false);
        let add_eos = gguf
            .get_bool("tokenizer.ggml.add_eos_token")
            .unwrap_or(false);

        // Extract chat template. Pre-strip Jinja2 `{% generation %}`
        // / `{% endgeneration %}` block markers at load time so the
        // stored template is already minijinja-compatible — saves
        // re-running the regex on every render. The block is a
        // training-time loss-masking marker that's a no-op at
        // inference; see `strip_generation_markers` for details.
        let chat_template = gguf
            .get_str("tokenizer.chat_template")
            .map(|raw| strip_generation_markers(raw).into_owned());

        // Select pretokenizer based on model type
        let pre_type = gguf
            .get_str("tokenizer.ggml.pre")
            .or_else(|| match gguf.architecture()? {
                "mistral3" | "ministral3" => Some("tekken"),
                "phi3" | "phi" => Some("gpt2"),
                "bailingmoe3" | "bailingmoe" | "bailingmoe2" => Some("bailingmoe"),
                _ => None,
            })
            .unwrap_or("gpt2");
        let pretokenize_re = build_pretokenize_regex(pre_type);
        let digits_split_bare = matches!(pre_type, "refact" | "smollm");
        let byte_to_unicode = build_byte_to_unicode();
        let unicode_to_byte = build_unicode_to_byte();

        Ok(BpeTokenizer {
            vocab,
            token_to_id,
            merge_ranks,
            special_tokens,
            bos_id,
            eos_id,
            add_bos,
            add_eos,
            chat_template,
            pretokenize_re,
            digits_split_bare,
            byte_to_unicode,
            unicode_to_byte,
        })
    }

    /// Construct a tokenizer from a raw vocabulary list.
    pub fn from_vocab(vocab: Vec<Vec<u8>>) -> Self {
        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (id, token_bytes) in vocab.iter().enumerate() {
            token_to_id.insert(token_bytes.clone(), id as u32);
        }
        BpeTokenizer {
            vocab,
            token_to_id,
            merge_ranks: HashMap::new(),
            special_tokens: HashMap::new(),
            bos_id: None,
            eos_id: None,
            add_bos: false,
            add_eos: false,
            chat_template: None,
            pretokenize_re: build_pretokenize_regex("gpt2"),
            digits_split_bare: false,
            byte_to_unicode: build_byte_to_unicode(),
            unicode_to_byte: build_unicode_to_byte(),
        }
    }

    /// Encode text into token IDs using byte-level BPE with pretokenization.
    ///
    /// The text is first split into chunks using a regex pattern (matching
    /// llama.cpp's LLAMA3 pretokenizer, which is used for LFM2 models).
    /// BPE merges are then applied within each chunk independently.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return vec![];
        }

        // First, split text at special token boundaries.
        // Special tokens (e.g., <|im_start|>, <|im_end|>) are emitted as single
        // token IDs; the text segments between them are BPE-encoded normally.
        let segments = self.split_special_tokens(text);
        let mut result = Vec::new();
        for segment in &segments {
            match *segment {
                Segment::Special(id, _, _) => result.push(id),
                Segment::Text(s, _) => {
                    for chunk in self.pretokenize(s) {
                        result.extend(self.bpe_encode_chunk(chunk));
                    }
                }
            }
        }
        result
    }

    #[cfg(test)]
    pub(crate) fn new_for_testing(
        vocab: Vec<Vec<u8>>,
        token_to_id: HashMap<Vec<u8>, u32>,
        merge_ranks: HashMap<(Vec<u8>, Vec<u8>), usize>,
    ) -> Self {
        let b2u = build_byte_to_unicode();
        let mut u2b = HashMap::new();
        for (b, &c) in b2u.iter().enumerate() {
            u2b.insert(c, b as u8);
        }
        Self {
            vocab,
            token_to_id,
            merge_ranks,
            special_tokens: HashMap::new(),
            bos_id: None,
            eos_id: None,
            add_bos: false,
            add_eos: false,
            chat_template: None,
            pretokenize_re: build_pretokenize_regex("default"),
            digits_split_bare: false,
            byte_to_unicode: b2u,
            unicode_to_byte: u2b,
        }
    }

    #[cfg(test)]
    pub(crate) fn with_special_tokens_for_testing(
        mut self,
        bos_id: Option<u32>,
        eos_id: Option<u32>,
        add_bos: bool,
        add_eos: bool,
    ) -> Self {
        self.bos_id = bos_id;
        self.eos_id = eos_id;
        self.add_bos = add_bos;
        self.add_eos = add_eos;
        self
    }

    /// Register literal special tokens (text, id) so `encode` returns the id for each, as a vocabulary's
    /// `<|...|>` control tokens do.
    #[cfg(all(test, feature = "vl-preprocess"))]
    pub(crate) fn with_special_texts_for_testing(mut self, specials: &[(&str, u32)]) -> Self {
        for &(text, id) in specials {
            self.special_tokens.insert(text.to_string(), id);
        }
        self
    }

    /// Encode text, optionally adding the model's special BOS/EOS markers —
    /// the analog of llama.cpp's `llama_tokenize(..., add_special)`.
    ///
    /// With `add_special == true`, BOS is prepended when the GGUF declares
    /// `tokenizer.ggml.add_bos_token` (and a BOS id exists), and EOS is
    /// appended when it declares `tokenizer.ggml.add_eos_token` — so token
    /// counts match llama.cpp for the same text. With `add_special == false`
    /// this is exactly [`Self::encode`].
    ///
    /// Note this is orthogonal to chat templating: templates render their own
    /// special markers in the text, so template-rendered prompts should keep
    /// using plain `encode` (or pass `add_special = false`).
    pub fn encode_special(&self, text: &str, add_special: bool) -> Vec<u32> {
        let bos = if add_special && self.add_bos {
            self.bos_id
        } else {
            None
        };
        let eos = if add_special && self.add_eos {
            self.eos_id
        } else {
            None
        };
        // Common case (and `add_special == false`): no markers to add, so
        // return `encode`'s Vec by move — no extra allocation or copy.
        if bos.is_none() && eos.is_none() {
            return self.encode(text);
        }
        // Build with exact capacity and append the encoded tokens once —
        // avoids the O(n) `insert(0, bos)` memmove. `Option` iterates as 0/1
        // items, so `extend` prepends/appends the marker when present.
        let encoded = self.encode(text);
        let mut result =
            Vec::with_capacity(encoded.len() + bos.is_some() as usize + eos.is_some() as usize);
        result.extend(bos);
        result.extend_from_slice(&encoded);
        result.extend(eos);
        result
    }

    /// Encode text into token IDs and token offsets.
    ///
    /// Offsets provide both Unicode code-point boundaries (for string slicing)
    /// and UTF-8 byte boundaries (for byte slice safety).
    pub fn encode_with_offsets(&self, text: &str) -> (Vec<u32>, Vec<TokenOffset>) {
        if text.is_empty() {
            return (vec![], vec![]);
        }

        // Build monotonic byte -> char mapping tables for start and end boundaries
        let total_chars = text.chars().count();
        let mut byte_start_to_char = vec![0usize; text.len() + 1];
        let mut byte_end_to_char = vec![0usize; text.len() + 1];

        for (char_idx, (byte_pos, ch)) in text.char_indices().enumerate() {
            let ch_len = ch.len_utf8();
            for b in 0..ch_len {
                byte_start_to_char[byte_pos + b] = char_idx;
                byte_end_to_char[byte_pos + b + 1] = char_idx + 1;
            }
        }
        byte_start_to_char[text.len()] = total_chars;
        byte_end_to_char[text.len()] = total_chars;

        let segments = self.split_special_tokens(text);
        let mut token_ids = Vec::new();
        let mut offsets = Vec::new();

        for segment in &segments {
            match *segment {
                Segment::Special(id, b_start, b_end) => {
                    token_ids.push(id);
                    offsets.push(TokenOffset {
                        char_start: byte_start_to_char[b_start],
                        char_end: byte_end_to_char[b_end],
                        byte_start: b_start,
                        byte_end: b_end,
                    });
                }
                Segment::Text(s, seg_b_start) => {
                    for (chunk, chunk_b_start, _) in self.pretokenize_ranges(s) {
                        let (chunk_ids, byte_lens) = self.bpe_encode_chunk_with_byte_lens(chunk);
                        let mut curr_byte = seg_b_start + chunk_b_start;
                        for (tok_id, b_len) in chunk_ids.into_iter().zip(byte_lens) {
                            let next_byte = curr_byte + b_len;
                            token_ids.push(tok_id);
                            offsets.push(TokenOffset {
                                char_start: byte_start_to_char[curr_byte],
                                char_end: byte_end_to_char[next_byte],
                                byte_start: curr_byte,
                                byte_end: next_byte,
                            });
                            curr_byte = next_byte;
                        }
                    }
                }
            }
        }

        (token_ids, offsets)
    }

    /// Like `encode_with_offsets`, but optionally prepends BOS or appends EOS.
    ///
    /// Special marker tokens receive zero-length offsets: (0, 0) for BOS
    /// and (len, len) for EOS.
    pub fn encode_special_with_offsets(
        &self,
        text: &str,
        add_special: bool,
    ) -> (Vec<u32>, Vec<TokenOffset>) {
        let (tokens, offsets) = self.encode_with_offsets(text);
        let bos = if add_special && self.add_bos {
            self.bos_id
        } else {
            None
        };
        let eos = if add_special && self.add_eos {
            self.eos_id
        } else {
            None
        };

        if bos.is_none() && eos.is_none() {
            return (tokens, offsets);
        }

        let cap = tokens.len() + bos.is_some() as usize + eos.is_some() as usize;
        let mut out_tokens = Vec::with_capacity(cap);
        let mut out_offsets = Vec::with_capacity(cap);

        if let Some(b) = bos {
            out_tokens.push(b);
            out_offsets.push(TokenOffset {
                char_start: 0,
                char_end: 0,
                byte_start: 0,
                byte_end: 0,
            });
        }

        out_tokens.extend(tokens);
        out_offsets.extend(offsets);

        if let Some(e) = eos {
            let total_chars = text.chars().count();
            let total_bytes = text.len();
            out_tokens.push(e);
            out_offsets.push(TokenOffset {
                char_start: total_chars,
                char_end: total_chars,
                byte_start: total_bytes,
                byte_end: total_bytes,
            });
        }

        (out_tokens, out_offsets)
    }

    /// Pretokenize a text segment into chunks, applying the regex split plus the
    /// `\s+(?!\S)` whitespace-donation the `regex` crate can't express directly.
    /// Returns the chunk slice and its [start, end) byte offsets relative to `s`.
    fn pretokenize_ranges<'a>(&self, s: &'a str) -> Vec<(&'a str, usize, usize)> {
        let mut ranges: Vec<(usize, usize)> = self
            .pretokenize_re
            .find_iter(s)
            .map(|m| (m.start(), m.end()))
            .collect();
        // The LLAMA3 family claims a whitespace run that ends in a newline whole
        // with `\s*[\r\n]+`; the GPT-2 family (gpt2, refact, smollm) has no such
        // arm, so `\s+(?!\S)` splits the run before its last character there.
        let newline_arm = self.pretokenize_re.as_str().contains(r"[\r\n]+");
        let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len() + 1);
        for i in 0..ranges.len() {
            let (a, b) = ranges[i];
            // Whitespace runs are ASCII, so the last char is one byte — `b - 1`
            // is a valid boundary.
            let is_ws_run = b - a >= 2 && s.as_bytes()[a..b].iter().all(u8::is_ascii_whitespace);
            let last = s.as_bytes()[b - 1];
            let next_char = s[b..].chars().next();
            let next_non_ws = next_char.is_some_and(|c| !c.is_whitespace());
            // REFACT keeps digits bare, so don't donate a space to a following
            // digit. Every other pre type does take it, which is a fact about
            // the flag rather than about the regexes (only `gpt2` has a
            // space-absorbing ` ?\p{N}+`); see `digits_split_bare`.
            let next_takes_space =
                !(self.digits_split_bare && next_char.is_some_and(char::is_numeric));
            if is_ws_run && next_non_ws && next_takes_space && i + 1 < ranges.len() {
                if matches!(last, b' ' | b'\t') {
                    // Hand the trailing space/tab to the next chunk.
                    out.push((a, b - 1));
                    ranges[i + 1].0 = b - 1;
                    continue;
                } else if matches!(last, b'\n' | b'\r') && !newline_arm {
                    // Nothing absorbs a newline (those arms lead with a plain
                    // space only), so the run minus its last character is one
                    // chunk and that character is another.
                    out.push((a, b - 1));
                    out.push((b - 1, b));
                    continue;
                }
            }
            out.push((a, b));
        }
        out.into_iter().map(|(a, b)| (&s[a..b], a, b)).collect()
    }

    fn pretokenize<'a>(&self, s: &'a str) -> Vec<&'a str> {
        self.pretokenize_ranges(s)
            .into_iter()
            .map(|(chunk, _, _)| chunk)
            .collect()
    }

    /// Split text at special token boundaries, returning alternating
    /// text segments and special token IDs with their byte offsets.
    fn split_special_tokens<'a>(&self, text: &'a str) -> Vec<Segment<'a>> {
        if self.special_tokens.is_empty() {
            return vec![Segment::Text(text, 0)];
        }

        let mut segments = Vec::new();
        let mut remaining = text;
        let mut current_offset = 0;

        while !remaining.is_empty() {
            // Find the earliest special token in the remaining text.
            let mut best: Option<(usize, usize, u32)> = None; // (start, end, id)
            for (tok_str, &tok_id) in &self.special_tokens {
                if let Some(pos) = remaining.find(tok_str.as_str()) {
                    let end = pos + tok_str.len();
                    if best.is_none()
                        || pos < best.unwrap().0
                        || (pos == best.unwrap().0 && end > best.unwrap().1)
                    {
                        best = Some((pos, end, tok_id));
                    }
                }
            }

            match best {
                Some((start, end, id)) => {
                    if start > 0 {
                        segments.push(Segment::Text(&remaining[..start], current_offset));
                    }
                    segments.push(Segment::Special(
                        id,
                        current_offset + start,
                        current_offset + end,
                    ));
                    current_offset += end;
                    remaining = &remaining[end..];
                }
                None => {
                    segments.push(Segment::Text(remaining, current_offset));
                    break;
                }
            }
        }

        segments
    }

    /// Apply BPE to a single pretokenized chunk, returning token IDs and
    /// the original UTF-8 byte width of each token in `chunk`.
    fn bpe_encode_chunk_with_byte_lens(&self, chunk: &str) -> (Vec<u32>, Vec<usize>) {
        if chunk.is_empty() {
            return (vec![], vec![]);
        }

        // Convert each raw byte through the GPT-2 byte-to-unicode mapping,
        // then split into individual unicode characters. This ensures space (0x20)
        // becomes Ġ (U+0120), matching how vocab tokens are stored.
        let unicode_str = bytes_to_gpt2_unicode(chunk.as_bytes(), &self.byte_to_unicode);

        if let Some(&id) = self.token_to_id.get(unicode_str.as_bytes()) {
            return (vec![id], vec![chunk.len()]);
        }

        // Each mapped unicode character becomes an initial BPE symbol.
        // Because bytes_to_gpt2_unicode maps 1 byte -> 1 char, each initial
        // token corresponds to exactly 1 byte in chunk.as_bytes().
        let mut tokens: Vec<Vec<u8>> = unicode_str
            .chars()
            .map(|c| {
                let mut buf = [0u8; 4];
                let s = c.encode_utf8(&mut buf);
                s.as_bytes().to_vec()
            })
            .collect();

        let mut token_byte_lens = vec![1usize; tokens.len()];

        // Repeatedly merge the highest-priority pair
        loop {
            if tokens.len() < 2 {
                break;
            }

            let mut best_rank = usize::MAX;
            let mut best_idx = 0;

            for i in 0..tokens.len() - 1 {
                let pair = (tokens[i].clone(), tokens[i + 1].clone());
                if let Some(&rank) = self.merge_ranks.get(&pair)
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_idx = i;
                }
            }

            if best_rank == usize::MAX {
                break;
            }

            let merged = [tokens[best_idx].as_slice(), tokens[best_idx + 1].as_slice()].concat();
            tokens[best_idx] = merged;
            tokens.remove(best_idx + 1);

            token_byte_lens[best_idx] += token_byte_lens[best_idx + 1];
            token_byte_lens.remove(best_idx + 1);
        }

        // Convert token byte sequences to IDs
        let ids = tokens
            .iter()
            .map(|t| self.token_to_id.get(t).copied().unwrap_or(0))
            .collect();

        (ids, token_byte_lens)
    }

    /// Apply BPE to a single pretokenized chunk.
    fn bpe_encode_chunk(&self, chunk: &str) -> Vec<u32> {
        self.bpe_encode_chunk_with_byte_lens(chunk).0
    }

    /// Decode token IDs back to a string.
    ///
    /// Reverses the GPT-2 byte-to-unicode mapping: collects the unicode chars
    /// from each token's vocab entry, maps them back to raw bytes, then
    /// interprets the result as UTF-8.
    pub fn decode(&self, token_ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(token_ids)).into_owned()
    }

    /// Decode `token_ids` to their raw byte sequence, without the lossy UTF-8
    /// conversion that [`Self::decode`] applies. A single multi-byte character
    /// can span several byte-fallback tokens (e.g. an emoji as `<0xE2><0x80>…`),
    /// so streaming callers should accumulate these bytes and only convert
    /// complete UTF-8 prefixes — converting one token at a time would turn each
    /// fragment into a U+FFFD replacement char.
    pub fn decode_bytes(&self, token_ids: &[u32]) -> Vec<u8> {
        let mut raw_bytes = Vec::new();
        for &id in token_ids {
            if let Some(token_bytes) = self.vocab.get(id as usize) {
                // Try to parse as UTF-8 and reverse the GPT-2 byte-to-unicode mapping.
                // For raw byte tokens (e.g., <0x80> → [0x80], not valid UTF-8),
                // emit the bytes directly — they're already the raw values we want.
                match std::str::from_utf8(token_bytes) {
                    Ok(s) => {
                        for ch in s.chars() {
                            if let Some(&b) = self.unicode_to_byte.get(&ch) {
                                raw_bytes.push(b);
                            } else {
                                let mut buf = [0u8; 4];
                                let encoded = ch.encode_utf8(&mut buf);
                                raw_bytes.extend_from_slice(encoded.as_bytes());
                            }
                        }
                    }
                    Err(_) => {
                        // Non-UTF-8 token (raw byte token) — emit as-is
                        raw_bytes.extend_from_slice(token_bytes);
                    }
                }
            }
        }
        raw_bytes
    }

    /// Vocabulary size.
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// BOS token ID.
    pub fn bos_token(&self) -> Option<u32> {
        self.bos_id
    }

    /// EOS token ID.
    pub fn eos_token(&self) -> Option<u32> {
        self.eos_id
    }

    /// GGUF `tokenizer.ggml.add_bos_token` — whether [`Self::encode_special`]
    /// prepends BOS. `false` when the key is absent.
    pub fn add_bos_token(&self) -> bool {
        self.add_bos
    }

    /// GGUF `tokenizer.ggml.add_eos_token` — whether [`Self::encode_special`]
    /// appends EOS. `false` when the key is absent.
    pub fn add_eos_token(&self) -> bool {
        self.add_eos
    }

    /// Get the chat template string if present.
    pub fn chat_template(&self) -> Option<&str> {
        self.chat_template.as_deref()
    }

    /// Look up a special token by name.
    pub fn special_token_id(&self, name: &str) -> Option<u32> {
        self.special_tokens.get(name).copied()
    }

    /// Look up a token ID by its exact text representation in vocabulary or special tokens.
    pub fn token_to_id(&self, text: &str) -> Option<u32> {
        self.special_tokens
            .get(text)
            .copied()
            .or_else(|| self.token_to_id.get(text.as_bytes()).copied())
    }

    /// `text` with every registered delimiter-shaped special spelling defused, so that
    /// [`Self::encode`] reads it as plain text: a `¦` goes after the spelling's first character
    /// (`<image>` becomes `<¦image>`). Use it on text a caller supplies that is spliced into a
    /// prompt whose own delimiters must stay the only special tokens. A spelling that starts with a
    /// letter or digit is a word (some vocabularies register `python` as a control token) and is
    /// left alone, so ordinary text encodes as the vocabulary encodes it. Spellings that overlap
    /// are each defused.
    pub fn defuse_special_tokens(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut rest = text;
        while let Some(first) = rest.chars().next() {
            out.push(first);
            // one character at a time, so a spelling that starts inside another is still seen
            // when the scan reaches it
            if self.special_tokens.keys().any(|s| {
                s.starts_with(|c: char| !c.is_alphanumeric()) && rest.starts_with(s.as_str())
            }) {
                out.push('¦');
            }
            rest = &rest[first.len_utf8()..];
        }
        out
    }

    /// Check if a token ID is a special/control token.
    ///
    /// Interior LFM3 XML tool-call tags (`<function=`, `</function>`,
    /// `<parameter=`, `</parameter>`) are stored as user-defined added tokens
    /// (`token_type == 4`) so `encode` splits them as single tokens, but they
    /// are syntax tokens inside `<tool_call>...</tool_call>` rather than outer
    /// control delimiters and must remain unmasked during grammar-constrained
    /// decoding.
    pub fn is_special_token(&self, id: u32) -> bool {
        self.special_tokens.iter().any(|(name, &v)| {
            v == id
                && !matches!(
                    name.as_str(),
                    "<function=" | "</function>" | "<parameter=" | "</parameter>"
                )
        })
    }

    /// Raw output bytes a single token contributes to the decoded stream.
    ///
    /// This is the per-token slice of [`decode`](Self::decode): valid-UTF-8 tokens have
    /// the GPT-2 `unicode_to_byte` mapping reversed (e.g. `Ġ` → space). Byte-fallback
    /// tokens — written in GGUF as the escape `<0xHH>` and already decoded to a single
    /// raw byte at load time by `unescape_token` — are stored in `vocab` as that raw
    /// byte (which on its own may not be valid UTF-8) and emitted as-is. Used by
    /// grammar-constrained decoding to test a candidate token against the grammar at the
    /// byte level — do NOT use the raw `vocab` entry, which for GPT-2/Qwen vocabs stores
    /// the *remapped* bytes. Returns an empty vec for an out-of-range id.
    pub fn token_output_bytes(&self, id: u32) -> Vec<u8> {
        let Some(token_bytes) = self.vocab.get(id as usize) else {
            return Vec::new();
        };
        match std::str::from_utf8(token_bytes) {
            Ok(s) => {
                let mut out = Vec::with_capacity(token_bytes.len());
                for ch in s.chars() {
                    if let Some(&b) = self.unicode_to_byte.get(&ch) {
                        out.push(b);
                    } else {
                        let mut buf = [0u8; 4];
                        out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
                out
            }
            Err(_) => token_bytes.clone(),
        }
    }

    /// Detect token offsets in `tokens` that correspond to semantic boundaries
    /// (e.g. turn delimiters `<|im_end|>`, `<|eot_id|>`, `</s>`, `<end_of_turn>`,
    /// tool markers `</tool_call>`, `</tool_response>`, or thinking closures `</thought>`, `</think>`).
    pub fn find_semantic_anchor_indices(
        &self,
        tokens: &[u32],
    ) -> Vec<(usize, crate::kv_cache::SemanticBoundaryKind)> {
        let mut anchors = Vec::new();
        for (i, &tok) in tokens.iter().enumerate() {
            if let Some(kind) = self.classify_boundary_token(tok) {
                // The anchor snapshot is captured *after* the boundary token (at prefix index i + 1)
                anchors.push((i + 1, kind));
            }
        }
        anchors
    }

    /// Classify whether a token ID represents a semantic boundary.
    pub fn classify_boundary_token(
        &self,
        token_id: u32,
    ) -> Option<crate::kv_cache::SemanticBoundaryKind> {
        use crate::kv_cache::SemanticBoundaryKind;
        let bytes = self.vocab.get(token_id as usize)?;
        let s = std::str::from_utf8(bytes).ok()?.trim();
        if s.is_empty() {
            return None;
        }

        // Turn boundaries
        if s == "<|im_end|>"
            || s == "<|eot_id|>"
            || s == "<|end_of_turn|>"
            || s == "<end_of_turn>"
            || s == "</s>"
            || s == "<|endoftext|>"
            || s == "[/INST]"
            || s == "<|im_start|>"
            || s == "<start_of_turn>"
            || s == "[INST]"
        {
            return Some(SemanticBoundaryKind::Turn);
        }

        // Tool boundaries
        if s == "</tool_call>"
            || s == "</tool_response>"
            || s == "</tool>"
            || s == "<tool_call>"
            || s == "<tool_response>"
            || s == "[/tool_call]"
            || s == "[tool_call]"
        {
            return Some(SemanticBoundaryKind::ToolCall);
        }

        // Thinking boundaries
        if s == "</thought>" || s == "</think>" || s == "<thought>" || s == "<think>" {
            return Some(SemanticBoundaryKind::Thinking);
        }

        // Image boundaries
        if s == "<|image_pad|>"
            || s == "<|vision_start|>"
            || s == "<|vision_end|>"
            || s == "[image]"
            || s == "<image>"
        {
            return Some(SemanticBoundaryKind::ImageTokens);
        }

        None
    }
}

// ── Chat template rendering ─────────────────────────────────────────────────

/// A chat message with role and string content. The bread-and-
/// butter shape used by every text-only call site. Multimodal
/// callers (image / audio in chat templates) use
/// [`ChatMessageMultimodal`] instead — both flow through
/// [`apply_chat_template`] which is generic over `Serialize`.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// One item in a multimodal chat message's content list. Serializes
/// to the JSON shape LFM2-VL's chat template expects:
/// `{"type": "text", "text": "..."}` / `{"type": "image"}`. The
/// template's `parse_content` macro dispatches on `item.type`.
#[derive(Debug, Clone, serde::Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum ContentItem {
    /// A plain text fragment. Rendered verbatim into the surrounding
    /// chat template position.
    Text { text: String },
    /// An image placeholder. The chat template emits the literal
    /// string `<image>` here — cera's
    /// [`crate::session::Session::append_chat_with_images`] helper
    /// later swaps each `<image>` for the
    /// `<|image_start|> + image embeddings + <|image_end|>`
    /// envelope at append time.
    Image,
}

/// A chat message whose content is a list of typed items (text +
/// image). Use this shape when at least one message in the
/// conversation includes an image; for text-only conversations
/// [`ChatMessage`] is simpler. Both serialize to a Jinja2 context
/// the same chat template understands — the template's
/// `parse_content` macro branches on whether `content is string`.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ChatMessageMultimodal {
    pub role: String,
    pub content: Vec<ContentItem>,
}

/// PCM audio input buffer.
#[derive(Debug, Clone)]
pub struct AudioInput {
    pub pcm: Vec<f32>,
    pub sample_rate: u32,
}

/// User-facing multimodal input envelope.
#[derive(Debug, Clone, Default)]
pub struct UserMessage {
    pub text: Option<String>,
    pub images: Vec<Vec<u8>>,
    pub audio: Option<AudioInput>,
}

/// Render a chat template using minijinja.
///
/// The template is a Jinja2 template from the GGUF metadata.
/// Variables available: `messages` (array of {role, content}),
/// `bos_token`, `eos_token`, `add_generation_prompt`.
///
/// Generic over the message element type so both
/// [`ChatMessage`] (string content) and [`ChatMessageMultimodal`]
/// (list-of-items content) work without per-shape branching here —
/// the chat template itself dispatches on whether `content` is a
/// string or a list.
///
/// For tool calling, use [`apply_chat_template_with_tools`], which also passes
/// a `tools` array so a template's `{% if tools %}` branch renders.
pub fn apply_chat_template<M: serde::Serialize>(
    tokenizer: &BpeTokenizer,
    messages: &[M],
    add_generation_prompt: bool,
) -> Result<String> {
    apply_chat_template_with_tools(tokenizer, messages, &[], add_generation_prompt)
}

/// Like [`apply_chat_template`], but also exposes a `tools` array to the
/// template so tool-trained models render their tool-definition block.
///
/// `tools` serializes to the OpenAI "function" JSON shape
/// (`{name, description, parameters}`); tool-trained templates iterate it
/// under `{% if tools %} … {% for tool in tools %}`. An **empty** `tools`
/// slice is rendered as an empty array, which is falsy in Jinja — so passing
/// no tools is exactly equivalent to the plain [`apply_chat_template`] and
/// leaves non-tool templates untouched.
pub fn apply_chat_template_with_tools<M: serde::Serialize>(
    tokenizer: &BpeTokenizer,
    messages: &[M],
    tools: &[crate::tools::ToolDef],
    add_generation_prompt: bool,
) -> Result<String> {
    let raw_template = tokenizer
        .chat_template()
        .context("model has no chat template")?;
    let template_str = strip_generation_markers(raw_template);

    let mut env = minijinja::Environment::new();
    // Chat templates are written for Jinja2, where `messages` is a list of
    // Python dicts and `content` a Python str, so they call Python *methods*:
    // `message.get("content")`, `text.split(...)`, `args.items()`,
    // `s.strip()`. minijinja implements these as filters and has no methods at
    // all, so any template reaching one fails outright with
    // "unknown method: map has no method named get" and the model becomes
    // unusable for chat. `pycompat` routes unknown methods to Python
    // equivalents, which is exactly the gap.
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function(
        "raise_exception",
        |msg: String| -> std::result::Result<String, minijinja::Error> {
            Err(minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                msg,
            ))
        },
    );
    env.add_template("chat", &template_str)
        .context("invalid chat template")?;

    let tmpl = env.get_template("chat").unwrap();

    // Build BOS/EOS token strings for the template
    let bos_token = tokenizer
        .bos_token()
        .and_then(|id| tokenizer.vocab.get(id as usize))
        .map(|b| String::from_utf8_lossy(b).into_owned())
        .unwrap_or_default();

    let eos_token = tokenizer
        .eos_token()
        .and_then(|id| tokenizer.vocab.get(id as usize))
        .map(|b| String::from_utf8_lossy(b).into_owned())
        .unwrap_or_default();

    // A template that reads `defer_loading` (such as LFM3) needs the full `tools` list so it
    // can look up deferred tool definitions by name for a `tool_reference`, while withholding
    // `defer_loading` entries from the initial `<tools>` block itself. For any other template
    // (one that merely knows `tool_reference` parts included) the deferred tools are filtered
    // out here and `tool_reference` parts are expanded up front.
    let mut msgs_val =
        serde_json::to_value(messages).context("serializing chat messages for template")?;

    // Collect any per-message `additional_tools` into an extended lookup table (marked
    // `defer_loading = true` when not already in `tools`, so they are excluded from the
    // initial `<tools>` header and only revealed at the `tool_reference` site).
    let mut all_tools: std::borrow::Cow<'_, [crate::tools::ToolDef]> =
        std::borrow::Cow::Borrowed(tools);
    if let Some(arr) = msgs_val.as_array() {
        for msg in arr {
            if let Some(at_val) = msg.get("additional_tools")
                && let Ok(extra) =
                    serde_json::from_value::<Vec<crate::tools::ToolDef>>(at_val.clone())
            {
                for mut def in extra {
                    if !all_tools.iter().any(|t| t.name == def.name) {
                        def.defer_loading = true;
                        all_tools.to_mut().push(def);
                    }
                }
            }
        }
    }

    let template_handles_deferred = template_str.contains("defer_loading");
    let visible_tools: Vec<&crate::tools::ToolDef>;
    let tools_for_ctx: Vec<&crate::tools::ToolDef> = if template_handles_deferred {
        all_tools.iter().collect()
    } else {
        visible_tools = all_tools.iter().filter(|t| !t.defer_loading).collect();
        visible_tools
    };

    let tools_val =
        serde_json::to_value(&tools_for_ctx).context("serializing tools for template")?;

    if template_handles_deferred && template_str.contains("tool_reference") {
        // Normalize string-serialized `tool_reference` JSON in `role == "tool"` messages
        // (such as from `ChatMessage`) so the template's structured `content` loop runs.
        if let Some(arr) = msgs_val.as_array_mut() {
            for msg in arr {
                let Some(obj) = msg.as_object_mut() else {
                    continue;
                };
                if obj.get("role").and_then(|r| r.as_str()) != Some("tool") {
                    continue;
                }
                if let Some(serde_json::Value::String(s)) = obj.get("content")
                    && let Some(parts) = crate::tools::lenient_tool_content_parts(s)
                    && let Ok(parts_val) = serde_json::to_value(&parts)
                {
                    obj.insert("content".to_string(), parts_val);
                }
            }
        }
        let ctx = minijinja::context! {
            messages => minijinja::value::Serde(&msgs_val),
            tools => minijinja::value::Serde(&tools_val),
            bos_token => bos_token,
            eos_token => eos_token,
            add_generation_prompt => add_generation_prompt,
        };
        tmpl.render(ctx).context("rendering chat template")
    } else {
        expand_tool_references_in_messages(&mut msgs_val, &all_tools)?;
        let ctx = minijinja::context! {
            messages => minijinja::value::Serde(&msgs_val),
            tools => minijinja::value::Serde(&tools_val),
            bos_token => bos_token,
            eos_token => eos_token,
            add_generation_prompt => add_generation_prompt,
        };
        tmpl.render(ctx).context("rendering chat template")
    }
}

/// For templates that do not have a built-in `tool_reference` macro, expand any
/// `tool_reference` content parts in `role == "tool"` messages into an
/// `<additional_tools>\n...\n</additional_tools>` block using `tools`.
fn expand_tool_references_in_messages(
    msgs_val: &mut serde_json::Value,
    tools: &[crate::tools::ToolDef],
) -> Result<()> {
    let Some(arr) = msgs_val.as_array_mut() else {
        return Ok(());
    };
    for msg in arr {
        let Some(obj) = msg.as_object_mut() else {
            continue;
        };
        if obj.get("role").and_then(|r| r.as_str()) != Some("tool") {
            continue;
        }
        let Some(content_val) = obj.get("content") else {
            continue;
        };
        // a tool's own output: content that cannot be read as parts stays as the model's
        // context verbatim instead of failing the render; a reference to a tool that was not
        // declared is still an error, as it is on the template path
        let parts_opt = match content_val {
            serde_json::Value::String(s) => crate::tools::lenient_tool_content_parts(s),
            serde_json::Value::Array(_) | serde_json::Value::Object(_) => {
                let s = serde_json::to_string(content_val).unwrap_or_default();
                crate::tools::lenient_tool_content_parts(&s)
            }
            _ => None,
        };
        if let Some(parts) = parts_opt {
            let wrapped = crate::tools::format_tool_response_parts(&parts, tools)?;
            let inner = wrapped
                .strip_prefix("<tool_response>\n")
                .and_then(|s| s.strip_suffix("\n</tool_response>"))
                .unwrap_or(&wrapped)
                .to_string();
            obj.insert("content".to_string(), serde_json::Value::String(inner));
        }
    }
    Ok(())
}

/// Remove `{% generation %}` / `{% endgeneration %}` markers (and
/// the `{%- … -%}` whitespace-stripping variants) from a chat
/// template. The block is a no-op at inference time — it exists so
/// trainers can mask the assistant's reply for loss computation —
/// but the tag isn't a built-in minijinja construct so it has to be
/// stripped before `add_template` will accept the template.
///
/// Called once at `BpeTokenizer::from_gguf` load time; the cleaned
/// string is stored as the canonical chat template so renders skip
/// this work. Returns `Cow::Borrowed` (no allocation) when the
/// template has no markers.
fn strip_generation_markers(template: &str) -> std::borrow::Cow<'_, str> {
    use std::sync::OnceLock;
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        // `\{%-?\s*(?:end)?generation\b\s*-?%\}` — match optional
        // `-` for whitespace control on either side, allow inner
        // whitespace, and capture both the opening and closing
        // forms. The `\b` after `generation` is explicit about the
        // word boundary so a hypothetical `{% generation_count %}`
        // (a variable name in a future template) wouldn't match —
        // today `\s*` would already block it but `\b` is the
        // honest expression of the constraint.
        Regex::new(r"\{%-?\s*(?:end)?generation\b\s*-?%\}").expect("static regex must compile")
    });
    re.replace_all(template, "")
}

// ── GPT-2 byte-to-unicode mapping ──────────────────────────────────────────

/// Build the GPT-2 byte-to-unicode mapping table.
///
/// GPT-2 BPE uses a reversible mapping from bytes (0-255) to Unicode characters
/// so that every byte can be represented as a valid UTF-8 token. Printable ASCII
/// and Latin-1 bytes map to themselves; other bytes map to Unicode codepoints
/// starting at U+0100. Space (0x20) → Ġ (U+0120).
fn build_byte_to_unicode() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut n = 0u32; // counter for non-printable bytes

    for b in 0u16..256 {
        let ch = match b {
            // Printable ASCII subset + Latin-1 supplement (these map to themselves)
            0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF => b as u32,
            // Everything else maps to U+0100 + n (sequential assignment)
            _ => {
                let c = 256 + n;
                n += 1;
                c
            }
        };
        table[b as usize] = char::from_u32(ch).unwrap();
    }
    table
}

/// Convert raw bytes to a GPT-2 unicode string using the byte-to-unicode mapping.
fn bytes_to_gpt2_unicode(bytes: &[u8], table: &[char; 256]) -> String {
    bytes.iter().map(|&b| table[b as usize]).collect()
}

/// Build the reverse mapping: GPT-2 unicode char → original byte.
fn build_unicode_to_byte() -> HashMap<char, u8> {
    let table = build_byte_to_unicode();
    table
        .iter()
        .enumerate()
        .map(|(b, &ch)| (ch, b as u8))
        .collect()
}

// ── Pretokenization ────────────────────────────────────────────────────────

/// Build the pretokenizer regex based on the `tokenizer.ggml.pre` type.
///
/// Different model families use different pretokenizer patterns:
/// - "lfm2", "llama3", "llama-v3", "llama-bpe", "dbrx" → LLAMA3 pattern
///   (case-insensitive contractions, 1-3 digit groups, newline handling)
/// - "qwen2" → LLAMA3 but splitting numbers one digit at a time
/// - "gpt2" → GPT-2 pattern (simpler, case-sensitive contractions)
/// - "refact" → GPT-2 but splitting numbers one digit at a time
/// - Others → defaults to LLAMA3 with a warning
fn build_pretokenize_regex(pre_type: &str) -> Regex {
    let pattern = match pre_type {
        // LLAMA3 pattern — used by LFM2, LLaMA 3, and similar models.
        // The original's `\s+(?!\S)|\s+` needs lookahead (unsupported by the
        // `regex` crate); the trailing-whitespace-before-word behaviour is
        // emulated in `encode`'s split loop instead, so this arm just uses `\s+`.
        // `llama-bpe` is llama.cpp's canonical spelling for this pre type — it
        // groups "llama3" | "llama-v3" | "llama-bpe" onto LLAMA_VOCAB_PRE_TYPE_LLAMA3.
        // cera had the first two, so every Llama-3 GGUF warned "unknown ... type
        // 'llama-bpe'" and then picked LLAMA3 anyway: right pattern, false alarm.
        // `dbrx` is Databricks DBRX's pre type, which every IBM Granite 4.x GGUF
        // also converts with. llama.cpp's DBRX case arm, shared with
        // LLAMA_VOCAB_PRE_TYPE_SMAUG, carries the same regex as its own LLAMA3
        // arm, so cera's unknown-type fallback was already correct and naming it
        // only drops the warning. `smaug-bpe` shares that arm but stays out
        // until the test corpus covers it.
        // `minicpm` and `minicpm5` map to LLAMA_VOCAB_PRE_TYPE_MINICPM5 in
        // llama.cpp, which shares the identical LLAMA3 regex pattern.
        // `default` is used by Nanbeige and standard GGUF converters.
        "lfm2" | "llama3" | "llama-v3" | "llama-bpe" | "dbrx" | "minicpm" | "minicpm5"
        | "default" => concat!(
            r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])",
            r"|[^\r\n\p{L}\p{N}]?\p{L}+",
            r"|\p{N}{1,3}",
            r"| ?[^\s\p{L}\p{N}]+[\r\n]*",
            r"|\s*[\r\n]+",
            r"|\s+",
        ),
        // Qwen2 pattern — GPT-2 family with single-digit number splitting and
        // case-insensitive contractions. Matches llama.cpp's "qwen2" regex
        // (LLM_CHAT pre type), which differs from LLAMA3 only in splitting
        // numbers one digit at a time (`\p{N}` rather than `\p{N}{1,3}`). The
        // upstream `\s+(?!\S)` lookahead is emulated in `encode`'s split loop
        // Used by Qwen2, Qwen3, and Qwen3.5 GGUFs.
        "qwen2" | "qwen3" | "qwen35" | "qwen3_5" | "qwen3.5" | "bailingmoe" | "bailingmoe2"
        | "bailingmoe3" => concat!(
            r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])",
            r"|[^\r\n\p{L}\p{N}]?\p{L}+",
            r"|\p{N}",
            r"| ?[^\s\p{L}\p{N}]+[\r\n]*",
            r"|\s*[\r\n]+",
            r"|\s+",
        ),
        // GPT-2 pattern: simpler, case-sensitive contractions.
        "gpt2" | "gpt-2" | "phi" | "phi2" | "phi-2" | "phi3" | "phi-3" | "phi4" | "phi-4" => {
            concat!(
                r"(?:'s|'t|'re|'ve|'m|'ll|'d)",
                r"| ?\p{L}+",
                r"| ?\p{N}+",
                r"| ?[^\s\p{L}\p{N}]+",
                r"|\s+",
            )
        }
        // Refact pattern: used by Granite 3.x (and Refact/CodeShell/SmolLM);
        // Granite 4.x is `dbrx` on the LLAMA3 arm above, not this one. Matches
        // llama.cpp's `LLAMA_VOCAB_PRE_TYPE_REFACT`: the GPT-2 pattern, but numbers
        // are split one digit at a time (a leading `\p{N}` expr) - so `\p{N}`
        // replaces GPT-2's ` ?\p{N}+`. Whitespace is GPT-2-style (`\s+`, with the
        // `\s+(?!\S)` trailing-space lookahead emulated in `encode`), NOT the
        // LLAMA3 `\s*[\r\n]+` newline handling - that distinction is what makes
        // indentation (`\n    `) tokenize correctly for code.
        "refact" | "smollm" => concat!(
            r"(?:'s|'t|'re|'ve|'m|'ll|'d)",
            r"| ?\p{L}+",
            r"|\p{N}",
            r"| ?[^\s\p{L}\p{N}]+",
            r"|\s+",
        ),
        // Tekken pattern: used by Mistral 3 (Ministral 3B/8B, Mistral Small 3.1 24B).
        // Matches llama.cpp's LLAMA_VOCAB_PRE_TYPE_TEKKEN. Splitting numbers one
        // digit at a time, letter/digit boundaries, contractions, and punctuation.
        "tekken" | "mistral" | "mistral3" | "ministral" | "ministral3" => concat!(
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
            r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
            r"|\p{N}",
            r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
            r"|\s*[\r\n]+",
            r"|\s+",
        ),
        // Default to LLAMA3 for unknown types (most general pattern)
        other => {
            tracing::warn!(
                "unknown tokenizer.ggml.pre type '{other}', defaulting to LLAMA3 pretokenizer"
            );
            concat!(
                r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])",
                r"|[^\r\n\p{L}\p{N}]?\p{L}+",
                r"|\p{N}{1,3}",
                r"| ?[^\s\p{L}\p{N}]+[\r\n]*",
                r"|\s*[\r\n]+",
                r"|\s+",
            )
        }
    };

    Regex::new(pattern).expect("invalid pretokenizer regex")
}

// ── Token unescaping ────────────────────────────────────────────────────────

/// Convert a token string from GGUF vocabulary to raw bytes.
///
/// GGUF vocabularies use various escape conventions:
/// - `<0xHH>` for raw byte values
/// - `▁` (U+2581) for space (common in sentencepiece)
/// - Regular UTF-8 strings as-is
fn unescape_token(s: &str) -> Vec<u8> {
    // Handle byte tokens: <0xHH>
    if s.starts_with("<0x")
        && s.ends_with('>')
        && s.len() == 6
        && let Ok(byte) = u8::from_str_radix(&s[3..5], 16)
    {
        return vec![byte];
    }

    // Handle sentencepiece space marker
    let s = s.replace('▁', " ");

    s.into_bytes()
}

#[doc(hidden)]
impl BpeTokenizer {
    pub fn empty_for_test() -> Self {
        Self {
            vocab: Vec::new(),
            token_to_id: HashMap::new(),
            merge_ranks: HashMap::new(),
            special_tokens: HashMap::new(),
            bos_id: None,
            eos_id: None,
            add_bos: false,
            add_eos: false,
            chat_template: None,
            pretokenize_re: build_pretokenize_regex("gpt2"),
            digits_split_bare: false,
            byte_to_unicode: build_byte_to_unicode(),
            unicode_to_byte: build_unicode_to_byte(),
        }
    }

    /// Creates a minimal test tokenizer satisfying chat profile discovery.
    pub fn chat_for_test() -> Self {
        let mut t = Self::empty_for_test();
        t.bos_id = Some(1);
        t.eos_id = Some(7);
        t.special_tokens.insert("<|startoftext|>".to_string(), 1);
        t.special_tokens.insert("<|image_start|>".to_string(), 2);
        t.special_tokens.insert("<|image_end|>".to_string(), 3);
        t.special_tokens.insert("<image>".to_string(), 4);
        t.special_tokens.insert("<|reserved_4|>".to_string(), 5);
        t.special_tokens.insert("<|im_start|>".to_string(), 6);
        t.special_tokens.insert("<|im_end|>".to_string(), 7);
        t.chat_template = Some(crate::session::chat::TEMPLATE.to_string());
        t.vocab = vec![
            vec![],                      // 0
            b"<|startoftext|>".to_vec(), // 1
            b"<|image_start|>".to_vec(), // 2
            b"<|image_end|>".to_vec(),   // 3
            b"<image>".to_vec(),         // 4
            b"<|reserved_4|>".to_vec(),  // 5
            b"<|im_start|>".to_vec(),    // 6
            b"<|im_end|>".to_vec(),      // 7
            vec![],                      // 8
            vec![],                      // 9
            b"hi ".to_vec(),             // 10
        ];
        t
    }

    /// Creates a minimal test tokenizer for Llama 3 chat profile discovery.
    pub fn llama3_for_test() -> Self {
        let mut t = Self::empty_for_test();
        t.bos_id = Some(128000);
        t.eos_id = Some(128009);
        t.special_tokens
            .insert("<|begin_of_text|>".to_string(), 128000);
        t.special_tokens
            .insert("<|start_header_id|>".to_string(), 128006);
        t.special_tokens
            .insert("<|end_header_id|>".to_string(), 128007);
        t.special_tokens.insert("<|eot_id|>".to_string(), 128009);
        t.chat_template = Some("{{ bos_token }}{% for message in messages %}{{'<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n' + message['content'] | trim + '<|eot_id|>'}}{% endfor %}{% if add_generation_prompt %}{{'<|start_header_id|>assistant<|end_header_id|>\n\n'}}{% endif %}".to_string());
        t.vocab = vec![
            vec![],
            b"<|begin_of_text|>".to_vec(),
            b"<|start_header_id|>".to_vec(),
            b"<|end_header_id|>".to_vec(),
            b"<|eot_id|>".to_vec(),
        ];
        t
    }

    /// Creates a minimal test tokenizer for Gemma chat profile discovery.
    pub fn gemma_for_test() -> Self {
        let mut t = Self::empty_for_test();
        t.bos_id = Some(2);
        t.eos_id = Some(1);
        t.special_tokens.insert("<bos>".to_string(), 2);
        t.special_tokens.insert("<start_of_turn>".to_string(), 106);
        t.special_tokens.insert("<end_of_turn>".to_string(), 107);
        t.chat_template = Some("{{ bos_token }}{% for message in messages %}{{'<start_of_turn>' + message['role'] + '\n' + message['content'] | trim + '<end_of_turn>\n'}}{% endfor %}{% if add_generation_prompt %}{{'<start_of_turn>model\n'}}{% endif %}".to_string());
        t.vocab = vec![
            vec![],
            b"<end_of_turn>".to_vec(),
            b"<bos>".to_vec(),
            b"<start_of_turn>".to_vec(),
        ];
        t
    }

    /// Creates a minimal test tokenizer carrying the d1 decision delimiters.
    pub fn d1_for_test() -> Self {
        let mut t = Self::empty_for_test();
        t.bos_id = Some(1);
        for (name, id) in [
            ("<|mask|>", 2),
            ("<|reserved_7|>", 3),
            ("<|reserved_8|>", 4),
            ("<|reserved_9|>", 5),
            ("<|reserved_10|>", 6),
            ("<|reserved_11|>", 7),
        ] {
            t.special_tokens.insert(name.to_string(), id);
        }
        t
    }

    /// Creates a minimal test tokenizer with a custom chat template.
    pub fn with_custom_template_for_test(template: &str, eos: Option<u32>) -> Self {
        let mut t = Self::empty_for_test();
        t.eos_id = eos;
        t.chat_template = Some(template.to_string());
        t
    }

    /// Inserts a special token entry for tests.
    pub fn with_special_token_for_test(mut self, token: &str, id: u32) -> Self {
        self.special_tokens.insert(token.to_string(), id);
        let len = (id as usize) + 1;
        if self.vocab.len() < len {
            self.vocab.resize_with(len, Vec::new);
        }
        self.vocab[id as usize] = token.as_bytes().to_vec();
        self
    }
}

// ── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// Defusing leaves no special spelling for `encode` to find, including spellings that overlap
    /// (a defused `ab` must not leave the `bc` that starts inside it) and multi-byte first
    /// characters.
    #[test]
    fn defusing_special_spellings_leaves_none_for_encode_to_find() {
        let mut t = BpeTokenizer::empty_for_test();
        for (text, id) in [
            ("<x|", 100),
            ("|y>", 101),
            ("«x»", 102),
            ("<image>", 103),
            ("python", 104),
        ] {
            t.special_tokens.insert(text.to_string(), id);
        }
        for text in ["<x|y>", "a<x|y>b", "«x»«x»", "<image>ab", "plain"] {
            let defused = t.defuse_special_tokens(text);
            let found = t
                .split_special_tokens(&defused)
                .iter()
                .any(|s| matches!(s, Segment::Special(..)));
            assert!(!found, "{text:?} -> {defused:?}");
        }
        assert_eq!(t.defuse_special_tokens("see <image>"), "see <¦image>");
        assert_eq!(t.defuse_special_tokens("plain"), "plain");
        // a word registered as a special token (a d1 vocabulary has `python`) is not a delimiter:
        // text containing it encodes as the vocabulary encodes it
        assert_eq!(
            t.defuse_special_tokens("is this python or pythonic"),
            "is this python or pythonic"
        );
    }

    fn make_test_tokenizer() -> BpeTokenizer {
        // Build a minimal tokenizer for testing
        // Vocab: individual bytes + some merged tokens
        let mut vocab: Vec<Vec<u8>> = Vec::new();
        let mut token_to_id: HashMap<Vec<u8>, u32> = HashMap::new();

        // First 256 entries: single bytes
        for b in 0u8..=255 {
            vocab.push(vec![b]);
            token_to_id.insert(vec![b], b as u32);
        }

        // Add some merged tokens
        let merged_tokens = vec![
            (256u32, b"he".to_vec()),
            (257, b"ll".to_vec()),
            (258, b"lo".to_vec()),
            (259, b"hell".to_vec()),
            (260, b"hello".to_vec()),
        ];
        for (id, bytes) in &merged_tokens {
            vocab.push(bytes.clone());
            token_to_id.insert(bytes.clone(), *id);
        }

        // Merges in priority order
        let mut merge_ranks = HashMap::new();
        merge_ranks.insert((b"h".to_vec(), b"e".to_vec()), 0); // h+e -> he
        merge_ranks.insert((b"l".to_vec(), b"l".to_vec()), 1); // l+l -> ll
        merge_ranks.insert((b"l".to_vec(), b"o".to_vec()), 2); // l+o -> lo
        merge_ranks.insert((b"he".to_vec(), b"ll".to_vec()), 3); // he+ll -> hell
        merge_ranks.insert((b"hell".to_vec(), b"o".to_vec()), 4); // hell+o -> hello

        BpeTokenizer {
            vocab,
            token_to_id,
            merge_ranks,
            special_tokens: HashMap::new(),
            bos_id: None,
            eos_id: None,
            add_bos: false,
            add_eos: false,
            chat_template: None,
            pretokenize_re: build_pretokenize_regex("lfm2"),
            digits_split_bare: false,
            byte_to_unicode: build_byte_to_unicode(),
            unicode_to_byte: build_unicode_to_byte(),
        }
    }

    #[test]
    fn test_byte_to_unicode_space() {
        let table = build_byte_to_unicode();
        // Space (0x20) should map to Ġ (U+0120)
        assert_eq!(table[0x20], '\u{0120}');
        // Printable ASCII should map to itself
        assert_eq!(table[b'A' as usize], 'A');
        assert_eq!(table[b'z' as usize], 'z');
        assert_eq!(table[b'0' as usize], '0');
        // Newline (0x0A) should NOT map to itself (it's a control char)
        assert_ne!(table[0x0A], '\n');
    }

    #[test]
    fn encode_special_prepends_bos_when_declared() {
        let mut tok = make_test_tokenizer();
        tok.bos_id = Some(1000);
        tok.add_bos = true;
        let plain = tok.encode("hello");
        let special = tok.encode_special("hello", true);
        assert_eq!(special[0], 1000);
        assert_eq!(&special[1..], &plain[..]);
        // add_special = false is exactly `encode`.
        assert_eq!(tok.encode_special("hello", false), plain);
    }

    #[test]
    fn encode_special_without_metadata_flag_is_plain_encode() {
        let mut tok = make_test_tokenizer();
        // BOS id exists, but the GGUF didn't declare add_bos_token.
        tok.bos_id = Some(1000);
        assert_eq!(tok.encode_special("hello", true), tok.encode("hello"));
    }

    #[test]
    fn encode_special_flag_without_bos_id_is_noop() {
        let mut tok = make_test_tokenizer();
        // Flag declared, but the vocab has no BOS token to prepend.
        tok.add_bos = true;
        assert_eq!(tok.encode_special("hello", true), tok.encode("hello"));
    }

    #[test]
    fn encode_special_appends_eos_and_handles_empty_text() {
        let mut tok = make_test_tokenizer();
        tok.eos_id = Some(1001);
        tok.add_eos = true;
        let special = tok.encode_special("hello", true);
        assert_eq!(special.last(), Some(&1001));
        assert_eq!(&special[..special.len() - 1], &tok.encode("hello")[..]);
        // Empty text still emits the declared markers.
        tok.bos_id = Some(1000);
        tok.add_bos = true;
        assert_eq!(tok.encode_special("", true), vec![1000, 1001]);
    }

    #[test]
    fn test_byte_unicode_roundtrip() {
        let table = build_byte_to_unicode();
        let reverse = build_unicode_to_byte();
        for b in 0u8..=255 {
            let ch = table[b as usize];
            assert_eq!(reverse[&ch], b, "roundtrip failed for byte {b:#04x}");
        }
    }

    #[test]
    fn test_pretokenize_splits_words() {
        let re = build_pretokenize_regex("lfm2");
        let chunks: Vec<&str> = re
            .find_iter("The meaning of life")
            .map(|m| m.as_str())
            .collect();
        assert_eq!(chunks, vec!["The", " meaning", " of", " life"]);
    }

    #[test]
    fn test_pretokenize_contractions() {
        let re = build_pretokenize_regex("lfm2");
        let chunks: Vec<&str> = re.find_iter("I'm don't").map(|m| m.as_str()).collect();
        assert!(chunks.contains(&"'m"));
        assert!(chunks.contains(&"'t"));
    }

    #[test]
    fn test_pretokenize_numbers() {
        let re = build_pretokenize_regex("lfm2");
        let chunks: Vec<&str> = re.find_iter("test 12345").map(|m| m.as_str()).collect();
        // Numbers split into 1-3 digit groups
        assert_eq!(chunks, vec!["test", " ", "123", "45"]);
    }

    #[test]
    fn test_pretokenize_dbrx_matches_llama3() {
        // Pins `dbrx` to the LLAMA3 pattern. It cannot fail today, and it does
        // not guard the arm's existence either: deleting `| "dbrx"` falls back
        // to a byte-identical pattern and leaves this green (only the warning
        // comes back). What it does catch is a later edit moving `dbrx` onto
        // `gpt2` or `refact`, which would change digit grouping and silently
        // retokenize every Granite 4.x GGUF.
        assert_eq!(
            build_pretokenize_regex("dbrx").as_str(),
            build_pretokenize_regex("llama3").as_str(),
        );
    }

    #[test]
    fn test_pretokenize_minicpm5_matches_llama3() {
        assert_eq!(
            build_pretokenize_regex("minicpm5").as_str(),
            build_pretokenize_regex("llama3").as_str(),
        );
        assert_eq!(
            build_pretokenize_regex("minicpm").as_str(),
            build_pretokenize_regex("llama3").as_str(),
        );
        assert_eq!(
            build_pretokenize_regex("default").as_str(),
            build_pretokenize_regex("llama3").as_str(),
        );
    }

    #[test]
    fn test_pretokenize_qwen35_matches_qwen2() {
        let qwen2_re = build_pretokenize_regex("qwen2");
        let qwen2_pattern = qwen2_re.as_str();
        assert_eq!(build_pretokenize_regex("qwen3").as_str(), qwen2_pattern);
        assert_eq!(build_pretokenize_regex("qwen35").as_str(), qwen2_pattern);
        assert_eq!(build_pretokenize_regex("qwen3_5").as_str(), qwen2_pattern);
        assert_eq!(build_pretokenize_regex("qwen3.5").as_str(), qwen2_pattern);
    }

    #[test]
    fn test_pretokenize_tekken_matches_mistral() {
        let tekken_re = build_pretokenize_regex("tekken");
        let tekken_pattern = tekken_re.as_str();
        assert_eq!(build_pretokenize_regex("mistral").as_str(), tekken_pattern);
        assert_eq!(build_pretokenize_regex("mistral3").as_str(), tekken_pattern);
        assert_eq!(
            build_pretokenize_regex("ministral").as_str(),
            tekken_pattern
        );
        assert_eq!(
            build_pretokenize_regex("ministral3").as_str(),
            tekken_pattern
        );
    }

    #[test]
    fn test_pretokenize_phi_matches_gpt2() {
        let gpt2_re = build_pretokenize_regex("gpt2");
        let gpt2_pattern = gpt2_re.as_str();
        assert_eq!(build_pretokenize_regex("gpt-2").as_str(), gpt2_pattern);
        assert_eq!(build_pretokenize_regex("phi").as_str(), gpt2_pattern);
        assert_eq!(build_pretokenize_regex("phi2").as_str(), gpt2_pattern);
        assert_eq!(build_pretokenize_regex("phi-2").as_str(), gpt2_pattern);
        assert_eq!(build_pretokenize_regex("phi3").as_str(), gpt2_pattern);
        assert_eq!(build_pretokenize_regex("phi-3").as_str(), gpt2_pattern);
        assert_eq!(build_pretokenize_regex("phi4").as_str(), gpt2_pattern);
        assert_eq!(build_pretokenize_regex("phi-4").as_str(), gpt2_pattern);
    }

    #[test]
    fn test_pretokenize_tekken_splits_digits_and_words() {
        let re = build_pretokenize_regex("tekken");
        let chunks: Vec<&str> = re
            .find_iter("Hello 123 world!")
            .map(|m| m.as_str())
            .collect();
        assert_eq!(chunks, vec!["Hello", " ", "1", "2", "3", " world", "!"]);
    }

    #[test]
    fn test_pretokenize_refact_splits_each_digit() {
        // REFACT (Granite 3.x) splits numbers one digit at a time via a bare `\p{N}`,
        // unlike LLAMA3's `\p{N}{1,3}` which groups 1-3 digits.
        let re = build_pretokenize_regex("refact");
        let chunks: Vec<&str> = re.find_iter("12345").map(|m| m.as_str()).collect();
        assert_eq!(chunks, vec!["1", "2", "3", "4", "5"]);
    }

    #[test]
    fn test_pretokenize_refact_contractions_and_words() {
        // The non-digit arms still match GPT-2 behavior (leading-space words,
        // contraction suffixes).
        let re = build_pretokenize_regex("refact");
        let chunks: Vec<&str> = re.find_iter("I'm ok").map(|m| m.as_str()).collect();
        assert_eq!(chunks, vec!["I", "'m", " ok"]);
    }

    #[test]
    fn test_refact_keeps_whitespace_run_before_digit() {
        // llama.cpp REFACT is a two-pass split (`\p{N}` first), so a digit is
        // always bare and a preceding whitespace run keeps its trailing space.
        // `pretokenize` must not donate a space to a digit when `digits_split_bare`.
        let tok = make_pretok_tokenizer("refact");
        assert_eq!(tok.pretokenize("  3"), vec!["  ", "3"]);
        assert_eq!(tok.pretokenize("x  9"), vec!["x", "  ", "9"]);
        // Indented digit (the common code case): "\n    3" → ["\n    ", "3"].
        assert_eq!(tok.pretokenize("\n    3"), vec!["\n    ", "3"]);
        // A single space before a digit is unaffected (emulation needs a run ≥2).
        assert_eq!(tok.pretokenize(" 3"), vec![" ", "3"]);
    }

    #[test]
    fn test_refact_still_donates_space_before_word() {
        // Donation MUST still happen before a letter/symbol (those arms carry the
        // ` ?` leading space in REFACT too), so only digits are special-cased.
        let tok = make_pretok_tokenizer("refact");
        assert_eq!(tok.pretokenize("  x"), vec![" ", " x"]);
        assert_eq!(tok.pretokenize("\n    return"), vec!["\n   ", " return"]);
    }

    #[test]
    fn test_newline_runs_split_before_their_last_char_without_a_newline_arm() {
        // llama.cpp: `\s+(?!\S)` leaves a run's last character, and the GPT-2 family has no
        // `\s*[\r\n]+` arm to claim a newline run whole. Checked against llama-tokenize on
        // SmolLM-135M (`line1\n\n\nline4`, `x\n \ny`, `a\r\nb`).
        for pre in ["smollm", "refact", "gpt2"] {
            let tok = make_pretok_tokenizer(pre);
            assert_eq!(
                tok.pretokenize("x\n\ny"),
                vec!["x", "\n", "\n", "y"],
                "{pre}"
            );
            assert_eq!(
                tok.pretokenize("x\n \ny"),
                vec!["x", "\n ", "\n", "y"],
                "{pre}"
            );
            assert_eq!(
                tok.pretokenize("a\r\nb"),
                vec!["a", "\r", "\n", "b"],
                "{pre}"
            );
        }
        // before a bare digit the run ends its segment and stays whole (two-pass split) ...
        for pre in ["smollm", "refact"] {
            let tok = make_pretok_tokenizer(pre);
            assert_eq!(tok.pretokenize("\n\n3"), vec!["\n\n", "3"], "{pre}");
        }
        // ... but not where numbers are not split first
        assert_eq!(
            make_pretok_tokenizer("gpt2").pretokenize("\n\n3"),
            vec!["\n", "\n", "3"]
        );
        // the LLAMA3 family claims the run whole with `\s*[\r\n]+`
        for pre in ["lfm2", "llama3", "qwen2"] {
            let tok = make_pretok_tokenizer(pre);
            assert_eq!(tok.pretokenize("x\n\ny"), vec!["x", "\n\n", "y"], "{pre}");
        }
    }

    #[test]
    fn test_gpt2_digit_absorbs_donated_space() {
        // The GPT-2 pretokenizer's number arm is ` ?\p{N}+`, so a digit genuinely
        // takes the donated leading space (matching llama.cpp's GPT-2 split) —
        // only the bare-`\p{N}` REFACT family suppresses the donation. This guards
        // the gating: the fix must not change non-REFACT pretokenizers.
        let tok = make_pretok_tokenizer("gpt2");
        assert_eq!(tok.pretokenize("  3"), vec![" ", " 3"]);
    }

    /// Minimal tokenizer for exercising `pretokenize` (regex + whitespace
    /// emulation) without a full vocab.
    fn make_pretok_tokenizer(pre: &str) -> BpeTokenizer {
        BpeTokenizer {
            vocab: Vec::new(),
            token_to_id: HashMap::new(),
            merge_ranks: HashMap::new(),
            special_tokens: HashMap::new(),
            bos_id: None,
            eos_id: None,
            add_bos: false,
            add_eos: false,
            chat_template: None,
            pretokenize_re: build_pretokenize_regex(pre),
            digits_split_bare: matches!(pre, "refact" | "smollm"),
            byte_to_unicode: build_byte_to_unicode(),
            unicode_to_byte: build_unicode_to_byte(),
        }
    }

    /// Build a tokenizer with GPT-2-style vocab (Ġ-prefixed tokens for spaces).
    fn make_gpt2_style_tokenizer() -> BpeTokenizer {
        let table = build_byte_to_unicode();
        let mut vocab: Vec<Vec<u8>> = Vec::new();
        let mut token_to_id: HashMap<Vec<u8>, u32> = HashMap::new();

        // Token 0: pad
        vocab.push(b"<pad>".to_vec());
        token_to_id.insert(b"<pad>".to_vec(), 0);

        // Individual GPT-2 unicode chars for common bytes
        for b in 0u8..=127 {
            let ch = table[b as usize];
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            let bytes = s.as_bytes().to_vec();
            let id = vocab.len() as u32;
            vocab.push(bytes.clone());
            token_to_id.insert(bytes, id);
        }

        // Add merged tokens with Ġ prefix (space = U+0120 in GPT-2 encoding)
        let space_char = table[b' ' as usize]; // Ġ
        let add_token =
            |vocab: &mut Vec<Vec<u8>>, map: &mut HashMap<Vec<u8>, u32>, s: &str| -> u32 {
                let bytes = s.as_bytes().to_vec();
                let id = vocab.len() as u32;
                vocab.push(bytes.clone());
                map.insert(bytes, id);
                id
            };

        // "Hi" merged token
        let _hi_id = add_token(&mut vocab, &mut token_to_id, "Hi");
        // "Ġworld" merged token (space-prefixed "world")
        let space_world = format!("{space_char}world");
        let _world_id = add_token(&mut vocab, &mut token_to_id, &space_world);

        // Merges
        let mut merge_ranks = HashMap::new();
        merge_ranks.insert((b"H".to_vec(), b"i".to_vec()), 0);
        // Ġ + w merge
        let g_bytes = {
            let mut buf = [0u8; 4];
            space_char.encode_utf8(&mut buf).as_bytes().to_vec()
        };
        merge_ranks.insert((g_bytes.clone(), b"w".to_vec()), 1);
        // Ġw + o
        let gw_bytes = [g_bytes.as_slice(), b"w"].concat();
        merge_ranks.insert((gw_bytes.clone(), b"o".to_vec()), 2);
        // Ġwo + r
        let gwor = [gw_bytes.as_slice(), b"o"].concat();
        merge_ranks.insert((gwor.clone(), b"r".to_vec()), 3);
        // Ġwor + l
        let gworl = [gwor.as_slice(), b"r"].concat();
        merge_ranks.insert((gworl.clone(), b"l".to_vec()), 4);
        // Ġworl + d
        let gworld = [gworl.as_slice(), b"l"].concat();
        merge_ranks.insert((gworld.clone(), b"d".to_vec()), 5);

        BpeTokenizer {
            vocab,
            token_to_id,
            merge_ranks,
            special_tokens: HashMap::new(),
            bos_id: None,
            eos_id: None,
            add_bos: false,
            add_eos: false,
            chat_template: None,
            pretokenize_re: build_pretokenize_regex("lfm2"),
            digits_split_bare: false,
            byte_to_unicode: build_byte_to_unicode(),
            unicode_to_byte: build_unicode_to_byte(),
        }
    }

    #[test]
    fn test_gpt2_encode_space_prefix() {
        let tok = make_gpt2_style_tokenizer();
        let ids = tok.encode("Hi world");
        // "Hi world" → pretokenize → ["Hi", " world"]
        // "Hi" → BPE merges to "Hi" token
        // " world" → byte-to-unicode → "Ġworld" → BPE merges to "Ġworld" token
        let hi_id = *tok.token_to_id.get(b"Hi".as_slice()).unwrap();
        let table = build_byte_to_unicode();
        let space_world = format!("{}world", table[b' ' as usize]);
        let world_id = *tok.token_to_id.get(space_world.as_bytes()).unwrap();
        assert_eq!(ids, vec![hi_id, world_id]);
    }

    #[test]
    fn test_gpt2_decode_reverses_encode() {
        let tok = make_gpt2_style_tokenizer();
        let ids = tok.encode("Hi world");
        let decoded = tok.decode(&ids);
        assert_eq!(decoded, "Hi world");
    }

    #[test]
    fn test_encode_single_bytes() {
        let tok = make_test_tokenizer();
        let ids = tok.encode("ab");
        assert_eq!(ids, vec![b'a' as u32, b'b' as u32]);
    }

    #[test]
    fn test_encode_with_merges() {
        let tok = make_test_tokenizer();
        let ids = tok.encode("hello");
        // Should merge: h+e->he, l+l->ll, he+ll->hell, hell+o->hello
        assert_eq!(ids, vec![260]); // "hello" as single token
    }

    #[test]
    fn test_encode_partial_merges() {
        let tok = make_test_tokenizer();
        let ids = tok.encode("hell");
        // h+e->he, l+l->ll, he+ll->hell
        assert_eq!(ids, vec![259]); // "hell" as single token
    }

    #[test]
    fn test_decode_roundtrip() {
        let tok = make_test_tokenizer();
        let text = "hello";
        let ids = tok.encode(text);
        let decoded = tok.decode(&ids);
        assert_eq!(decoded, text);
    }

    #[test]
    fn test_decode_single_bytes() {
        let tok = make_test_tokenizer();
        let decoded = tok.decode(&[72, 105]); // 'H', 'i'
        assert_eq!(decoded, "Hi");
    }

    #[test]
    fn test_encode_empty() {
        let tok = make_test_tokenizer();
        // Explicit type on the RHS: once `serde_json` is in the lib-test
        // dep graph (pulled in by `cera::manifest`) the compiler sees an
        // `impl PartialEq<serde_json::Value> for u32` alongside the
        // reflexive `impl PartialEq for u32`, which makes `vec![]`'s
        // element type ambiguous here.
        assert_eq!(tok.encode(""), Vec::<u32>::new());
    }

    #[test]
    fn test_unescape_byte_token() {
        assert_eq!(unescape_token("<0x0A>"), vec![0x0A]); // newline
        assert_eq!(unescape_token("<0xFF>"), vec![0xFF]);
        assert_eq!(unescape_token("<0x00>"), vec![0x00]);
    }

    #[test]
    fn test_unescape_space_marker() {
        assert_eq!(unescape_token("▁hello"), b" hello");
        assert_eq!(unescape_token("▁"), b" ");
    }

    #[test]
    fn test_unescape_regular() {
        assert_eq!(unescape_token("hello"), b"hello");
    }

    #[test]
    fn test_chat_template_rendering() {
        let mut tok = make_test_tokenizer();
        tok.chat_template = Some(
            "{% for msg in messages %}{{ msg.role }}: {{ msg.content }}\n{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
                .to_string(),
        );

        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "Hello!".to_string(),
        }];

        let result = apply_chat_template(&tok, &messages, true).unwrap();
        assert_eq!(result, "user: Hello!\nassistant: ");
    }

    /// Chat templates are authored against Jinja2, where `messages` holds
    /// Python dicts and `content` is a Python `str`, so they freely call
    /// Python *methods*. minijinja ships these as filters and implements no
    /// methods at all, so without the `pycompat` callback every one of these
    /// aborts the whole render with "unknown method: …".
    ///
    /// This is not hypothetical breadth for its own sake. Across the 16 GGUF
    /// chat templates on hand, `.split()` appears in 12, `.items()` in 3, and
    /// `.get()`, `.strip()`, `.rstrip()`, `.lstrip()` and `.endswith()` in one
    /// each. Only `.get()` was ever observed failing in the wild, because the
    /// other calls sat on branches (tool calls, multi-part content) that a
    /// plain user turn never reaches. Covering the family rather than the one
    /// reported symptom is the point: the next model to break would otherwise
    /// be the next template that reaches `.split()` on its main path.
    ///
    /// The cases below are therefore not a transcript of that survey.
    /// `.startswith()` appears in none of the 16 and is still asserted here,
    /// as the sibling of `.endswith()`: the two are one implementation, and a
    /// template using either is equally plausible. Read the counts above as
    /// evidence for how wide the gap is, not as the list of what is covered.
    #[test]
    fn chat_template_may_call_python_methods() {
        let cases: [(&str, &str); 8] = [
            // dict.get, the one seen failing on LFM2.5-230M-Q4_K_M.
            (r#"{{ messages[0].get("content") }}"#, "Hello!"),
            // A key that is absent renders Jinja2's `None`, not an error.
            (r#"{{ messages[0].get("nope") }}"#, "None"),
            (r#"{{ messages[0].content.split("l") | length }}"#, "3"),
            (r#"{{ messages[0].content.strip() }}"#, "Hello!"),
            (r#"{{ messages[0].content.rstrip("!") }}"#, "Hello"),
            (r#"{{ messages[0].content.lstrip("H") }}"#, "ello!"),
            // Capitalized: these return Python bools, the way a template
            // author testing `{% if s.endswith(...) %}` expects, not
            // minijinja's lowercase `true`.
            (r#"{{ messages[0].content.endswith("!") }}"#, "True"),
            (r#"{{ messages[0].content.startswith("H") }}"#, "True"),
        ];
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "Hello!".to_string(),
        }];
        for (template, want) in cases {
            let mut tok = make_test_tokenizer();
            tok.chat_template = Some(template.to_string());
            let got = apply_chat_template(&tok, &messages, false)
                .unwrap_or_else(|e| panic!("{template} failed to render: {e:#}"));
            assert_eq!(got, want, "template: {template}");
        }
    }

    /// A dict method reached through `.items()` inside a `for` unpack, which
    /// is how tool-call templates render an argument map. Separate from the
    /// scalar cases above because the failure mode differs: this one breaks
    /// iteration rather than a single substitution.
    #[test]
    fn chat_template_may_iterate_dict_items() {
        let mut tok = make_test_tokenizer();
        tok.chat_template =
            Some("{% for k, v in messages[0].items() %}{{ k }}={{ v }};{% endfor %}".to_string());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "Hello!".to_string(),
        }];
        let got = apply_chat_template(&tok, &messages, false).expect("items() must render");
        assert!(
            got.contains("role=user") && got.contains("content=Hello!"),
            "expected both pairs, got {got:?}"
        );
    }

    /// `strip_generation_markers` removes `{% generation %}` /
    /// `{% endgeneration %}` block tags (with all whitespace-control
    /// variants) and leaves the contained content untouched. Same
    /// shape as the LFM2.5-VL chat template.
    #[test]
    fn strip_generation_markers_removes_all_variants() {
        let cases = [
            ("{% generation %}", ""),
            ("{%- generation -%}", ""),
            ("{%- generation %}", ""),
            ("{% generation -%}", ""),
            ("{% endgeneration %}", ""),
            ("{%- endgeneration -%}", ""),
            ("a{% generation %}b{% endgeneration %}c", "abc"),
            (
                "before{%- generation -%}inside{%- endgeneration -%}after",
                "beforeinsideafter",
            ),
            ("no markers here", "no markers here"),
        ];
        for (input, want) in cases {
            let got = strip_generation_markers(input);
            assert_eq!(&*got, want, "input: {input:?}");
        }
    }

    /// LFM2.5-VL chat template (carrying `{% generation %}` blocks)
    /// must render without erroring once the markers are stripped.
    /// `BpeTokenizer::from_gguf` runs the strip at load time and
    /// stores the cleaned template; this test mirrors that step on
    /// a hand-built tokenizer so we cover the marker shape end-to-
    /// end without needing a real GGUF.
    #[test]
    fn chat_template_with_generation_block_renders() {
        let mut tok = make_test_tokenizer();
        let raw = "{% for msg in messages %}\
             {%- if msg.role == 'assistant' -%}\
             {%- generation -%}{{ msg.role }}: {{ msg.content }}\n{%- endgeneration -%}\
             {%- else -%}{{ msg.role }}: {{ msg.content }}\n{%- endif -%}\
             {% endfor %}";
        // Mirror the `from_gguf` load-time clean step.
        tok.chat_template = Some(strip_generation_markers(raw).into_owned());
        let messages = vec![
            ChatMessage {
                role: "user".to_string(),
                content: "Hi".to_string(),
            },
            ChatMessage {
                role: "assistant".to_string(),
                content: "Hello!".to_string(),
            },
        ];
        let got = apply_chat_template(&tok, &messages, false).unwrap();
        // The `{%- … -%}` whitespace-stripping variants eat the
        // surrounding newlines; the assertion checks that rendering
        // succeeded AND the user/assistant content lands in order
        // (i.e. the `{% generation %}` block was passthrough, not a
        // syntax error). Newline behavior is governed by the
        // template's strip markers, not by the generation block.
        assert!(
            got.contains("user: Hi") && got.contains("assistant: Hello!"),
            "expected user+assistant content; got {got:?}"
        );
    }

    /// `apply_chat_template` renders multimodal `ChatMessageMultimodal`
    /// messages through a Jinja2 template that mirrors LFM2-VL's
    /// `parse_content` macro: dispatches on `content is string` vs
    /// list-of-items, and emits literal `<image>` for items with
    /// `type == "image"`. Both shapes flow through the same generic
    /// render function so callers don't have to pick a branch
    /// upstream.
    #[test]
    fn chat_template_multimodal_emits_image_marker() {
        let mut tok = make_test_tokenizer();
        // Minimal `parse_content`-shape template: handle string OR
        // list-of-items in the same loop.
        tok.chat_template = Some(
            "{% for msg in messages %}\
             {%- if msg.content is string -%}\
                 {{ msg.role }}: {{ msg.content }}\n\
             {%- else -%}\
                 {{ msg.role }}: \
                 {%- for item in msg.content -%}\
                     {%- if item.type == 'image' -%}<image>\
                     {%- elif item.type == 'text' -%}{{ item.text }}\
                     {%- endif -%}\
                 {%- endfor -%}\n\
             {%- endif -%}\
             {% endfor %}"
                .to_string(),
        );
        // String content path: zero `<image>` markers, content
        // rendered verbatim.
        let text_only = vec![ChatMessage {
            role: "user".to_string(),
            content: "Hi".to_string(),
        }];
        let rendered = apply_chat_template(&tok, &text_only, false).unwrap();
        assert!(
            rendered.contains("user: Hi"),
            "string-content render lost the body: {rendered:?}"
        );
        assert!(
            !rendered.contains("<image>"),
            "string-content render shouldn't emit <image>: {rendered:?}"
        );

        // List-of-items content path: image item emits literal
        // `<image>`; text item emits the text.
        let multimodal = vec![ChatMessageMultimodal {
            role: "user".to_string(),
            content: vec![
                ContentItem::Image,
                ContentItem::Text {
                    text: " Describe.".to_string(),
                },
            ],
        }];
        let rendered = apply_chat_template(&tok, &multimodal, false).unwrap();
        // `{%- for ... -%}` whitespace-strip eats the space after `:`
        // — assert on the marker + text combination, which is what
        // matters for the helper's downstream tokenize+walk.
        assert!(
            rendered.contains("<image> Describe."),
            "list-content render didn't combine items in order: {rendered:?}"
        );
        // Exactly one `<image>` marker — caller will pair it with one
        // image's bytes.
        assert_eq!(
            rendered.matches("<image>").count(),
            1,
            "expected exactly one <image> marker; got {rendered:?}"
        );
    }

    #[test]
    fn test_find_semantic_anchor_indices() {
        use crate::kv_cache::SemanticBoundaryKind;
        let mut tok = make_test_tokenizer();
        // Add special boundary tokens to vocab
        let im_end_id = tok.vocab.len() as u32;
        tok.vocab.push(b"<|im_end|>".to_vec());
        tok.token_to_id.insert(b"<|im_end|>".to_vec(), im_end_id);

        let tool_call_id = tok.vocab.len() as u32;
        tok.vocab.push(b"</tool_call>".to_vec());
        tok.token_to_id
            .insert(b"</tool_call>".to_vec(), tool_call_id);

        let think_id = tok.vocab.len() as u32;
        tok.vocab.push(b"</thought>".to_vec());
        tok.token_to_id.insert(b"</thought>".to_vec(), think_id);

        let image_id = tok.vocab.len() as u32;
        tok.vocab.push(b"<|image_pad|>".to_vec());
        tok.token_to_id.insert(b"<|image_pad|>".to_vec(), image_id);

        let prompt = vec![
            0,
            1,
            2,
            im_end_id,
            3,
            4,
            tool_call_id,
            5,
            think_id,
            image_id,
        ];
        let anchors = tok.find_semantic_anchor_indices(&prompt);

        assert_eq!(anchors.len(), 4);
        assert_eq!(anchors[0], (4, SemanticBoundaryKind::Turn));
        assert_eq!(anchors[1], (7, SemanticBoundaryKind::ToolCall));
        assert_eq!(anchors[2], (9, SemanticBoundaryKind::Thinking));
        assert_eq!(anchors[3], (10, SemanticBoundaryKind::ImageTokens));
    }

    #[test]
    fn test_encode_with_offsets_ascii_and_unicode() {
        let tok = make_gpt2_style_tokenizer();

        // 1. Basic ASCII test
        let text = "Hi world";
        let (tokens, offsets) = tok.encode_with_offsets(text);
        assert_eq!(tokens, tok.encode(text));
        assert_eq!(tokens.len(), offsets.len());
        for off in &offsets {
            assert!(off.byte_start < off.byte_end);
            assert!(off.char_start < off.char_end);
            let slice = &text[off.byte_start..off.byte_end];
            assert!(!slice.is_empty());
        }
        // First token is "Hi" (bytes 0..2, chars 0..2)
        assert_eq!(offsets[0].byte_start, 0);
        assert_eq!(offsets[0].byte_end, 2);
        assert_eq!(offsets[0].char_start, 0);
        assert_eq!(offsets[0].char_end, 2);
        assert_eq!(&text[offsets[0].byte_start..offsets[0].byte_end], "Hi");

        // Second token is " world" (bytes 2..8, chars 2..8)
        assert_eq!(offsets[1].byte_start, 2);
        assert_eq!(offsets[1].byte_end, 8);
        assert_eq!(offsets[1].char_start, 2);
        assert_eq!(offsets[1].char_end, 8);
        assert_eq!(&text[offsets[1].byte_start..offsets[1].byte_end], " world");

        // 2. Multi-byte Unicode test with accents and emojis
        // In UTF-8: 'é' is 2 bytes (1 char), '☕' is 3 bytes (1 char)
        let uni_text = "café ☕ Hi";
        let (uni_tokens, uni_offsets) = tok.encode_with_offsets(uni_text);
        assert_eq!(uni_tokens, tok.encode(uni_text));
        assert_eq!(uni_tokens.len(), uni_offsets.len());

        let mut reconstructed_bytes = Vec::new();
        for off in &uni_offsets {
            assert!(off.byte_start < off.byte_end);
            assert!(off.char_start < off.char_end);
            let byte_slice = &uni_text.as_bytes()[off.byte_start..off.byte_end];
            assert!(!byte_slice.is_empty());
            reconstructed_bytes.extend_from_slice(byte_slice);

            // If the token starts and ends on valid char boundaries, string slicing must match
            if uni_text.is_char_boundary(off.byte_start) && uni_text.is_char_boundary(off.byte_end)
            {
                let char_slice: String = uni_text
                    .chars()
                    .skip(off.char_start)
                    .take(off.char_end - off.char_start)
                    .collect();
                assert_eq!(&uni_text[off.byte_start..off.byte_end], char_slice);
            }
        }
        assert_eq!(reconstructed_bytes, uni_text.as_bytes());

        // 3. Special tokens with BOS
        let mut special_tok = tok;
        special_tok.bos_id = Some(100);
        special_tok.eos_id = Some(101);
        special_tok.add_bos = true;
        special_tok.add_eos = true;

        let (spec_tokens, spec_offsets) = special_tok.encode_special_with_offsets(text, true);
        assert_eq!(spec_tokens.len(), tokens.len() + 2);
        assert_eq!(spec_tokens[0], 100);
        assert_eq!(
            spec_offsets[0],
            TokenOffset {
                char_start: 0,
                char_end: 0,
                byte_start: 0,
                byte_end: 0
            }
        );
        let last_idx = spec_tokens.len() - 1;
        assert_eq!(spec_tokens[last_idx], 101);
        assert_eq!(
            spec_offsets[last_idx],
            TokenOffset {
                char_start: text.chars().count(),
                char_end: text.chars().count(),
                byte_start: text.len(),
                byte_end: text.len()
            }
        );
    }

    const LFM3_CHAT_TEMPLATE: &str = r#"{%- macro tool_to_json(tool) -%}
    {%- set fn = tool.function if tool.function is defined else tool -%}
    {%- set clean = namespace(d={}) -%}
    {%- for k, v in fn.items() -%}
        {%- if k != "defer_loading" -%}
            {%- set clean.d = dict(clean.d, **{k: v}) -%}
        {%- endif -%}
    {%- endfor -%}
    {{- clean.d | tojson -}}
{%- endmacro -%}

{%- macro referenced_tool_to_json(name) -%}
    {%- set found = namespace(tool=none) -%}
    {%- for tool in (tools or []) -%}
        {%- set fn = tool.function if tool.function is defined else tool -%}
        {%- if fn.name == name -%}
            {%- set found.tool = tool -%}
        {%- endif -%}
    {%- endfor -%}
    {%- if found.tool is none -%}
        {{- raise_exception("tool_reference could not be resolved: '" ~ name ~ "' was not found in tools") -}}
    {%- endif -%}
    {{- tool_to_json(found.tool) -}}
{%- endmacro -%}

{{- bos_token -}}
{%- set visible_tools = namespace(items=[]) -%}
{%- for tool in (tools or []) -%}
    {%- set fn = tool.function if tool.function is defined else tool -%}
    {%- if not fn.get("defer_loading", false) -%}
        {%- set visible_tools.items = visible_tools.items + [tool] -%}
    {%- endif -%}
{%- endfor -%}
{%- if messages[0]["role"] == "system" or visible_tools.items -%}
    {{- "<|im_start|>system\n" -}}
    {%- if messages[0]["role"] == "system" -%}
        {{- messages[0]["content"] -}}
    {%- endif -%}
    {%- if visible_tools.items -%}
        {%- if messages[0]["role"] == "system" -%}
            {{- "\n" -}}
        {%- endif -%}
        {{- "<tools>" -}}
        {%- for tool in visible_tools.items -%}
            {{- "\n" ~ tool_to_json(tool) -}}
        {%- endfor -%}
        {{- "\n</tools>" -}}
    {%- endif -%}
    {{- "<|im_end|>\n" -}}
{%- endif -%}
{%- for message in messages -%}
    {%- if message["role"] == "user" -%}
        {{- "<|im_start|>user\n" ~ message["content"] ~ "<|im_end|>\n" -}}
    {%- elif message["role"] == "assistant" -%}
        {{- "<|im_start|>assistant\n" -}}
        {{- "<think>\n" ~ message.get("reasoning_content", "") ~ "</think>\n" -}}
        {%- if message["content"] -%}
            {{- message["content"] -}}
        {%- endif -%}
        {%- for tool_call in message.get("tool_calls", []) -%}
            {%- if loop.first and message["content"] -%}
                {{- "\n" -}}
            {%- endif -%}
            {%- if tool_call.function is defined -%}
                {%- set tool_call = tool_call.function -%}
            {%- endif -%}
            {{- "<tool_call>\n<function=" ~ tool_call.name ~ ">\n" -}}
            {%- for k, v in tool_call.arguments.items() -%}
                {{- "<parameter=" ~ k ~ ">\n" -}}
                {{- v if v is string else (v | tojson) -}}
                {{- "\n</parameter>\n" -}}
            {%- endfor -%}
            {{- "</function>\n</tool_call>" -}}
            {%- if not loop.last -%}
                {{- "\n" -}}
            {%- endif -%}
        {%- endfor -%}
        {{- "<|im_end|>\n" -}}
    {%- elif message["role"] == "tool" -%}
        {%- set ns = namespace(tool_refs=[], text_parts=[]) -%}
        {%- if message["content"] is string -%}
            {%- set ns.text_parts = [message["content"]] -%}
        {%- else -%}
            {%- for item in message["content"] -%}
                {%- if item["type"] == "tool_reference" -%}
                    {%- set ref_name = item.get("tool_name") or item.get("name") -%}
                    {%- set ns.tool_refs = ns.tool_refs + [ref_name] -%}
                {%- elif item["type"] == "text" -%}
                    {%- set ns.text_parts = ns.text_parts + [item["text"]] -%}
                {%- endif -%}
            {%- endfor -%}
        {%- endif -%}
        {{- "<|im_start|>tool\n" -}}
        {%- if ns.tool_refs -%}
            {{- "<additional_tools>\n" -}}
            {%- for ref_name in ns.tool_refs -%}
                {{- referenced_tool_to_json(ref_name) ~ "\n" -}}
            {%- endfor -%}
            {{- "</additional_tools>" -}}
            {%- if ns.text_parts -%}
                {{- "\n" -}}
            {%- endif -%}
        {%- endif -%}
        {%- if ns.text_parts -%}
            {{- "<tool_response>\n" ~ (ns.text_parts | join("\n")) ~ "\n</tool_response>" -}}
        {%- endif -%}
        {{- "<|im_end|>\n" -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- "<|im_start|>assistant\n<think>\n" -}}
{%- endif -%}"#;

    /// The two ways a tool definition reaches a prompt (the chat template's `tool_to_json` and
    /// `tools::format_tool_def`) must print the same text, key order and spacing included.
    #[test]
    fn format_tool_def_matches_the_chat_templates_rendering() {
        use crate::tools::ToolDef;
        let mut tok = make_gpt2_style_tokenizer();
        tok.chat_template = Some(LFM3_CHAT_TEMPLATE.to_string());
        tok.vocab[0] = b"<|startoftext|>".to_vec();
        tok.bos_id = Some(0);
        let tool = ToolDef::new(
            "get_weather",
            Some("Get <weather>, \"now\" & it's there".to_string()),
            serde_json::json!({
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City"},
                    "days": {"type": "integer"}
                },
                "required": ["city"]
            }),
        );
        let rendered = apply_chat_template_with_tools(
            &tok,
            &[crate::tools::ToolChatMessage::text("user", "hi")],
            std::slice::from_ref(&tool),
            false,
        )
        .unwrap();
        let line = crate::tools::format_tool_def(&tool);
        assert!(
            rendered.contains(&format!("<tools>\n{line}\n</tools>")),
            "format_tool_def: {line}\nrendered:\n{rendered}"
        );
    }

    /// A template that only knows `tool_reference` parts is not one that filters deferred
    /// tools out of `tools` itself: only a template that reads `defer_loading` is.
    #[test]
    fn a_tool_reference_only_template_does_not_leak_deferred_tools() {
        use crate::tools::ToolDef;
        let mut tok = make_gpt2_style_tokenizer();
        tok.chat_template = Some(
            "{# handles tool_reference parts #}{%- for t in tools -%}[{{ t.name }}]{%- endfor -%}"
                .to_string(),
        );
        let schema = serde_json::json!({"type": "object", "properties": {}});
        let tools = vec![
            ToolDef::new("shown", None, schema.clone()),
            ToolDef::new("withheld", None, schema).with_defer_loading(true),
        ];
        let rendered = apply_chat_template_with_tools(
            &tok,
            &[crate::tools::ToolChatMessage::text("user", "hi")],
            &tools,
            false,
        )
        .unwrap();
        assert_eq!(rendered, "[shown]");

        // A tool_reference to a deferred tool still expands on a template that mentions
        // `tool_reference` without `defer_loading`.
        tok.chat_template = Some(
            "{# handles tool_reference parts #}{%- for m in messages -%}{{ m.content }}{%- endfor -%}"
                .to_string(),
        );
        let ref_rendered = apply_chat_template_with_tools(
            &tok,
            &[crate::tools::ToolChatMessage::tool_references(
                ["withheld"],
                None,
            )],
            &tools,
            false,
        )
        .unwrap();
        assert!(
            ref_rendered.contains("<additional_tools>") && ref_rendered.contains("\"withheld\""),
            "ref_rendered: {ref_rendered}"
        );

        // a template that reads `defer_loading` receives every tool and decides itself
        tok.chat_template = Some(
            "{%- for t in tools -%}[{{ t.name }}{{ ':d' if t.defer_loading }}]{%- endfor -%}"
                .to_string(),
        );
        let rendered = apply_chat_template_with_tools(
            &tok,
            &[crate::tools::ToolChatMessage::text("user", "hi")],
            &tools,
            false,
        )
        .unwrap();
        assert_eq!(rendered, "[shown][withheld:d]");
    }

    #[test]
    fn test_lfm3_chat_template_with_tools_and_deferred_references() {
        use crate::tools::{ToolCall, ToolChatMessage, ToolContentPart, ToolDef};

        let mut tok = make_gpt2_style_tokenizer();
        tok.chat_template = Some(LFM3_CHAT_TEMPLATE.to_string());
        tok.vocab[0] = b"<|startoftext|>".to_vec();
        tok.bos_id = Some(0);

        let tools = vec![
            ToolDef::new(
                "search_tools",
                Some("Search available tools".to_string()),
                serde_json::json!({
                    "type": "object",
                    "properties": { "query": { "type": "string" } }
                }),
            ),
            ToolDef::new(
                "get_weather",
                Some("Get weather for a city".to_string()),
                serde_json::json!({
                    "type": "object",
                    "properties": {
                        "city": { "type": "string" },
                        "days": { "type": "integer" }
                    }
                }),
            )
            .with_defer_loading(true),
        ];

        let messages = vec![
            ToolChatMessage::text("system", "You are a helpful assistant."),
            ToolChatMessage::text("user", "What is the weather in Tokyo?"),
            ToolChatMessage::assistant_calls(
                "",
                vec![ToolCall {
                    name: "search_tools".to_string(),
                    arguments: serde_json::json!({ "query": "weather" }),
                }],
            )
            .with_reasoning("I need to find a weather tool first.\n"),
            ToolChatMessage::tool_result_parts(
                vec![
                    ToolContentPart::ToolReference {
                        name: "get_weather".to_string(),
                    },
                    ToolContentPart::Text {
                        text: "{\"found\": [\"get_weather\"]}".to_string(),
                    },
                ],
                Some("search_tools".to_string()),
            ),
        ];

        let rendered = apply_chat_template_with_tools(&tok, &messages, &tools, true)
            .expect("LFM3 template should render cleanly");

        // Visible tool is in <tools>, deferred tool is excluded from <tools>
        assert!(
            rendered.contains("<tools>\n{\"description\": \"Search available tools\""),
            "rendered:\n{rendered}"
        );
        assert!(!rendered.contains("defer_loading"), "rendered:\n{rendered}");
        let tools_section_end = rendered.find("</tools>").expect("has </tools>");
        assert!(
            !rendered[..tools_section_end].contains("get_weather"),
            "rendered:\n{rendered}"
        );

        // Assistant turn renders <think> and LFM3 XML <tool_call>
        assert!(
            rendered.contains(
                "<|im_start|>assistant\n<think>\nI need to find a weather tool first.\n</think>\n<tool_call>\n<function=search_tools>\n<parameter=query>\nweather\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
            ),
            "rendered:\n{rendered}"
        );

        // Tool response renders <additional_tools> followed by <tool_response>
        assert!(
            rendered.contains(
                "<|im_start|>tool\n<additional_tools>\n{\"description\": \"Get weather for a city\""
            ),
            "rendered:\n{rendered}"
        );
        assert!(
            rendered.contains(
                "</additional_tools>\n<tool_response>\n{\"found\": [\"get_weather\"]}\n</tool_response><|im_end|>\n"
            ),
            "rendered:\n{rendered}"
        );

        // Generation prompt opens assistant thinking block
        assert!(
            rendered.ends_with("<|im_start|>assistant\n<think>\n"),
            "rendered:\n{rendered}"
        );
    }

    #[test]
    fn test_lfm3_chat_template_unresolved_tool_reference_errors() {
        use crate::tools::{ToolChatMessage, ToolDef};

        let mut tok = make_gpt2_style_tokenizer();
        tok.chat_template = Some(LFM3_CHAT_TEMPLATE.to_string());

        let tools = vec![ToolDef::new(
            "search_tools",
            Some("Search available tools".to_string()),
            serde_json::json!({"type": "object"}),
        )];

        let messages = vec![
            ToolChatMessage::text("user", "Find tool"),
            ToolChatMessage::tool_references(
                vec!["nonexistent_tool".to_string()],
                Some("search_tools".to_string()),
            ),
        ];

        let err = apply_chat_template_with_tools(&tok, &messages, &tools, true)
            .expect_err("Unresolved tool_reference should raise an exception");
        assert!(
            format!("{err:#}").contains("tool_reference could not be resolved"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn test_lfm3_chat_template_expands_string_tool_reference_and_additional_tools() {
        use crate::tools::{ToolChatMessage, ToolDef};

        let mut tok = make_gpt2_style_tokenizer();
        tok.chat_template = Some(LFM3_CHAT_TEMPLATE.to_string());

        let search_tool = ToolDef::new(
            "search_tools",
            Some("Search available tools".to_string()),
            serde_json::json!({"type": "object"}),
        );
        let weather_tool = ToolDef::new(
            "get_weather",
            Some("Get weather for a city".to_string()),
            serde_json::json!({
                "type": "object",
                "properties": {"city": {"type": "string"}}
            }),
        )
        .with_defer_loading(true);

        // 1. Plain `ChatMessage` (as passed by `CeraEngine::apply_chat_template_with_tools`
        //    in `cera-ffi` and `Tokenizer::apply_chat_template_with_tools` in `cera-wasm`)
        //    with JSON-serialized `tool_reference` content.
        let chat_messages = vec![
            ChatMessage {
                role: "user".to_string(),
                content: "Weather in Paris?".to_string(),
            },
            ChatMessage {
                role: "tool".to_string(),
                content: r#"[{"type":"tool_reference","tool_name":"get_weather"},{"type":"text","text":"found get_weather"}]"#.to_string(),
            },
        ];
        let rendered_chat = apply_chat_template_with_tools(
            &tok,
            &chat_messages,
            &[search_tool.clone(), weather_tool.clone()],
            true,
        )
        .expect("ChatMessage tool_reference should render cleanly on LFM3 template");
        assert!(
            rendered_chat
                .contains("<additional_tools>\n{\"description\": \"Get weather for a city\""),
            "rendered_chat:\n{rendered_chat}"
        );
        assert!(
            rendered_chat.contains(
                "</additional_tools>\n<tool_response>\nfound get_weather\n</tool_response>"
            ),
            "rendered_chat:\n{rendered_chat}"
        );

        // 2. `ToolChatMessage::with_additional_tools` supplies the deferred tool definition
        //    directly on the tool message without requiring it in `tools`.
        let tool_messages = vec![
            ToolChatMessage::text("user", "Weather in Paris?"),
            ToolChatMessage::tool_result("found get_weather", Some("search_tools".to_string()))
                .with_additional_tools(vec![weather_tool]),
        ];
        let rendered_with_additional =
            apply_chat_template_with_tools(&tok, &tool_messages, &[search_tool], true)
                .expect("with_additional_tools should render cleanly on LFM3 template");
        assert!(
            rendered_with_additional
                .contains("<additional_tools>\n{\"description\": \"Get weather for a city\""),
            "rendered_with_additional:\n{rendered_with_additional}"
        );
        assert!(
            rendered_with_additional.contains(
                "</additional_tools>\n<tool_response>\nfound get_weather\n</tool_response>"
            ),
            "rendered_with_additional:\n{rendered_with_additional}"
        );
    }
}
