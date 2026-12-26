//! Zero-dependency, model-agnostic JSON Schema, Tool-Call Dispatch, and Discrete/Continuous
//! Action Constraint Compiler targeting [`GrammarBitmaskFsm`].
//!
//! Unifies three constrained-execution domains under one layer in `synop-serve`:
//! 1. **Structured JSON & Tool Calling** (`JsonSchemaNode`, `ToolCallDispatch`) compiled via
//!    byte-class NFA -> subset-constructed Char-DFA -> token-boundary BFS + dead-state pruning
//!    into 1-bit [`BitPackedWord`]-compressed [`GrammarBitmaskFsm`].
//! 2. **Discrete Action-Token Chunks** (`compile_action_chunk_fsm`) enforcing exact per-step
//!    action-bin token ranges followed by accepting EOS closure.
//! 3. **Continuous Action Safety Bounds** (`ActionConstraintMode::ContinuousSafetyBounds`)
//!    delegating joint clamping and delta-rate enforcement to [`ActionSafetyBounds`].

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use synop_compute::{ComputeContext, DenseTensor};
use synop_dtype::{BitPackedSliceCodec, BitPackedWord};
use synop_model::ActionSafetyBounds;

use crate::core::sched::{SeqId, ServeError, ServeResult};

use super::GrammarBitmaskFsm;

// ============================================================================
// Schema AST Types
// ============================================================================

/// A named field inside a [`JsonSchemaNode::Object`] or [`ToolSchemaDef`] parameter list.
#[derive(Clone, Debug, PartialEq)]
pub struct JsonSchemaField {
    pub name: String,
    pub schema: JsonSchemaNode,
    pub required: bool,
}

/// A single callable tool definition inside [`JsonSchemaNode::ToolCallDispatch`].
#[derive(Clone, Debug, PartialEq)]
pub struct ToolSchemaDef {
    pub name: String,
    pub description: String,
    pub parameters: Vec<JsonSchemaField>,
}

/// Model-agnostic structured output / function-calling schema AST.
#[derive(Clone, Debug, PartialEq)]
pub enum JsonSchemaNode {
    Object {
        fields: Vec<JsonSchemaField>,
    },
    StringEnum(Vec<String>),
    String {
        min_len: usize,
        max_len: usize,
    },
    Integer {
        min: Option<i64>,
        max: Option<i64>,
    },
    Number,
    Boolean,
    Null,
    Array {
        item: Box<JsonSchemaNode>,
        min_items: usize,
        max_items: usize,
    },
    ToolCallDispatch {
        tools: Vec<ToolSchemaDef>,
    },
}

impl JsonSchemaNode {
    /// Parses a standard JSON Schema document (supporting `type`, `properties`, `required`,
    /// `enum`, `items`, `minItems`, `maxItems`, `minimum`, `maximum`, `minLength`, `maxLength`)
    /// into a [`JsonSchemaNode`] with zero external dependencies while preserving property order.
    pub fn from_json_schema_str(s: &str) -> ServeResult<Self> {
        let val = OrderedJson::parse(s)?;
        Self::from_ordered_json(&val)
    }

    fn from_ordered_json(val: &OrderedJson) -> ServeResult<Self> {
        let entries = match val {
            OrderedJson::Object(entries) => entries,
            _ => {
                return Err(ServeError::GrammarFsmInvalid(
                    "JSON schema root/node must be a JSON object",
                ));
            }
        };

        let find = |key: &str| -> Option<&OrderedJson> {
            entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
        };

        // `enum` takes precedence (commonly paired with `"type": "string"` or standalone).
        if let Some(enum_val) = find("enum") {
            let items = match enum_val {
                OrderedJson::Array(arr) if !arr.is_empty() => arr,
                _ => {
                    return Err(ServeError::GrammarFsmInvalid(
                        "JSON schema `enum` must be a non-empty array of strings",
                    ));
                }
            };
            let mut literals = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    OrderedJson::String(st) => literals.push(st.clone()),
                    _ => {
                        return Err(ServeError::GrammarFsmInvalid(
                            "JSON schema `enum` values must be strings",
                        ));
                    }
                }
            }
            return Ok(Self::StringEnum(literals));
        }

        let inferred_type = if let Some(t) = find("type") {
            match t {
                OrderedJson::String(ts) => ts.as_str(),
                _ => {
                    return Err(ServeError::GrammarFsmInvalid(
                        "JSON schema `type` must be a string",
                    ));
                }
            }
        } else if find("properties").is_some() {
            "object"
        } else if find("items").is_some() {
            "array"
        } else {
            return Err(ServeError::GrammarFsmInvalid(
                "JSON schema object missing `type`, `enum`, `properties`, or `items`",
            ));
        };

        match inferred_type {
            "object" => {
                let mut required_set: HashSet<String> = HashSet::new();
                if let Some(req_val) = find("required") {
                    match req_val {
                        OrderedJson::Array(arr) => {
                            for item in arr {
                                match item {
                                    OrderedJson::String(name) => {
                                        required_set.insert(name.clone());
                                    }
                                    _ => {
                                        return Err(ServeError::GrammarFsmInvalid(
                                            "JSON schema `required` entries must be strings",
                                        ));
                                    }
                                }
                            }
                        }
                        _ => {
                            return Err(ServeError::GrammarFsmInvalid(
                                "JSON schema `required` must be an array",
                            ));
                        }
                    }
                }

                let mut fields = Vec::new();
                if let Some(props_val) = find("properties") {
                    match props_val {
                        OrderedJson::Object(prop_entries) => {
                            for (name, prop_schema) in prop_entries {
                                let schema = Self::from_ordered_json(prop_schema)?;
                                let required = required_set.contains(name);
                                fields.push(JsonSchemaField {
                                    name: name.clone(),
                                    schema,
                                    required,
                                });
                            }
                        }
                        _ => {
                            return Err(ServeError::GrammarFsmInvalid(
                                "JSON schema `properties` must be an object",
                            ));
                        }
                    }
                }
                Ok(Self::Object { fields })
            }
            "string" => {
                let min_len = match find("minLength") {
                    Some(v) => v.as_usize()?,
                    None => 0,
                };
                let max_len = match find("maxLength") {
                    Some(v) => v.as_usize()?,
                    None => usize::MAX,
                };
                if min_len > max_len {
                    return Err(ServeError::GrammarFsmInvalid(
                        "JSON schema `minLength` exceeds `maxLength`",
                    ));
                }
                Ok(Self::String { min_len, max_len })
            }
            "integer" => {
                let min = match find("minimum") {
                    Some(v) => Some(v.as_i64()?),
                    None => None,
                };
                let max = match find("maximum") {
                    Some(v) => Some(v.as_i64()?),
                    None => None,
                };
                if let (Some(lo), Some(hi)) = (min, max) {
                    if lo > hi {
                        return Err(ServeError::GrammarFsmInvalid(
                            "JSON schema `minimum` exceeds `maximum`",
                        ));
                    }
                }
                Ok(Self::Integer { min, max })
            }
            "number" => Ok(Self::Number),
            "boolean" => Ok(Self::Boolean),
            "null" => Ok(Self::Null),
            "array" => {
                let item_val = find("items").ok_or(ServeError::GrammarFsmInvalid(
                    "JSON schema `array` requires `items`",
                ))?;
                let item = Box::new(Self::from_ordered_json(item_val)?);
                let min_items = match find("minItems") {
                    Some(v) => v.as_usize()?,
                    None => 0,
                };
                let max_items = match find("maxItems") {
                    Some(v) => v.as_usize()?,
                    None => usize::MAX,
                };
                if min_items > max_items {
                    return Err(ServeError::GrammarFsmInvalid(
                        "JSON schema `minItems` exceeds `maxItems`",
                    ));
                }
                Ok(Self::Array {
                    item,
                    min_items,
                    max_items,
                })
            }
            _ => Err(ServeError::GrammarFsmInvalid("unsupported JSON schema `type`")),
        }
    }
}

// ============================================================================
// Minimal Zero-Dependency Order-Preserving RFC 8259 JSON Parser
// ============================================================================

enum OrderedJson {
    Null,
    Bool,
    Int(i64),
    Float(f64),
    String(String),
    Array(Vec<OrderedJson>),
    Object(Vec<(String, OrderedJson)>),
}

impl OrderedJson {
    fn parse(input: &str) -> ServeResult<Self> {
        let mut p = MiniJsonParser {
            bytes: input.as_bytes(),
            pos: 0,
            depth: 0,
        };
        let v = p.parse_value()?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(ServeError::GrammarFsmInvalid(
                "unexpected trailing tokens in JSON schema",
            ));
        }
        Ok(v)
    }

    fn as_i64(&self) -> ServeResult<i64> {
        match *self {
            Self::Int(v) => Ok(v),
            Self::Float(f) if f.is_finite() && f.fract() == 0.0 => {
                if f >= (i64::MIN as f64) && f <= (i64::MAX as f64) {
                    Ok(f as i64)
                } else {
                    Err(ServeError::GrammarFsmInvalid("integer bound out of i64 range"))
                }
            }
            _ => Err(ServeError::GrammarFsmInvalid(
                "expected integer value in JSON schema",
            )),
        }
    }

    fn as_usize(&self) -> ServeResult<usize> {
        let v = self.as_i64()?;
        usize::try_from(v).map_err(|_| {
            ServeError::GrammarFsmInvalid("expected non-negative integer length in JSON schema")
        })
    }
}

struct MiniJsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> MiniJsonParser<'a> {
    const MAX_DEPTH: usize = 128;

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self) -> ServeResult<OrderedJson> {
        self.skip_ws();
        let b = self
            .peek()
            .ok_or(ServeError::GrammarFsmInvalid("unexpected EOF in JSON schema"))?;
        match b {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(OrderedJson::String),
            b't' => self.parse_literal(b"true", OrderedJson::Bool),
            b'f' => self.parse_literal(b"false", OrderedJson::Bool),
            b'n' => self.parse_literal(b"null", OrderedJson::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(ServeError::GrammarFsmInvalid("unexpected token in JSON schema")),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: OrderedJson) -> ServeResult<OrderedJson> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(ServeError::GrammarFsmInvalid("invalid literal in JSON schema"))
        }
    }

    fn parse_object(&mut self) -> ServeResult<OrderedJson> {
        if self.depth >= Self::MAX_DEPTH {
            return Err(ServeError::GrammarFsmInvalid(
                "JSON schema nesting depth exceeded",
            ));
        }
        self.depth += 1;
        self.pos += 1; // '{'
        self.skip_ws();
        let mut entries = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(OrderedJson::Object(entries));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(ServeError::GrammarFsmInvalid(
                    "expected object key string in JSON schema",
                ));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(ServeError::GrammarFsmInvalid(
                    "expected ':' after object key in JSON schema",
                ));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            // Preserve first-insertion order while letting later duplicate keys overwrite.
            if let Some(existing) = entries.iter_mut().find(|(k, _)| *k == key) {
                existing.1 = val;
            } else {
                entries.push((key, val));
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(OrderedJson::Object(entries));
                }
                _ => {
                    return Err(ServeError::GrammarFsmInvalid(
                        "expected ',' or '}' in JSON schema object",
                    ));
                }
            }
        }
    }

    fn parse_array(&mut self) -> ServeResult<OrderedJson> {
        if self.depth >= Self::MAX_DEPTH {
            return Err(ServeError::GrammarFsmInvalid(
                "JSON schema nesting depth exceeded",
            ));
        }
        self.depth += 1;
        self.pos += 1; // '['
        self.skip_ws();
        let mut arr = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(OrderedJson::Array(arr));
        }
        loop {
            let val = self.parse_value()?;
            arr.push(val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(OrderedJson::Array(arr));
                }
                _ => {
                    return Err(ServeError::GrammarFsmInvalid(
                        "expected ',' or ']' in JSON schema array",
                    ));
                }
            }
        }
    }

    fn parse_hex4(&mut self) -> ServeResult<u16> {
        if self.pos + 4 > self.bytes.len() {
            return Err(ServeError::GrammarFsmInvalid(
                "incomplete \\uXXXX escape in JSON schema",
            ));
        }
        let mut v = 0u16;
        for _ in 0..4 {
            let b = self.bytes[self.pos];
            self.pos += 1;
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => {
                    return Err(ServeError::GrammarFsmInvalid(
                        "invalid hex digit in JSON schema escape",
                    ));
                }
            };
            v = (v << 4) | d;
        }
        Ok(v)
    }

    fn parse_string(&mut self) -> ServeResult<String> {
        self.pos += 1; // opening '"'
        let mut out = String::new();
        let mut chunk_start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                if self.pos > chunk_start {
                    let s = core::str::from_utf8(&self.bytes[chunk_start..self.pos])
                        .map_err(|_| ServeError::GrammarFsmInvalid("invalid UTF-8 in JSON schema"))?;
                    out.push_str(s);
                }
                self.pos += 1;
                return Ok(out);
            } else if b == b'\\' {
                if self.pos > chunk_start {
                    let s = core::str::from_utf8(&self.bytes[chunk_start..self.pos])
                        .map_err(|_| ServeError::GrammarFsmInvalid("invalid UTF-8 in JSON schema"))?;
                    out.push_str(s);
                }
                self.pos += 1;
                let esc = self
                    .peek()
                    .ok_or(ServeError::GrammarFsmInvalid("unterminated escape in JSON schema"))?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hi = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&hi) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err(ServeError::GrammarFsmInvalid(
                                    "unpaired UTF-16 high surrogate in JSON schema",
                                ));
                            }
                            self.pos += 2;
                            let lo = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&lo) {
                                return Err(ServeError::GrammarFsmInvalid(
                                    "invalid UTF-16 low surrogate in JSON schema",
                                ));
                            }
                            let cp = 0x10000
                                + (((hi as u32 - 0xD800) << 10) | (lo as u32 - 0xDC00));
                            let ch = char::from_u32(cp).ok_or(ServeError::GrammarFsmInvalid(
                                "invalid unicode scalar in JSON schema",
                            ))?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&hi) {
                            return Err(ServeError::GrammarFsmInvalid(
                                "unexpected UTF-16 low surrogate in JSON schema",
                            ));
                        } else {
                            let ch = char::from_u32(hi as u32).ok_or(
                                ServeError::GrammarFsmInvalid("invalid unicode scalar in JSON schema"),
                            )?;
                            out.push(ch);
                        }
                    }
                    _ => {
                        return Err(ServeError::GrammarFsmInvalid(
                            "unknown escape sequence in JSON schema",
                        ));
                    }
                }
                chunk_start = self.pos;
            } else if b < 0x20 {
                return Err(ServeError::GrammarFsmInvalid(
                    "unescaped control character in JSON schema string",
                ));
            } else {
                self.pos += 1;
            }
        }
        Err(ServeError::GrammarFsmInvalid(
            "unterminated string in JSON schema",
        ))
    }

    fn parse_number(&mut self) -> ServeResult<OrderedJson> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(ServeError::GrammarFsmInvalid("invalid number in JSON schema")),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(ServeError::GrammarFsmInvalid(
                    "expected digit after '.' in JSON schema number",
                ));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(ServeError::GrammarFsmInvalid(
                    "expected digit in exponent in JSON schema number",
                ));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let s = core::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| ServeError::GrammarFsmInvalid("invalid UTF-8 in JSON schema number"))?;
        if !is_float {
            if let Ok(iv) = s.parse::<i64>() {
                return Ok(OrderedJson::Int(iv));
            }
        }
        let fv: f64 = s
            .parse()
            .map_err(|_| ServeError::GrammarFsmInvalid("number parse failed in JSON schema"))?;
        if !fv.is_finite() {
            return Err(ServeError::GrammarFsmInvalid(
                "non-finite number in JSON schema",
            ));
        }
        Ok(OrderedJson::Float(fv))
    }
}

// ============================================================================
// Byte-Set NFA & Determinized Byte-Class Character DFA
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ByteSet([u64; 4]);

impl ByteSet {
    const EMPTY: Self = Self([0; 4]);

    const fn single(b: u8) -> Self {
        let mut words = [0u64; 4];
        words[(b >> 6) as usize] = 1u64 << (b & 63);
        Self(words)
    }

    fn range(lo: u8, hi: u8) -> Self {
        let mut s = Self::EMPTY;
        if lo <= hi {
            for b in lo..=hi {
                s.insert(b);
            }
        }
        s
    }

    fn from_bytes(bytes: &[u8]) -> Self {
        let mut s = Self::EMPTY;
        for &b in bytes {
            s.insert(b);
        }
        s
    }

    #[inline]
    fn insert(&mut self, b: u8) {
        self.0[(b >> 6) as usize] |= 1u64 << (b & 63);
    }

    #[inline]
    fn contains(&self, b: u8) -> bool {
        ((self.0[(b >> 6) as usize] >> (b & 63)) & 1) != 0
    }

    fn whitespace() -> Self {
        Self::from_bytes(b" \t\n\r")
    }

    fn digits() -> Self {
        Self::range(b'0', b'9')
    }

    fn nonzero_digits() -> Self {
        Self::range(b'1', b'9')
    }

    fn hex_digits() -> Self {
        let mut s = Self::range(b'0', b'9');
        for b in b'a'..=b'f' {
            s.insert(b);
        }
        for b in b'A'..=b'F' {
            s.insert(b);
        }
        s
    }

    fn json_unescaped_ascii() -> Self {
        let mut s = Self::range(0x20, 0x7F);
        // Exclude `"` (0x22) and `\` (0x5C).
        s.0[0] &= !(1u64 << b'"');
        s.0[1] &= !(1u64 << (b'\\' - 64));
        s
    }

    fn json_simple_escape() -> Self {
        Self::from_bytes(b"\"\\/bfnrt")
    }

    fn utf8_cont() -> Self {
        Self::range(0x80, 0xBF)
    }

    fn utf8_lead2() -> Self {
        Self::range(0xC2, 0xDF)
    }

    fn utf8_lead3_mid() -> Self {
        let mut s = Self::range(0xE1, 0xEC);
        s.insert(0xEE);
        s.insert(0xEF);
        s
    }

    fn utf8_lead4_mid() -> Self {
        Self::range(0xF1, 0xF3)
    }
}

struct NfaState {
    eps: Vec<u32>,
    trans: Vec<(ByteSet, u32)>,
}

struct NfaBuilder {
    states: Vec<NfaState>,
}

impl NfaBuilder {
    const MAX_EXACT_STRING_UNROLL: usize = 512;
    const MAX_EXACT_ARRAY_UNROLL: usize = 64;

    fn new() -> Self {
        Self { states: Vec::new() }
    }

    fn new_state(&mut self) -> u32 {
        let id = self.states.len() as u32;
        self.states.push(NfaState {
            eps: Vec::new(),
            trans: Vec::new(),
        });
        id
    }

    fn add_eps(&mut self, from: u32, to: u32) {
        self.states[from as usize].eps.push(to);
    }

    fn add_trans(&mut self, from: u32, set: ByteSet, to: u32) {
        self.states[from as usize].trans.push((set, to));
    }

    fn add_byte(&mut self, from: u32, b: u8, to: u32) {
        self.add_trans(from, ByteSet::single(b), to);
    }

    /// Emits optional RFC 8259 whitespace `[ \t\n\r]*` on a fresh isolated state.
    fn emit_ws(&mut self, start: u32) -> u32 {
        let ws = self.new_state();
        self.add_eps(start, ws);
        self.add_trans(ws, ByteSet::whitespace(), ws);
        ws
    }

    fn emit_literal_bytes(&mut self, mut cur: u32, bytes: &[u8]) -> u32 {
        for &b in bytes {
            let nxt = self.new_state();
            self.add_byte(cur, b, nxt);
            cur = nxt;
        }
        cur
    }

    fn emit_json_string_literal(&mut self, start: u32, value: &str) -> u32 {
        let mut encoded = Vec::with_capacity(value.len() + 2);
        encoded.push(b'"');
        for ch in value.chars() {
            match ch {
                '"' => encoded.extend_from_slice(b"\\\""),
                '\\' => encoded.extend_from_slice(b"\\\\"),
                '\u{0008}' => encoded.extend_from_slice(b"\\b"),
                '\u{000C}' => encoded.extend_from_slice(b"\\f"),
                '\n' => encoded.extend_from_slice(b"\\n"),
                '\r' => encoded.extend_from_slice(b"\\r"),
                '\t' => encoded.extend_from_slice(b"\\t"),
                c if (c as u32) < 0x20 => {
                    let esc = format!("\\u{:04x}", c as u32);
                    encoded.extend_from_slice(esc.as_bytes());
                }
                c => {
                    let mut buf = [0u8; 4];
                    encoded.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        encoded.push(b'"');
        self.emit_literal_bytes(start, &encoded)
    }

    /// Emits one valid RFC 8259 JSON string character (unescaped ASCII, escape sequence,
    /// `\uXXXX`, or valid RFC 3629 multi-byte UTF-8 sequence).
    fn emit_one_json_string_char(&mut self, from: u32, to: u32) {
        // 1. Unescaped printable ASCII (excluding `"` and `\`).
        self.add_trans(from, ByteSet::json_unescaped_ascii(), to);

        // 2. Escape sequences (`\"`, `\\`, `\/`, `\b`, `\f`, `\n`, `\r`, `\t`, `\uXXXX`).
        let esc = self.new_state();
        self.add_byte(from, b'\\', esc);
        self.add_trans(esc, ByteSet::json_simple_escape(), to);
        let u_st = self.new_state();
        self.add_byte(esc, b'u', u_st);
        let h1 = self.new_state();
        let h2 = self.new_state();
        let h3 = self.new_state();
        let hex = ByteSet::hex_digits();
        self.add_trans(u_st, hex, h1);
        self.add_trans(h1, hex, h2);
        self.add_trans(h2, hex, h3);
        self.add_trans(h3, hex, to);

        // 3. Valid multi-byte UTF-8 sequences (RFC 3629).
        let cont = ByteSet::utf8_cont();
        let c1 = self.new_state();
        self.add_trans(c1, cont, to);

        // 2-byte UTF-8: [C2..=DF][80..=BF]
        self.add_trans(from, ByteSet::utf8_lead2(), c1);

        // 3-byte UTF-8:
        let c2_e0 = self.new_state();
        self.add_byte(from, 0xE0, c2_e0);
        self.add_trans(c2_e0, ByteSet::range(0xA0, 0xBF), c1);

        let c2_mid = self.new_state();
        self.add_trans(from, ByteSet::utf8_lead3_mid(), c2_mid);
        self.add_trans(c2_mid, cont, c1);

        let c2_ed = self.new_state();
        self.add_byte(from, 0xED, c2_ed);
        self.add_trans(c2_ed, ByteSet::range(0x80, 0x9F), c1);

        // 4-byte UTF-8:
        let c3_f0 = self.new_state();
        self.add_byte(from, 0xF0, c3_f0);
        self.add_trans(c3_f0, ByteSet::range(0x90, 0xBF), c2_mid);

        let c3_mid = self.new_state();
        self.add_trans(from, ByteSet::utf8_lead4_mid(), c3_mid);
        self.add_trans(c3_mid, cont, c2_mid);

        let c3_f4 = self.new_state();
        self.add_byte(from, 0xF4, c3_f4);
        self.add_trans(c3_f4, ByteSet::range(0x80, 0x8F), c2_mid);
    }

    fn emit_string(&mut self, start: u32, min_len: usize, max_len: usize) -> ServeResult<u32> {
        if min_len > max_len {
            return Err(ServeError::GrammarFsmInvalid("String min_len > max_len"));
        }
        if min_len > Self::MAX_EXACT_STRING_UNROLL {
            return Err(ServeError::GrammarFsmInvalid(
                "String min_len exceeds finite-state compiler bound",
            ));
        }
        let open = self.new_state();
        self.add_byte(start, b'"', open);

        let mut cur = open;
        for _ in 0..min_len {
            let nxt = self.new_state();
            self.emit_one_json_string_char(cur, nxt);
            cur = nxt;
        }

        let before_close = self.new_state();
        if max_len == usize::MAX {
            // Unbounded tail after `min_len` mandatory characters.
            self.emit_one_json_string_char(cur, cur);
            self.add_eps(cur, before_close);
        } else {
            if max_len > Self::MAX_EXACT_STRING_UNROLL {
                return Err(ServeError::GrammarFsmInvalid(
                    "String max_len exceeds finite-state unroll bound; use usize::MAX for unbounded",
                ));
            }
            self.add_eps(cur, before_close);
            for _ in min_len..max_len {
                let nxt = self.new_state();
                self.emit_one_json_string_char(cur, nxt);
                self.add_eps(nxt, before_close);
                cur = nxt;
            }
        }

        let end = self.new_state();
        self.add_byte(before_close, b'"', end);
        Ok(end)
    }

    /// Emits exact fixed-length decimal range `[sa, sb]` where `sa.len() == sb.len()` and `sa <= sb`.
    fn emit_unsigned_range_same_len(&mut self, start: u32, sa: &[u8], sb: &[u8]) -> u32 {
        debug_assert_eq!(sa.len(), sb.len());
        let len = sa.len();
        // Track up to 4 states at each digit depth:
        // index 0: (tight_lo=false, tight_hi=false)
        // index 1: (tight_lo=true,  tight_hi=false)
        // index 2: (tight_lo=false, tight_hi=true)
        // index 3: (tight_lo=true,  tight_hi=true)
        let mut cur: [Option<u32>; 4] = [None, None, None, Some(start)];

        for i in 0..len {
            let mut nxt: [Option<u32>; 4] = [None; 4];
            let mut get_nxt = |this: &mut Self, idx: usize| -> u32 {
                if let Some(s) = nxt[idx] {
                    s
                } else {
                    let s = this.new_state();
                    nxt[idx] = Some(s);
                    s
                }
            };

            let lo = sa[i];
            let hi = sb[i];

            if let Some(s) = cur[3] {
                if lo == hi {
                    let t = get_nxt(self, 3);
                    self.add_byte(s, lo, t);
                } else {
                    let t_lo = get_nxt(self, 1);
                    self.add_byte(s, lo, t_lo);
                    if lo < hi - 1 {
                        let t_free = get_nxt(self, 0);
                        self.add_trans(s, ByteSet::range(lo + 1, hi - 1), t_free);
                    }
                    let t_hi = get_nxt(self, 2);
                    self.add_byte(s, hi, t_hi);
                }
            }
            if let Some(s) = cur[1] {
                let t_lo = get_nxt(self, 1);
                self.add_byte(s, lo, t_lo);
                if lo < b'9' {
                    let t_free = get_nxt(self, 0);
                    self.add_trans(s, ByteSet::range(lo + 1, b'9'), t_free);
                }
            }
            if let Some(s) = cur[2] {
                if hi > b'0' {
                    let t_free = get_nxt(self, 0);
                    self.add_trans(s, ByteSet::range(b'0', hi - 1), t_free);
                }
                let t_hi = get_nxt(self, 2);
                self.add_byte(s, hi, t_hi);
            }
            if let Some(s) = cur[0] {
                let t_free = get_nxt(self, 0);
                self.add_trans(s, ByteSet::digits(), t_free);
            }

            cur = nxt;
        }

        let end = self.new_state();
        for s in cur.into_iter().flatten() {
            self.add_eps(s, end);
        }
        end
    }

    /// Emits exact positive unsigned decimal range `[a, b]` with `1 <= a <= b`.
    fn emit_unsigned_range(&mut self, start: u32, a: u64, b: u64) -> u32 {
        debug_assert!(1 <= a && a <= b);
        let sa = a.to_string().into_bytes();
        let sb = b.to_string().into_bytes();
        let la = sa.len();
        let lb = sb.len();
        if la == lb {
            return self.emit_unsigned_range_same_len(start, &sa, &sb);
        }

        let end = self.new_state();

        // 1. Length == la: [sa, "99...9"]
        let all_nines = vec![b'9'; la];
        let b1 = self.new_state();
        self.add_eps(start, b1);
        let e1 = self.emit_unsigned_range_same_len(b1, &sa, &all_nines);
        self.add_eps(e1, end);

        // 2. Intermediate lengths (la + 1) ..= (lb - 1)
        if lb >= la + 2 {
            let mut cur = self.new_state();
            self.add_trans(start, ByteSet::nonzero_digits(), cur);
            for _ in 0..la {
                let nxt = self.new_state();
                self.add_trans(cur, ByteSet::digits(), nxt);
                cur = nxt;
            }
            self.add_eps(cur, end);
            for _ in (la + 1)..(lb - 1) {
                let nxt = self.new_state();
                self.add_trans(cur, ByteSet::digits(), nxt);
                self.add_eps(nxt, end);
                cur = nxt;
            }
        }

        // 3. Length == lb: ["10...0", sb]
        let mut min_lb = vec![b'0'; lb];
        min_lb[0] = b'1';
        let b3 = self.new_state();
        self.add_eps(start, b3);
        let e3 = self.emit_unsigned_range_same_len(b3, &min_lb, &sb);
        self.add_eps(e3, end);

        end
    }

    /// Emits any positive unsigned decimal `>= a` (`a >= 1`).
    fn emit_unsigned_at_least(&mut self, start: u32, a: u64) -> u32 {
        debug_assert!(a >= 1);
        let sa = a.to_string().into_bytes();
        let la = sa.len();
        let end = self.new_state();

        // 1. Exact length `la` and `>= a`
        let all_nines = vec![b'9'; la];
        let b1 = self.new_state();
        self.add_eps(start, b1);
        let e1 = self.emit_unsigned_range_same_len(b1, &sa, &all_nines);
        self.add_eps(e1, end);

        // 2. Any number of length `>= la + 1`: [1-9][0-9]{la}[0-9]*
        let mut cur = self.new_state();
        self.add_trans(start, ByteSet::nonzero_digits(), cur);
        for _ in 0..la {
            let nxt = self.new_state();
            self.add_trans(cur, ByteSet::digits(), nxt);
            cur = nxt;
        }
        self.add_trans(cur, ByteSet::digits(), cur);
        self.add_eps(cur, end);

        end
    }

    /// Emits any positive integer `[1-9][0-9]*`.
    fn emit_any_positive_uint(&mut self, start: u32) -> u32 {
        let d = self.new_state();
        self.add_trans(start, ByteSet::nonzero_digits(), d);
        self.add_trans(d, ByteSet::digits(), d);
        d
    }

    fn emit_integer(&mut self, start: u32, min: Option<i64>, max: Option<i64>) -> ServeResult<u32> {
        if let (Some(lo), Some(hi)) = (min, max) {
            if lo > hi {
                return Err(ServeError::GrammarFsmInvalid("Integer min > max"));
            }
        }

        let end = self.new_state();
        match (min, max) {
            (None, None) => {
                // RFC 8259 integer: `-? (0 | [1-9][0-9]*)`
                let body = self.new_state();
                self.add_eps(start, body);
                self.add_byte(start, b'-', body);
                let z = self.new_state();
                self.add_byte(body, b'0', z);
                self.add_eps(z, end);
                let pos = self.emit_any_positive_uint(body);
                self.add_eps(pos, end);
            }
            (Some(lo), Some(hi)) => {
                if lo < 0 {
                    let neg_start = self.new_state();
                    self.add_byte(start, b'-', neg_start);
                    let mag_lo: u64 = if hi < 0 { hi.unsigned_abs() } else { 1 };
                    let mag_hi: u64 = lo.unsigned_abs();
                    let e = self.emit_unsigned_range(neg_start, mag_lo, mag_hi);
                    self.add_eps(e, end);
                }
                if lo <= 0 && hi >= 0 {
                    let z = self.new_state();
                    self.add_byte(start, b'0', z);
                    self.add_eps(z, end);
                }
                if hi > 0 {
                    let pos_lo: u64 = if lo > 0 { lo as u64 } else { 1 };
                    let pos_hi: u64 = hi as u64;
                    let b = self.new_state();
                    self.add_eps(start, b);
                    let e = self.emit_unsigned_range(b, pos_lo, pos_hi);
                    self.add_eps(e, end);
                }
            }
            (Some(lo), None) => {
                if lo < 0 {
                    let neg_start = self.new_state();
                    self.add_byte(start, b'-', neg_start);
                    let e = self.emit_unsigned_range(neg_start, 1, lo.unsigned_abs());
                    self.add_eps(e, end);
                }
                if lo <= 0 {
                    let z = self.new_state();
                    self.add_byte(start, b'0', z);
                    self.add_eps(z, end);
                    let pos = self.emit_any_positive_uint(start);
                    self.add_eps(pos, end);
                } else {
                    let e = self.emit_unsigned_at_least(start, lo as u64);
                    self.add_eps(e, end);
                }
            }
            (None, Some(hi)) => {
                if hi < 0 {
                    let neg_start = self.new_state();
                    self.add_byte(start, b'-', neg_start);
                    let e = self.emit_unsigned_at_least(neg_start, hi.unsigned_abs());
                    self.add_eps(e, end);
                } else {
                    let neg_start = self.new_state();
                    self.add_byte(start, b'-', neg_start);
                    let neg_e = self.emit_any_positive_uint(neg_start);
                    self.add_eps(neg_e, end);

                    let z = self.new_state();
                    self.add_byte(start, b'0', z);
                    self.add_eps(z, end);

                    if hi > 0 {
                        let b = self.new_state();
                        self.add_eps(start, b);
                        let e = self.emit_unsigned_range(b, 1, hi as u64);
                        self.add_eps(e, end);
                    }
                }
            }
        }
        Ok(end)
    }

    fn emit_number(&mut self, start: u32) -> u32 {
        // RFC 8259 number: `-? (0 | [1-9][0-9]*) (\.[0-9]+)? ([eE][+-]?[0-9]+)?`
        let sign_done = self.new_state();
        self.add_eps(start, sign_done);
        self.add_byte(start, b'-', sign_done);

        let int_done = self.new_state();
        let zero = self.new_state();
        self.add_byte(sign_done, b'0', zero);
        self.add_eps(zero, int_done);
        let pos = self.emit_any_positive_uint(sign_done);
        self.add_eps(pos, int_done);

        // Optional fractional part `\.[0-9]+`
        let frac_done = self.new_state();
        self.add_eps(int_done, frac_done);
        let dot = self.new_state();
        self.add_byte(int_done, b'.', dot);
        let frac_digit = self.new_state();
        self.add_trans(dot, ByteSet::digits(), frac_digit);
        self.add_trans(frac_digit, ByteSet::digits(), frac_digit);
        self.add_eps(frac_digit, frac_done);

        // Optional exponent part `[eE][+-]?[0-9]+`
        let end = self.new_state();
        self.add_eps(frac_done, end);
        let exp_e = self.new_state();
        self.add_trans(frac_done, ByteSet::from_bytes(b"eE"), exp_e);
        let exp_sign = self.new_state();
        self.add_eps(exp_e, exp_sign);
        self.add_trans(exp_e, ByteSet::from_bytes(b"+-"), exp_sign);
        let exp_digit = self.new_state();
        self.add_trans(exp_sign, ByteSet::digits(), exp_digit);
        self.add_trans(exp_digit, ByteSet::digits(), exp_digit);
        self.add_eps(exp_digit, end);

        end
    }

    fn emit_object(&mut self, start: u32, fields: &[JsonSchemaField]) -> ServeResult<u32> {
        let open = self.new_state();
        self.add_byte(start, b'{', open);
        let after_open = self.emit_ws(open);

        // Two-track state:
        // - `none_yet`: no field emitted so far (next field must NOT emit a leading comma)
        // - `some_emitted`: >= 1 field emitted so far (next field MUST emit `ws ',' ws`)
        let mut none_yet: Option<u32> = Some(after_open);
        let mut some_emitted: Option<u32> = None;

        for field in fields {
            let field_entry = self.new_state();
            if let Some(s) = none_yet {
                self.add_eps(s, field_entry);
            }
            if let Some(s) = some_emitted {
                let ws1 = self.emit_ws(s);
                let comma = self.new_state();
                self.add_byte(ws1, b',', comma);
                let ws2 = self.emit_ws(comma);
                self.add_eps(ws2, field_entry);
            }

            let key_end = self.emit_json_string_literal(field_entry, &field.name);
            let ws_before_colon = self.emit_ws(key_end);
            let colon = self.new_state();
            self.add_byte(ws_before_colon, b':', colon);
            let ws_after_colon = self.emit_ws(colon);
            let field_done = self.emit_node(&field.schema, ws_after_colon)?;

            if field.required {
                none_yet = None;
                some_emitted = Some(field_done);
            } else {
                some_emitted = match some_emitted {
                    Some(prev) => {
                        let merged = self.new_state();
                        self.add_eps(prev, merged);
                        self.add_eps(field_done, merged);
                        Some(merged)
                    }
                    None => Some(field_done),
                };
            }
        }

        let before_close = self.new_state();
        if let Some(s) = none_yet {
            self.add_eps(s, before_close);
        }
        if let Some(s) = some_emitted {
            let ws_end = self.emit_ws(s);
            self.add_eps(ws_end, before_close);
        }

        let end = self.new_state();
        self.add_byte(before_close, b'}', end);
        Ok(end)
    }

    fn emit_array(
        &mut self,
        start: u32,
        item: &JsonSchemaNode,
        min_items: usize,
        max_items: usize,
    ) -> ServeResult<u32> {
        if min_items > max_items {
            return Err(ServeError::GrammarFsmInvalid("Array min_items > max_items"));
        }
        if min_items > Self::MAX_EXACT_ARRAY_UNROLL {
            return Err(ServeError::GrammarFsmInvalid(
                "Array min_items exceeds finite-state compiler bound",
            ));
        }

        let open = self.new_state();
        self.add_byte(start, b'[', open);
        let after_open = self.emit_ws(open);
        let before_close = self.new_state();

        if max_items == 0 {
            self.add_eps(after_open, before_close);
        } else if max_items == usize::MAX {
            if min_items == 0 {
                // Empty array allowed
                self.add_eps(after_open, before_close);
            }
            let req_count = min_items.max(1);
            let mut cur = self.emit_node(item, after_open)?;
            for _ in 1..req_count {
                let ws1 = self.emit_ws(cur);
                let comma = self.new_state();
                self.add_byte(ws1, b',', comma);
                let ws2 = self.emit_ws(comma);
                cur = self.emit_node(item, ws2)?;
            }
            // Loop `(ws ',' ws item)*`
            let loop_ws1 = self.emit_ws(cur);
            let loop_comma = self.new_state();
            self.add_byte(loop_ws1, b',', loop_comma);
            let loop_ws2 = self.emit_ws(loop_comma);
            let loop_item_end = self.emit_node(item, loop_ws2)?;
            self.add_eps(loop_item_end, cur);

            let close_ws = self.emit_ws(cur);
            self.add_eps(close_ws, before_close);
        } else {
            if max_items > Self::MAX_EXACT_ARRAY_UNROLL {
                return Err(ServeError::GrammarFsmInvalid(
                    "Array max_items exceeds finite-state unroll bound; use usize::MAX for unbounded",
                ));
            }
            if min_items == 0 {
                self.add_eps(after_open, before_close);
            }
            let mut cur = self.emit_node(item, after_open)?;
            for count in 1..=max_items {
                if count >= min_items {
                    let close_ws = self.emit_ws(cur);
                    self.add_eps(close_ws, before_close);
                }
                if count < max_items {
                    let ws1 = self.emit_ws(cur);
                    let comma = self.new_state();
                    self.add_byte(ws1, b',', comma);
                    let ws2 = self.emit_ws(comma);
                    cur = self.emit_node(item, ws2)?;
                }
            }
        }

        let end = self.new_state();
        self.add_byte(before_close, b']', end);
        Ok(end)
    }

    fn emit_node(&mut self, node: &JsonSchemaNode, start: u32) -> ServeResult<u32> {
        match node {
            JsonSchemaNode::Null => Ok(self.emit_literal_bytes(start, b"null")),
            JsonSchemaNode::Boolean => {
                let end = self.new_state();
                let b_t = self.new_state();
                self.add_eps(start, b_t);
                let e_t = self.emit_literal_bytes(b_t, b"true");
                self.add_eps(e_t, end);

                let b_f = self.new_state();
                self.add_eps(start, b_f);
                let e_f = self.emit_literal_bytes(b_f, b"false");
                self.add_eps(e_f, end);
                Ok(end)
            }
            JsonSchemaNode::StringEnum(values) => {
                if values.is_empty() {
                    return Err(ServeError::GrammarFsmInvalid("StringEnum cannot be empty"));
                }
                let end = self.new_state();
                for val in values {
                    let b = self.new_state();
                    self.add_eps(start, b);
                    let e = self.emit_json_string_literal(b, val);
                    self.add_eps(e, end);
                }
                Ok(end)
            }
            JsonSchemaNode::String { min_len, max_len } => {
                self.emit_string(start, *min_len, *max_len)
            }
            JsonSchemaNode::Integer { min, max } => self.emit_integer(start, *min, *max),
            JsonSchemaNode::Number => Ok(self.emit_number(start)),
            JsonSchemaNode::Object { fields } => self.emit_object(start, fields),
            JsonSchemaNode::Array {
                item,
                min_items,
                max_items,
            } => self.emit_array(start, item, *min_items, *max_items),
            JsonSchemaNode::ToolCallDispatch { tools } => {
                if tools.is_empty() {
                    return Err(ServeError::GrammarFsmInvalid(
                        "ToolCallDispatch requires at least one tool",
                    ));
                }
                let end = self.new_state();
                for tool in tools {
                    if tool.name.is_empty() {
                        return Err(ServeError::GrammarFsmInvalid(
                            "ToolSchemaDef name cannot be empty",
                        ));
                    }
                    let tool_obj = JsonSchemaNode::Object {
                        fields: vec![
                            JsonSchemaField {
                                name: "name".to_owned(),
                                schema: JsonSchemaNode::StringEnum(vec![tool.name.clone()]),
                                required: true,
                            },
                            JsonSchemaField {
                                name: "arguments".to_owned(),
                                schema: JsonSchemaNode::Object {
                                    fields: tool.parameters.clone(),
                                },
                                required: true,
                            },
                        ],
                    };
                    let branch = self.new_state();
                    self.add_eps(start, branch);
                    let branch_end = self.emit_node(&tool_obj, branch)?;
                    self.add_eps(branch_end, end);
                }
                Ok(end)
            }
        }
    }

    /// Determinizes this NFA via byte-equivalence-class subset construction.
    fn determinize(
        &self,
        initial_nfa_state: u32,
        accept_nfa_state: u32,
        max_dfa_states: usize,
    ) -> ServeResult<CharDfa> {
        let n = self.states.len();
        let words = n.div_ceil(64);

        // 1. Precompute epsilon closures as dense `Vec<u64>` bitsets.
        let mut eps_closures: Vec<Vec<u64>> = Vec::with_capacity(n);
        let mut stack: Vec<u32> = Vec::new();
        for s in 0..n {
            let mut bits = vec![0u64; words];
            bits[s >> 6] |= 1u64 << (s & 63);
            stack.clear();
            stack.push(s as u32);
            while let Some(u) = stack.pop() {
                for &v in &self.states[u as usize].eps {
                    let vu = v as usize;
                    let mask = 1u64 << (vu & 63);
                    if (bits[vu >> 6] & mask) == 0 {
                        bits[vu >> 6] |= mask;
                        stack.push(v);
                    }
                }
            }
            eps_closures.push(bits);
        }

        // 2. Partition all 256 bytes into equivalence classes induced by the NFA's ByteSets.
        let mut unique_sets: Vec<ByteSet> = Vec::new();
        let mut seen_sets: HashSet<ByteSet> = HashSet::new();
        for st in &self.states {
            for &(bs, _) in &st.trans {
                if seen_sets.insert(bs) {
                    unique_sets.push(bs);
                }
            }
        }

        let mut byte_to_class = [0u8; 256];
        let mut num_classes: usize = 1;
        for bs in &unique_sets {
            let mut split_map = [u16::MAX; 256];
            let mut has_in = [false; 256];
            let mut has_out = [false; 256];
            for (b, &cls) in byte_to_class.iter().enumerate() {
                let c = cls as usize;
                if bs.contains(b as u8) {
                    has_in[c] = true;
                } else {
                    has_out[c] = true;
                }
            }
            let prev_classes = num_classes;
            for c in 0..prev_classes {
                if has_in[c] && has_out[c] {
                    split_map[c] = num_classes as u16;
                    num_classes += 1;
                }
            }
            for (b, cls) in byte_to_class.iter_mut().enumerate() {
                let c = *cls as usize;
                if split_map[c] != u16::MAX && bs.contains(b as u8) {
                    *cls = split_map[c] as u8;
                }
            }
        }

        // Representative byte for each equivalence class.
        let mut class_rep = vec![0u8; num_classes];
        let mut class_seen = vec![false; num_classes];
        for (b, &cls) in byte_to_class.iter().enumerate() {
            let c = cls as usize;
            if !class_seen[c] {
                class_seen[c] = true;
                class_rep[c] = b as u8;
            }
        }

        // Precompute class-indexed NFA transitions for fast subset moves.
        let mut nfa_class_trans: Vec<Vec<(u8, u32)>> = Vec::with_capacity(n);
        for st in &self.states {
            let mut row = Vec::new();
            for &(bs, target) in &st.trans {
                for (c, &rep) in class_rep.iter().enumerate() {
                    if bs.contains(rep) {
                        row.push((c as u8, target));
                    }
                }
            }
            nfa_class_trans.push(row);
        }

        // 3. Subset construction (BFS from epsilon-closure of `initial_nfa_state`).
        let mut dfa_map: HashMap<Vec<u64>, u32> = HashMap::new();
        let mut dfa_sets: Vec<Vec<u64>> = Vec::new();
        let mut transitions: Vec<u32> = Vec::new();
        let mut is_accept: Vec<bool> = Vec::new();

        let acc_word = (accept_nfa_state as usize) >> 6;
        let acc_mask = 1u64 << ((accept_nfa_state as usize) & 63);

        let start_set = eps_closures[initial_nfa_state as usize].clone();
        let start_acc = (start_set[acc_word] & acc_mask) != 0;
        dfa_map.insert(start_set.clone(), 0);
        dfa_sets.push(start_set);
        is_accept.push(start_acc);
        transitions.resize(num_classes, CharDfa::NO_TRANSITION);

        let mut next_class_bits: Vec<Vec<u64>> = vec![vec![0u64; words]; num_classes];
        let mut touched_classes: Vec<usize> = Vec::new();
        let mut class_touched_flag = vec![false; num_classes];

        let mut cursor = 0usize;
        while cursor < dfa_sets.len() {
            touched_classes.clear();
            let cur_set = &dfa_sets[cursor];
            for (w_idx, &word_val) in cur_set.iter().enumerate() {
                let mut w = word_val;
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    let u = (w_idx << 6) + bit;
                    for &(cls, target) in &nfa_class_trans[u] {
                        let c = cls as usize;
                        if !class_touched_flag[c] {
                            class_touched_flag[c] = true;
                            touched_classes.push(c);
                            next_class_bits[c].fill(0);
                        }
                        let dst = &mut next_class_bits[c];
                        let src = &eps_closures[target as usize];
                        for k in 0..words {
                            dst[k] |= src[k];
                        }
                    }
                    w &= w - 1;
                }
            }

            for &c in &touched_classes {
                class_touched_flag[c] = false;
                let nxt_id = if let Some(&existing) = dfa_map.get(&next_class_bits[c]) {
                    existing
                } else {
                    if dfa_sets.len() >= max_dfa_states {
                        return Err(ServeError::GrammarFsmInvalid(
                            "compiled character DFA exceeded max_dfa_states limit",
                        ));
                    }
                    let new_id = dfa_sets.len() as u32;
                    let cloned = next_class_bits[c].clone();
                    let acc = (cloned[acc_word] & acc_mask) != 0;
                    dfa_map.insert(cloned.clone(), new_id);
                    dfa_sets.push(cloned);
                    is_accept.push(acc);
                    transitions.resize(dfa_sets.len() * num_classes, CharDfa::NO_TRANSITION);
                    new_id
                };
                transitions[cursor * num_classes + c] = nxt_id;
            }
            cursor += 1;
        }

        Ok(CharDfa {
            num_classes,
            byte_to_class,
            transitions,
            is_accept,
            initial_state: 0,
        })
    }
}

struct CharDfa {
    num_classes: usize,
    byte_to_class: [u8; 256],
    transitions: Vec<u32>,
    is_accept: Vec<bool>,
    initial_state: u32,
}

impl CharDfa {
    const NO_TRANSITION: u32 = u32::MAX;

    #[inline]
    fn step_byte(&self, state: u32, byte: u8) -> Option<u32> {
        let cls = self.byte_to_class[byte as usize] as usize;
        let nxt = self.transitions[(state as usize) * self.num_classes + cls];
        if nxt == Self::NO_TRANSITION {
            None
        } else {
            Some(nxt)
        }
    }

    #[inline]
    fn step_bytes(&self, mut state: u32, bytes: &[u8]) -> Option<u32> {
        for &b in bytes {
            state = self.step_byte(state, b)?;
        }
        Some(state)
    }
}

// ============================================================================
// Compiled Token-Level Grammar FSM & Compiler
// ============================================================================

/// Ready-to-serve compiled token-level grammar constraint wrapping a 1-bit
/// [`BitPackedWord`]-backed [`GrammarBitmaskFsm`] with O(log d) CSR token transitions.
#[derive(Debug, Clone)]
pub struct CompiledGrammarFsm {
    fsm: GrammarBitmaskFsm,
    eos_token_ids: Vec<u32>,
}

impl CompiledGrammarFsm {
    pub fn from_fsm(fsm: GrammarBitmaskFsm, eos_token_ids: Vec<u32>) -> Self {
        Self { fsm, eos_token_ids }
    }

    /// Returns the underlying L0 `BitPackedWord` [`GrammarBitmaskFsm`] compatible with
    /// [`crate::core::decode::LogitProcessorChain::process_host_logits`] and
    /// [`crate::core::decode::StatelessTokenSampler::sample_host_step`].
    pub fn fsm(&self) -> &GrammarBitmaskFsm {
        &self.fsm
    }

    pub fn into_fsm(self) -> GrammarBitmaskFsm {
        self.fsm
    }

    pub const fn initial_state(&self) -> u32 {
        self.fsm.initial_state()
    }

    pub const fn state_count(&self) -> u32 {
        self.fsm.state_count()
    }

    pub const fn vocab_size(&self) -> u32 {
        self.fsm.vocab_size()
    }

    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    /// Advances the FSM state by one emitted token, returning `None` if disallowed.
    pub fn step(&self, state: u32, token_id: u32) -> Option<u32> {
        self.fsm.advance_state(state, token_id).ok()
    }

    /// Alias for [`Self::step`] matching multi-step constrained decoding loops.
    pub fn advance(&self, state: u32, token_id: u32) -> Option<u32> {
        self.fsm.advance_state(state, token_id).ok()
    }

    /// Fallible state transition returning the underlying [`ServeResult`].
    pub fn next_state(&self, state: u32, token_id: u32) -> ServeResult<u32> {
        self.fsm.advance_state(state, token_id)
    }

    /// Returns `true` iff `state` is an accepting grammar state.
    pub fn is_accept(&self, state: u32) -> bool {
        self.fsm.is_accept_state(state)
    }

    /// Alias for [`Self::is_accept`].
    pub fn is_accept_state(&self, state: u32) -> bool {
        self.fsm.is_accept_state(state)
    }

    /// Applies the 1-bit vocabulary mask for `state` directly onto host FP32 logits.
    pub fn apply_mask(&self, seq_id: SeqId, state: u32, logits: &mut [f32]) -> ServeResult<u32> {
        self.fsm.apply_mask_to_logits(seq_id, state, logits)
    }

    /// Returns `true` iff `token_id` is allowed in `state`.
    pub fn is_token_allowed(&self, state: u32, token_id: u32) -> bool {
        if token_id >= self.fsm.vocab_size() {
            return false;
        }
        match self.fsm.state_vocab_mask(state) {
            Ok(mask) => {
                let w = mask[(token_id >> 6) as usize].raw();
                ((w >> (token_id & 63)) & 1) != 0
            }
            Err(_) => false,
        }
    }

    /// Counts how many vocabulary tokens are allowed in `state` using hardware popcount.
    pub fn allowed_token_count(&self, state: u32) -> ServeResult<u32> {
        let mask = self.fsm.state_vocab_mask(state)?;
        Ok(mask.iter().map(|w| w.raw().count_ones()).sum())
    }
}

/// Zero-dependency compiler translating [`JsonSchemaNode`] trees into token-level
/// [`CompiledGrammarFsm`] tables over any arbitrary tokenizer vocabulary.
#[derive(Debug, Clone, Copy)]
pub struct GrammarCompiler {
    max_dfa_states: usize,
}

impl Default for GrammarCompiler {
    fn default() -> Self {
        Self::new()
    }
}

impl GrammarCompiler {
    pub const DEFAULT_MAX_DFA_STATES: usize = 65_536;

    pub const fn new() -> Self {
        Self {
            max_dfa_states: Self::DEFAULT_MAX_DFA_STATES,
        }
    }

    pub const fn with_max_dfa_states(mut self, max_dfa_states: usize) -> Self {
        self.max_dfa_states = max_dfa_states;
        self
    }

    /// Compiles a [`JsonSchemaNode`] directly against `vocab_tokens` and optional `eos_token_ids`.
    pub fn compile(
        &self,
        schema: &JsonSchemaNode,
        vocab_tokens: &[String],
        eos_token_ids: &[u32],
    ) -> ServeResult<CompiledGrammarFsm> {
        if vocab_tokens.is_empty() || vocab_tokens.len() > (u32::MAX as usize) {
            return Err(ServeError::GrammarFsmInvalid(
                "vocab_tokens must be non-empty and fit in u32",
            ));
        }
        let vocab_size = vocab_tokens.len();

        let mut sorted_eos: Vec<u32> = eos_token_ids.to_vec();
        sorted_eos.sort_unstable();
        sorted_eos.dedup();
        for &eos in &sorted_eos {
            if (eos as usize) >= vocab_size {
                return Err(ServeError::GrammarFsmInvalid(
                    "eos_token_id out of bounds for vocab_tokens",
                ));
            }
        }
        let eos_set: HashSet<u32> = sorted_eos.iter().copied().collect();

        // 1. Build byte-level NFA for the schema and determinize into a CharDfa.
        let mut nfa = NfaBuilder::new();
        let nfa_start = nfa.new_state();
        let nfa_accept = nfa.emit_node(schema, nfa_start)?;
        let char_dfa = nfa.determinize(nfa_start, nfa_accept, self.max_dfa_states)?;

        // 2. Forward BFS on token boundaries starting from `char_dfa.initial_state`.
        //    Only char-DFA states reachable on token boundaries are materialized!
        let mut dfa_to_tok_state: HashMap<u32, u32> = HashMap::new();
        let mut tok_state_to_dfa: Vec<u32> = Vec::new();
        let mut raw_trans: Vec<Vec<(u32, u32)>> = Vec::new();
        let mut queue: VecDeque<u32> = VecDeque::new();

        dfa_to_tok_state.insert(char_dfa.initial_state, 0);
        tok_state_to_dfa.push(char_dfa.initial_state);
        raw_trans.push(Vec::new());
        queue.push_back(0);

        while let Some(ts) = queue.pop_front() {
            let dfa_s = tok_state_to_dfa[ts as usize];
            let mut edges = Vec::new();
            for (tid_usize, piece) in vocab_tokens.iter().enumerate() {
                let tid = tid_usize as u32;
                // Special EOS tokens are only allowed on accepting states, never as string text.
                if eos_set.contains(&tid) || piece.is_empty() {
                    continue;
                }
                if let Some(next_dfa) = char_dfa.step_bytes(dfa_s, piece.as_bytes()) {
                    let next_ts = if let Some(&existing) = dfa_to_tok_state.get(&next_dfa) {
                        existing
                    } else {
                        let nid = tok_state_to_dfa.len() as u32;
                        dfa_to_tok_state.insert(next_dfa, nid);
                        tok_state_to_dfa.push(next_dfa);
                        raw_trans.push(Vec::new());
                        queue.push_back(nid);
                        nid
                    };
                    edges.push((tid, next_ts));
                }
            }
            raw_trans[ts as usize] = edges;
        }

        // 3. Backward reachability pruning: eliminate any token-FSM state from which
        //    no accepting state can be reached using `vocab_tokens`.
        let num_raw = tok_state_to_dfa.len();
        let mut rev_adj: Vec<Vec<u32>> = vec![Vec::new(); num_raw];
        for (src, edges) in raw_trans.iter().enumerate() {
            for &(_, dst) in edges {
                rev_adj[dst as usize].push(src as u32);
            }
        }
        let mut live = vec![false; num_raw];
        let mut rev_queue: VecDeque<u32> = VecDeque::new();
        for (ts, &dfa_s) in tok_state_to_dfa.iter().enumerate() {
            if char_dfa.is_accept[dfa_s as usize] {
                live[ts] = true;
                rev_queue.push_back(ts as u32);
            }
        }
        while let Some(u) = rev_queue.pop_front() {
            for &prev in &rev_adj[u as usize] {
                if !live[prev as usize] {
                    live[prev as usize] = true;
                    rev_queue.push_back(prev);
                }
            }
        }

        if !live[0] {
            return Err(ServeError::GrammarFsmInvalid(
                "vocabulary cannot express any accepting sequence for grammar",
            ));
        }

        // 4. Compactly renumber live states (initial state stays 0).
        let mut remap = vec![u32::MAX; num_raw];
        let mut live_states: Vec<usize> = Vec::new();
        for (ts, &is_live) in live.iter().enumerate() {
            if is_live {
                remap[ts] = live_states.len() as u32;
                live_states.push(ts);
            }
        }
        debug_assert_eq!(remap[0], 0);

        let mut live_is_accept: Vec<bool> = live_states
            .iter()
            .map(|&old_ts| char_dfa.is_accept[tok_state_to_dfa[old_ts] as usize])
            .collect();

        let mut live_trans: Vec<Vec<(u32, u32)>> = live_states
            .iter()
            .map(|&old_ts| {
                raw_trans[old_ts]
                    .iter()
                    .filter_map(|&(tid, old_dst)| {
                        let nd = remap[old_dst as usize];
                        if nd != u32::MAX {
                            Some((tid, nd))
                        } else {
                            None
                        }
                    })
                    .collect()
            })
            .collect();

        // 5. Wire EOS transitions exclusively on accepting states.
        //    If an accepting state also admits non-EOS continuations (e.g. a top-level
        //    integer that may either stop or emit more digits), route EOS into a dedicated
        //    closed accepting sink state so no content tokens are allowed after EOS.
        if !sorted_eos.is_empty() {
            let needs_eos_sink = live_is_accept
                .iter()
                .enumerate()
                .any(|(s, &acc)| acc && !live_trans[s].is_empty());

            let eos_sink_id = if needs_eos_sink {
                let id = live_trans.len() as u32;
                let sink_edges: Vec<(u32, u32)> = sorted_eos.iter().map(|&e| (e, id)).collect();
                live_trans.push(sink_edges);
                live_is_accept.push(true);
                Some(id)
            } else {
                None
            };

            let base_count = if needs_eos_sink {
                live_trans.len() - 1
            } else {
                live_trans.len()
            };
            for s in 0..base_count {
                if live_is_accept[s] {
                    let target = eos_sink_id.unwrap_or(s as u32);
                    for &eos in &sorted_eos {
                        live_trans[s].push((eos, target));
                    }
                    live_trans[s].sort_unstable_by_key(|&(tok, _)| tok);
                }
            }
        }

        // 6. Pack into 1-bit `BitPackedWord` masks and CSR transitions for `GrammarBitmaskFsm`.
        let state_count = live_trans.len() as u32;
        let words_per_state = BitPackedSliceCodec::required_words(vocab_size as u64)
            .map_err(|_| ServeError::GrammarFsmInvalid("vocab word count overflow"))?
            as usize;
        let acc_words = BitPackedSliceCodec::required_words(state_count as u64)
            .map_err(|_| ServeError::GrammarFsmInvalid("accept word count overflow"))?
            as usize;

        let mut accept_raw = vec![0u64; acc_words];
        for (s, &acc) in live_is_accept.iter().enumerate() {
            if acc {
                accept_raw[s >> 6] |= 1u64 << (s & 63);
            }
        }
        let accept_state_bits: Box<[BitPackedWord]> = accept_raw
            .into_iter()
            .map(BitPackedWord::from_u64)
            .collect::<Vec<_>>()
            .into_boxed_slice();

        let mut masks_raw = vec![0u64; (state_count as usize) * words_per_state];
        let mut trans_row_ptr = Vec::with_capacity((state_count as usize) + 1);
        let total_edges: usize = live_trans.iter().map(Vec::len).sum();
        let mut trans_token_next = Vec::with_capacity(total_edges);
        trans_row_ptr.push(0u32);

        for (s, row) in live_trans.iter().enumerate() {
            let base = s * words_per_state;
            for &(tid, dst) in row {
                let t = tid as usize;
                masks_raw[base + (t >> 6)] |= 1u64 << (t & 63);
                trans_token_next.push((tid, dst));
            }
            trans_row_ptr.push(trans_token_next.len() as u32);
        }

        let allowed_vocab_masks: Box<[BitPackedWord]> = masks_raw
            .into_iter()
            .map(BitPackedWord::from_u64)
            .collect::<Vec<_>>()
            .into_boxed_slice();

        let fsm = GrammarBitmaskFsm::new(
            vocab_size as u32,
            state_count,
            0,
            accept_state_bits,
            allowed_vocab_masks,
            trans_row_ptr.into_boxed_slice(),
            trans_token_next.into_boxed_slice(),
        )?;

        Ok(CompiledGrammarFsm::from_fsm(fsm, sorted_eos))
    }

    /// Convenience static wrapper compiling a [`JsonSchemaNode`] with default compiler limits.
    pub fn compile_schema(
        schema: &JsonSchemaNode,
        vocab_tokens: &[String],
        eos_token_ids: &[u32],
    ) -> ServeResult<CompiledGrammarFsm> {
        Self::new().compile(schema, vocab_tokens, eos_token_ids)
    }

    /// Parses a JSON Schema string and compiles it in one call.
    pub fn compile_json_schema_str(
        schema_json: &str,
        vocab_tokens: &[String],
        eos_token_ids: &[u32],
    ) -> ServeResult<CompiledGrammarFsm> {
        let node = JsonSchemaNode::from_json_schema_str(schema_json)?;
        Self::new().compile(&node, vocab_tokens, eos_token_ids)
    }
}

// ============================================================================
// Discrete Action-Token Chunk FSM Compiler (Discrete Action-Token Policies)
// ============================================================================

/// Compiles an exact `(chunk_tokens + 1)`-state [`CompiledGrammarFsm`] for discrete
/// action-token chunk generation:
/// - States `0..chunk_tokens` allow ONLY tokens in
///   `action_token_start .. action_token_start + action_token_count`, transitioning `s -> s + 1`.
/// - State `chunk_tokens` is the accepting state, allowing ONLY `eos_token_ids` (self-looping).
pub fn compile_action_chunk_fsm(
    vocab_size: usize,
    action_token_start: u32,
    action_token_count: u32,
    chunk_tokens: usize,
    eos_token_ids: &[u32],
) -> ServeResult<CompiledGrammarFsm> {
    if vocab_size == 0 || vocab_size > (u32::MAX as usize) {
        return Err(ServeError::GrammarFsmInvalid(
            "vocab_size must be in 1..=u32::MAX",
        ));
    }
    if chunk_tokens == 0 || chunk_tokens >= (u32::MAX as usize) {
        return Err(ServeError::GrammarFsmInvalid(
            "chunk_tokens must be in 1..u32::MAX",
        ));
    }
    if action_token_count == 0 {
        return Err(ServeError::GrammarFsmInvalid(
            "action_token_count must be > 0",
        ));
    }
    let action_end = (action_token_start as u64) + (action_token_count as u64);
    if action_end > (vocab_size as u64) {
        return Err(ServeError::GrammarFsmInvalid(
            "action token range exceeds vocab_size",
        ));
    }

    let mut sorted_eos: Vec<u32> = eos_token_ids.to_vec();
    sorted_eos.sort_unstable();
    sorted_eos.dedup();
    for &eos in &sorted_eos {
        if (eos as usize) >= vocab_size {
            return Err(ServeError::GrammarFsmInvalid(
                "eos_token_id out of bounds for vocab_size",
            ));
        }
    }

    let state_count = (chunk_tokens + 1) as u32;
    let words_per_state = BitPackedSliceCodec::required_words(vocab_size as u64)
        .map_err(|_| ServeError::GrammarFsmInvalid("vocab word count overflow"))?
        as usize;
    let acc_words = BitPackedSliceCodec::required_words(state_count as u64)
        .map_err(|_| ServeError::GrammarFsmInvalid("accept word count overflow"))?
        as usize;

    // Build reusable action-range bitmask row.
    let mut action_row = vec![0u64; words_per_state];
    for tok in action_token_start..(action_end as u32) {
        let t = tok as usize;
        action_row[t >> 6] |= 1u64 << (t & 63);
    }

    // Build accepting-state EOS bitmask row.
    let mut eos_row = vec![0u64; words_per_state];
    for &eos in &sorted_eos {
        let t = eos as usize;
        eos_row[t >> 6] |= 1u64 << (t & 63);
    }

    let mut allowed_vocab_masks = Vec::with_capacity((state_count as usize) * words_per_state);
    for _ in 0..chunk_tokens {
        for &w in &action_row {
            allowed_vocab_masks.push(BitPackedWord::from_u64(w));
        }
    }
    for &w in &eos_row {
        allowed_vocab_masks.push(BitPackedWord::from_u64(w));
    }

    let mut accept_raw = vec![0u64; acc_words];
    accept_raw[chunk_tokens >> 6] |= 1u64 << (chunk_tokens & 63);
    let accept_state_bits: Box<[BitPackedWord]> = accept_raw
        .into_iter()
        .map(BitPackedWord::from_u64)
        .collect::<Vec<_>>()
        .into_boxed_slice();

    let total_edges = chunk_tokens * (action_token_count as usize) + sorted_eos.len();
    let mut trans_row_ptr = Vec::with_capacity((state_count as usize) + 1);
    let mut trans_token_next = Vec::with_capacity(total_edges);
    trans_row_ptr.push(0u32);

    for s in 0..chunk_tokens {
        let next_s = (s + 1) as u32;
        for tok in action_token_start..(action_end as u32) {
            trans_token_next.push((tok, next_s));
        }
        trans_row_ptr.push(trans_token_next.len() as u32);
    }
    let accept_state = chunk_tokens as u32;
    for &eos in &sorted_eos {
        trans_token_next.push((eos, accept_state));
    }
    trans_row_ptr.push(trans_token_next.len() as u32);

    let fsm = GrammarBitmaskFsm::new(
        vocab_size as u32,
        state_count,
        0,
        accept_state_bits,
        allowed_vocab_masks.into_boxed_slice(),
        trans_row_ptr.into_boxed_slice(),
        trans_token_next.into_boxed_slice(),
    )?;

    Ok(CompiledGrammarFsm::from_fsm(fsm, sorted_eos))
}

// ============================================================================
// Unified Closed-Loop Constraint Mode
// ============================================================================

/// Unified closed-loop constraint layer spanning structured JSON / tool calling,
/// discrete action-token chunks, and continuous actuator safety bounds.
#[derive(Debug, Clone)]
pub enum ActionConstraintMode {
    /// No output constraint applied.
    Unconstrained,
    /// Discrete token-level 1-bit bitmask FSM (JSON schema, tool dispatch, or discrete action chunks).
    StructuredGrammar(Arc<CompiledGrammarFsm>),
    /// Continuous action-chunk clamping and per-step delta-rate enforcement.
    ContinuousSafetyBounds(ActionSafetyBounds),
}

impl ActionConstraintMode {
    pub const fn is_unconstrained(&self) -> bool {
        matches!(self, Self::Unconstrained)
    }

    pub fn grammar(&self) -> Option<&CompiledGrammarFsm> {
        match self {
            Self::StructuredGrammar(g) => Some(g.as_ref()),
            _ => None,
        }
    }

    pub fn safety_bounds(&self) -> Option<&ActionSafetyBounds> {
        match self {
            Self::ContinuousSafetyBounds(b) => Some(b),
            _ => None,
        }
    }

    /// Applies the discrete token mask when in [`Self::StructuredGrammar`] mode.
    /// Returns `Ok(Some(allowed_count))` if masked, or `Ok(None)` otherwise.
    pub fn apply_token_mask(
        &self,
        seq_id: SeqId,
        state: u32,
        logits: &mut [f32],
    ) -> ServeResult<Option<u32>> {
        match self {
            Self::StructuredGrammar(g) => g.apply_mask(seq_id, state, logits).map(Some),
            Self::Unconstrained | Self::ContinuousSafetyBounds(_) => Ok(None),
        }
    }

    /// Enforces continuous actuator bounds when in [`Self::ContinuousSafetyBounds`] mode,
    /// or returns the input tensor unchanged otherwise.
    pub fn clamp_continuous_actions(
        &self,
        ctx: &ComputeContext,
        chunk: &DenseTensor,
        prev_action: Option<&[f32]>,
    ) -> ServeResult<DenseTensor> {
        match self {
            Self::ContinuousSafetyBounds(bounds) => {
                Ok(bounds.clamp_action_chunk(ctx, chunk, prev_action)?)
            }
            Self::Unconstrained | Self::StructuredGrammar(_) => Ok(chunk.clone()),
        }
    }
}
