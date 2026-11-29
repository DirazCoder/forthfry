//! Whitespace-delimited tokenizer with 1-based line:column positions,
//! plus raw scanning for the string / comment constructs (`S"`, `."`, `(`).

#[derive(Debug, Clone)]
pub struct Token {
    pub text: String,
    pub line: u32,
    pub col: u32,
}

impl Token {
    pub fn pos(&self) -> (u32, u32) {
        (self.line, self.col)
    }
}

/// A source stream: the whole text plus a byte cursor. `line`/`col` are
/// maintained lazily while advancing so tokens always carry exact positions.
pub struct Lexer {
    src: Vec<char>,
    pos: usize,
    line: u32,
    col: u32,
}

impl Lexer {
    pub fn new(text: &str) -> Self {
        Lexer {
            src: text.chars().collect(),
            pos: 0,
            line: 1,
            col: 1,
        }
    }

    fn peek(&self) -> Option<char> {
        self.src.get(self.pos).copied()
    }

    fn peek_at(&self, off: usize) -> Option<char> {
        self.src.get(self.pos + off).copied()
    }

    fn bump(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += 1;
        if c == '\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(c)
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(c) if c.is_whitespace()) {
            self.bump();
        }
    }

    /// Next whitespace-delimited token, or `None` at end of input.
    pub fn next_token(&mut self) -> Option<Token> {
        self.skip_ws();
        let (line, col) = (self.line, self.col);
        let mut text = String::new();
        while let Some(c) = self.peek() {
            if c.is_whitespace() {
                break;
            }
            text.push(c);
            self.bump();
        }
        if text.is_empty() {
            None
        } else {
            Some(Token { text, line, col })
        }
    }

    /// Skip one optional space, then read raw characters up to (not
    /// including) `delim`. Returns the string and the position where it
    /// starts. Used by `S"` (delim `"`), `."` (delim `"`), `(` (delim `)`).
    pub fn next_raw(&mut self, delim: char) -> Option<(String, u32, u32)> {
        if self.peek() == Some(' ') {
            self.bump();
        }
        let (line, col) = (self.line, self.col);
        let mut text = String::new();
        while let Some(c) = self.peek() {
            if c == delim {
                self.bump();
                return Some((text, line, col));
            }
            text.push(c);
            self.bump();
        }
        Some((text, line, col)) // unterminated: consume the rest
    }

    /// True when the whole input has been consumed (ignoring trailing
    /// whitespace).
    pub fn at_end(&mut self) -> bool {
        self.skip_ws();
        self.pos >= self.src.len()
    }

    /// Remaining text from the cursor (used by the REPL for multi-line
    /// constructs). Positions stay valid because we only look ahead.
    pub fn rest_is_only(&self, chars: &str) -> bool {
        self.src[self.pos..]
            .iter()
            .all(|c| c.is_whitespace() || chars.contains(*c))
    }

    /// Look ahead: does the input end right after the current position,
    /// possibly with whitespace? (REPL uses this to detect a `:` whose
    /// body continues on the next line.)
    pub fn empty_ahead(&self) -> bool {
        self.src[self.pos..].iter().all(|c| c.is_whitespace())
    }

    pub fn peek_token_text(&mut self) -> Option<String> {
        let save_pos = self.pos;
        let save_line = self.line;
        let save_col = self.col;
        let t = self.next_token().map(|t| t.text);
        self.pos = save_pos;
        self.line = save_line;
        self.col = save_col;
        t
    }

    pub fn position(&self) -> (u32, u32) {
        (self.line, self.col)
    }

    /// For `(`: is the closing `)` present in the remaining input?
    pub fn has_rest_delim(&self, delim: char) -> bool {
        self.src[self.pos..].contains(&delim)
    }

    pub fn peek_two(&self) -> (Option<char>, Option<char>) {
        (self.peek(), self.peek_at(1))
    }
}

/// Parse a Forth integer literal: optional sign, decimal or `0x` hex.
/// Returns `None` when the text is a word name, not a number.
pub fn parse_number(text: &str) -> Option<i64> {
    let t = text.strip_prefix('+').unwrap_or(text);
    let (neg, digits) = match t.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, t),
    };
    if digits.is_empty() {
        return None;
    }
    let value = if let Some(hex) = digits.strip_prefix("0x").or_else(|| digits.strip_prefix("0X")) {
        if hex.is_empty() || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
            return None;
        }
        i128::from_str_radix(hex, 16).ok()?
    } else {
        if !digits.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
        digits.parse::<i128>().ok()?
    };
    let signed = if neg { -value } else { value };
    // Wrap the i128 into i64 exactly like every backend's two's-complement
    // cell arithmetic does.
    Some(signed as i64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_carry_positions() {
        let mut lx = Lexer::new("dup\n  drop");
        let a = lx.next_token().unwrap();
        assert_eq!((a.text.as_str(), a.line, a.col), ("dup", 1, 1));
        let b = lx.next_token().unwrap();
        assert_eq!((b.text.as_str(), b.line, b.col), ("drop", 2, 3));
        assert!(lx.next_token().is_none());
    }

    #[test]
    fn raw_strings_stop_at_delim() {
        let mut lx = Lexer::new("s\" hello world\"  rest");
        let tok = lx.next_token().unwrap();
        assert_eq!(tok.text, "s\"");
        let (s, line, col) = lx.next_raw('"').unwrap();
        assert_eq!((s.as_str(), line, col), ("hello world", 1, 4));
        assert_eq!(lx.next_token().unwrap().text, "rest");
    }

    #[test]
    fn numbers_parse_decimal_hex_and_negative() {
        assert_eq!(parse_number("42"), Some(42));
        assert_eq!(parse_number("-42"), Some(-42));
        assert_eq!(parse_number("+7"), Some(7));
        assert_eq!(parse_number("0x10"), Some(16));
        assert_eq!(parse_number("-0x10"), Some(-16));
        assert_eq!(parse_number("9223372036854775807"), Some(i64::MAX));
        assert_eq!(parse_number("-9223372036854775808"), Some(i64::MIN));
        // Two's-complement wrap on overflow, like runtime arithmetic.
        assert_eq!(parse_number("9223372036854775808"), Some(i64::MIN));
        assert_eq!(parse_number("dup"), None);
        assert_eq!(parse_number("1+"), None);
        assert_eq!(parse_number("-"), None);
        assert_eq!(parse_number("0x"), None);
    }
}
