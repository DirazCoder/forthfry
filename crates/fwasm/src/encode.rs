//! Byte-level primitives for the WebAssembly binary format: LEB128 varints
//! and the section/vector framing every part of a `.wasm` module is built
//! out of. Nothing in here knows about Forth — that's `codegen.rs`, which
//! uses these to build the actual module. Modeled on (copied from, tests
//! included) `bfwasm`'s `encode.rs`, the project this backend mirrors: the
//! hand-encoding rule ("no `wat2wasm`, no `wasm-bindgen`, no Emscripten")
//! means every byte of the module goes through these four functions.

/// Unsigned LEB128, the encoding the format uses for byte counts, indices,
/// and unsigned immediates.
pub fn uleb(out: &mut Vec<u8>, mut value: u64) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

/// Signed LEB128, for `i32.const`/`i64.const` immediates. Unlike the
/// unsigned form, this has to sign-extend the continuation check — a value
/// like -1 never naturally reaches 0 by right-shifting, so the loop instead
/// stops once the remaining sign bits already match what bit 6 of the last
/// byte will encode.
pub fn sleb(out: &mut Vec<u8>, mut value: i64) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        let done = (value == 0 && byte & 0x40 == 0) || (value == -1 && byte & 0x40 != 0);
        if done {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

/// A length-prefixed byte vector, the `vec(byte)` production used for
/// strings (import/export names) and raw blobs alike.
pub fn byte_vec(out: &mut Vec<u8>, bytes: &[u8]) {
    uleb(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

/// Wraps `body` in a section: tag byte, then a ULEB128 byte length, then the
/// bytes themselves. Every top-level piece of a module (types, imports,
/// functions, memory, exports, code, ...) is one of these, so building the
/// body separately and measuring it here is simpler than threading a
/// backpatchable length field through the writer.
pub fn section(out: &mut Vec<u8>, id: u8, body: &[u8]) {
    out.push(id);
    uleb(out, body.len() as u64);
    out.extend_from_slice(body);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uleb_small_values_are_one_byte() {
        let mut out = Vec::new();
        uleb(&mut out, 0);
        uleb(&mut out, 127);
        assert_eq!(out, vec![0x00, 0x7f]);
    }

    #[test]
    fn uleb_multi_byte_matches_spec_example() {
        // 624485 is the worked example from the DWARF/wasm LEB128 spec text.
        let mut out = Vec::new();
        uleb(&mut out, 624485);
        assert_eq!(out, vec![0xe5, 0x8e, 0x26]);
    }

    #[test]
    fn uleb_encodes_the_full_page_count() {
        // 16408 pages — this module's fixed memory size — must survive the
        // round trip; a truncated encoding here would declare a smaller
        // memory and every stack access would trap.
        let mut out = Vec::new();
        uleb(&mut out, 16408);
        let mut cursor = 0;
        assert_eq!(read_uleb(&out, &mut cursor), 16408);
        assert_eq!(cursor, out.len());
    }

    #[test]
    fn sleb_negative_one_is_one_byte() {
        let mut out = Vec::new();
        sleb(&mut out, -1);
        assert_eq!(out, vec![0x7f]);
    }

    #[test]
    fn sleb_zero_is_one_byte() {
        let mut out = Vec::new();
        sleb(&mut out, 0);
        assert_eq!(out, vec![0x00]);
    }

    #[test]
    fn sleb_positive_value_with_sign_bit_set_gets_a_terminating_byte() {
        let mut out = Vec::new();
        sleb(&mut out, 64);
        assert_eq!(out, vec![0xc0, 0x00]);
    }

    #[test]
    fn sleb_matches_spec_example() {
        // -123456, same worked example set as the ULEB128 test above.
        let mut out = Vec::new();
        sleb(&mut out, -123456);
        assert_eq!(out, vec![0xc0, 0xbb, 0x78]);
    }

    #[test]
    fn sleb_handles_full_width_i64_values() {
        // i64::MIN is a first-class value here: the address in the
        // out-of-bounds message is a *signed* cell, and the prelude's
        // `(.)` prints this exact constant. i64::MAX's canonical form is
        // the *tenth* byte 0x00: the 9th holds bits 56..62 = 0x7F, whose
        // set sign bit would otherwise read back as negative.
        for (value, encoding) in [
            (
                i64::MIN,
                &[0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x7f][..],
            ),
            (
                i64::MAX,
                &[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00][..],
            ),
        ] {
            let mut out = Vec::new();
            sleb(&mut out, value);
            assert_eq!(out, encoding);
            let mut cursor = 0;
            assert_eq!(read_sleb(&out, &mut cursor), value);
            assert_eq!(cursor, out.len());
        }
    }

    #[test]
    fn byte_vec_prefixes_length() {
        let mut out = Vec::new();
        byte_vec(&mut out, b"hi");
        assert_eq!(out, vec![0x02, b'h', b'i']);
    }

    #[test]
    fn section_wraps_tag_length_and_body() {
        let mut out = Vec::new();
        section(&mut out, 10, &[0xaa, 0xbb]);
        assert_eq!(out, vec![0x0a, 0x02, 0xaa, 0xbb]);
    }

    fn read_uleb(code: &[u8], i: &mut usize) -> u64 {
        let mut result = 0u64;
        let mut shift = 0;
        loop {
            let byte = code[*i];
            *i += 1;
            result |= ((byte & 0x7f) as u64) << shift;
            if byte & 0x80 == 0 {
                break;
            }
            shift += 7;
        }
        result
    }

    fn read_sleb(code: &[u8], i: &mut usize) -> i64 {
        let mut result = 0i64;
        let mut shift = 0;
        loop {
            let byte = code[*i];
            *i += 1;
            result |= ((byte & 0x7f) as i64) << shift;
            shift += 7;
            if byte & 0x80 == 0 {
                if shift < 64 && byte & 0x40 != 0 {
                    result |= -1i64 << shift;
                }
                break;
            }
        }
        result
    }
}
