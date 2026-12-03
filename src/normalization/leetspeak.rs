use std::collections::BTreeMap;

pub fn leet_map() -> BTreeMap<char, Vec<&'static str>> {
    [
        ('0', vec!["o", "0"]),
        ('1', vec!["i", "l", "1"]),
        ('2', vec!["z", "2"]),
        ('3', vec!["e", "3"]),
        ('4', vec!["a", "4"]),
        ('5', vec!["s", "5"]),
        ('6', vec!["g", "6"]),
        ('7', vec!["t", "7"]),
        ('8', vec!["b", "8"]),
        ('9', vec!["g", "9"]),
        ('@', vec!["a"]),
        ('$', vec!["s"]),
        ('!', vec!["i"]),
    ]
    .into_iter()
    .collect()
}

pub fn detect_leet(text: &str) -> bool {
    let map = leet_map();
    let chars: Vec<char> = text.chars().collect();
    chars.iter().enumerate().any(|(index, ch)| {
        if !map.contains_key(ch) || !ch.is_ascii_digit() {
            return false;
        }
        let left = index.checked_sub(1).and_then(|i| chars.get(i));
        let right = chars.get(index + 1);
        left.is_some_and(|value| value.is_alphabetic())
            || right.is_some_and(|value| value.is_alphabetic())
    })
}

/// Greedy leetspeak is an additional matching view, never a replacement for
/// the raw input.
pub fn apply_leet(text: &str) -> String {
    let map = leet_map();
    text.chars()
        .map(|ch| {
            map.get(&ch)
                .and_then(|readings| readings.first())
                .and_then(|reading| reading.chars().next())
                .unwrap_or(ch)
        })
        .collect()
}

/// Token-aware leetspeak for user-facing readings: leet only makes sense
/// where letters and digits mix, so a token without any letter keeps its
/// digits and symbols intact — `tengo 12 libros` must not read
/// `tengo iz libros` — while mixed tokens decode in full (`1d10t` ->
/// `idiot`). The greedy [`apply_leet`] view is unchanged for matching.
pub fn apply_leet_token_aware(text: &str) -> String {
    let map = leet_map();
    let mut out = String::with_capacity(text.len());
    let mut token = String::new();
    let flush = |token: &str, out: &mut String| {
        if token.is_empty() {
            return;
        }
        let has_letter = token.chars().any(char::is_alphabetic);
        for ch in token.chars() {
            let decoded = has_letter
                .then(|| {
                    map.get(&ch)
                        .and_then(|readings| readings.first())
                        .and_then(|reading| reading.chars().next())
                })
                .flatten()
                .unwrap_or(ch);
            out.push(decoded);
        }
    };
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            token.push(ch);
        } else {
            flush(&token, &mut out);
            token.clear();
            out.push(ch);
        }
    }
    flush(&token, &mut out);
    out
}

/// Obfuscation signature of one token: letters and digits mixing, or leet
/// symbols inside an alphabetic token. Ordinary words and pure numbers fail
/// the test, which is exactly what keeps normal text untouched.
fn token_looks_obfuscated(token: &str) -> bool {
    let has_letter = token.chars().any(char::is_alphabetic);
    let has_digit = token.chars().any(|c| c.is_ascii_digit());
    let has_leet_symbol = token.chars().any(|c| matches!(c, '@' | '$' | '!'));
    (has_letter && has_digit) || (has_letter && has_leet_symbol)
}

/// Selective decode for speech preparation: only tokens carrying the
/// obfuscation signature are rewritten through the leet view; every other
/// byte is preserved exactly, including case and numbers. This is the input
/// of opt-in speech decoding — unlike [`apply_leet`], which is a matching
/// view over the whole text, this function is a conservative rewrite.
pub fn decode_obfuscated_tokens(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut token = String::new();
    let flush = |token: &str, out: &mut String| {
        if token.is_empty() {
            return;
        }
        if token_looks_obfuscated(token) {
            out.push_str(&apply_leet(token));
        } else {
            out.push_str(token);
        }
    };
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            token.push(ch);
        } else {
            flush(&token, &mut out);
            token.clear();
            out.push(ch);
        }
    }
    flush(&token, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::{apply_leet, apply_leet_token_aware, decode_obfuscated_tokens};

    #[test]
    fn numbers_survive_the_token_aware_view() {
        assert_eq!(apply_leet_token_aware("tengo 12 libros"), "tengo 12 libros");
        assert_eq!(apply_leet_token_aware("1d10t"), "idiot");
        assert_eq!(apply_leet("123"), "ize");
    }

    #[test]
    fn decode_only_rewrites_signed_tokens() {
        assert_eq!(decode_obfuscated_tokens("eres un 1d10t"), "eres un idiot");
        assert_eq!(decode_obfuscated_tokens("h0la amig0"), "hola amigo");
        assert_eq!(decode_obfuscated_tokens("tengo 12 libros"), "tengo 12 libros");
        assert_eq!(
            decode_obfuscated_tokens("Hola Maria, son las 8"),
            "Hola Maria, son las 8"
        );
    }
}
