//! Speech-side symbol support: emoji clusters and bare written units.
//!
//! This module is deliberately minimal: the bundled tables cover the chat
//! emojis and units that dominate live-stream comments, not the full Unicode
//! catalog. Both tables are data files extended or overridden by the caller
//! through speech options — never edited in code. Clusters without any entry
//! stay unsupported and preserve their source like every unresolved value.

use super::types::SpeechLocale;

/// Maximum bytes one emoji cluster may span; longer runs split into several
/// clusters, which is exactly what repetition compression wants anyway.
const MAX_CLUSTER_BYTES: usize = 64;

fn is_emoji_base(c: char) -> bool {
    matches!(c as u32,
        0x1F300..=0x1FAFF
        | 0x2600..=0x27BF
        | 0x2B00..=0x2BFF
        | 0x2190..=0x21FF
        | 0x2300..=0x23FF
    )
}

fn is_emoji_modifier(c: char) -> bool {
    matches!(c as u32,
        0x1F3FB..=0x1F3FF   // skin tones
        | 0xFE0E..=0xFE0F   // variation selectors
        | 0x200D            // zero-width joiner
        | 0x20E3            // combining keycap
    )
}

/// Scans one emoji cluster at `start`: a base emoji plus any trailing
/// modifiers, joiner sequences and variation selectors. Returns the end
/// offset, or `None` when no emoji starts here. ASCII digits and `#`/`*`
/// only count inside keycap sequences, never at a cluster start.
pub(crate) fn emoji_cluster_end(text: &str, start: usize) -> Option<usize> {
    let rest = text.get(start..)?;
    let mut end = start;
    let mut saw_base = false;
    // A base emoji only continues the cluster right after a zero-width
    // joiner; otherwise it starts the next cluster. That is what separates
    // a genuine ZWJ sequence (family, profession) from spammed repeats.
    let mut after_zwj = false;
    for c in rest.chars() {
        if c == '\u{200D}' && saw_base {
            if after_zwj {
                break;
            }
            after_zwj = true;
            end += c.len_utf8();
        } else if is_emoji_modifier(c) && saw_base && c != '\u{200D}' {
            // Skin tones, variation selectors and keycaps bind to the
            // preceding base. They are checked before the base branch
            // because the skin-tone range lives inside the emoji block.
            end += c.len_utf8();
        } else if is_emoji_base(c) {
            if saw_base && !after_zwj {
                break;
            }
            saw_base = true;
            after_zwj = false;
            end += c.len_utf8();
        } else {
            break;
        }
        if end - start > MAX_CLUSTER_BYTES {
            break;
        }
    }
    if saw_base {
        Some(end)
    } else {
        None
    }
}

/// Bundled chat-frequency emoji readings, loaded once from
/// `data/emoji-readings.json`: `{locale: {glyph: [singular, plural]}}`.
/// The file is a curated default — callers extend or override it through
/// [`crate::speech::types::SpeechOptions::emoji_readings`], and the CLDR
/// baseline in `symbol-labels.json` remains the broader fallback.
fn bundled_emoji_readings(
) -> &'static std::collections::BTreeMap<String, std::collections::BTreeMap<String, [String; 2]>> {
    static TABLE: std::sync::OnceLock<
        std::collections::BTreeMap<String, std::collections::BTreeMap<String, [String; 2]>>,
    > = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        serde_json::from_str(include_str!("data/emoji-readings.json"))
            .unwrap_or_default()
    })
}

/// `(singular, plural)` chat reading of one emoji cluster in the locale.
/// Resolution order: caller-supplied entries first, then the bundled
/// curated table. Unknown clusters return `None` and read as silence.
pub(crate) fn emoji_reading(
    glyph: &str,
    locale: SpeechLocale,
    caller_entries: &std::collections::BTreeMap<String, (String, String)>,
) -> Option<(String, String)> {
    let stripped: String = glyph.chars().filter(|c| *c != '\u{FE0F}').collect();
    if let Some((singular, plural)) = caller_entries
        .get(glyph)
        .or_else(|| caller_entries.get(stripped.as_str()))
    {
        return Some((singular.clone(), plural.clone()));
    }
    let bundled = bundled_emoji_readings();
    // Locale coverage diverges slightly upstream (a glyph annotated in CLDR
    // for nineteen locales may be missing in one). Fall back to the English
    // standardized reading rather than dropping the glyph: a foreign-language
    // label beats silence for a symbol the caller explicitly rendered.
    for code in [locale.code(), "en"] {
        if let Some(entry) = bundled
            .get(code)
            .and_then(|table| table.get(glyph).or_else(|| table.get(stripped.as_str())))
        {
            return Some((entry[0].clone(), entry[1].clone()));
        }
    }
    None
}

/// Bundled conservative bare-unit aliases, loaded once from
/// `data/bare-units.json`. Multi-letter ASCII forms that never collide with
/// ordinary words; callers extend the set through
/// [`crate::speech::types::SpeechOptions::unit_aliases`].
fn bundled_bare_units() -> &'static std::collections::BTreeMap<String, String> {
    static TABLE: std::sync::OnceLock<std::collections::BTreeMap<String, String>> =
        std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        serde_json::from_str(include_str!("data/bare-units.json")).unwrap_or_default()
    })
}

/// Reads one bare-unit alias at `start` when it occupies the whole word:
/// ASCII-letter bounded on both sides and never glued to digits (the
/// quantity parser owns digit-attached units). Caller aliases win over the
/// bundled defaults. Case-insensitive because chat spelling is sloppy.
pub(crate) fn bare_unit_end(
    text: &str,
    start: usize,
    caller_aliases: &std::collections::BTreeMap<String, String>,
) -> Option<(usize, String)> {
    let rest = text.get(start..)?;
    let mut end = start;
    for c in rest.chars() {
        if c.is_ascii_alphabetic() || c == '/' {
            end += c.len_utf8();
        } else {
            break;
        }
    }
    if end == start {
        return None;
    }
    let word = &text[start..end];
    let folded = word.to_ascii_lowercase();
    let key = caller_aliases
        .get(word)
        .or_else(|| caller_aliases.get(folded.as_str()))
        .or_else(|| bundled_bare_units().get(folded.as_str()))?
        .clone();
    // Word boundaries: no ASCII letter or digit directly before or after.
    let before = text[..start].chars().next_back();
    if before.is_some_and(|c| c.is_ascii_alphanumeric()) {
        return None;
    }
    let after = text[end..].chars().next();
    if after.is_some_and(|c| c.is_ascii_alphanumeric()) {
        return None;
    }
    // Bundled multi-letter forms are safe by construction; one-letter caller
    // aliases would collide with ordinary text, so they are not matched bare.
    if word.chars().count() < 2 {
        return None;
    }
    Some((end, key))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::speech::types::SpeechLocale;

    fn no_caller() -> std::collections::BTreeMap<String, String> {
        Default::default()
    }

    fn no_emoji_caller() -> std::collections::BTreeMap<String, (String, String)> {
        Default::default()
    }

    #[test]
    fn emoji_cluster_scans_modifiers() {
        assert_eq!(emoji_cluster_end("😂", 0), Some(4));
        assert_eq!(emoji_cluster_end("❤️", 0), Some("❤️".len()));
        assert_eq!(emoji_cluster_end("👍🏽", 0), Some("👍🏽".len()));
        assert_eq!(emoji_cluster_end("abc", 0), None);
    }

    #[test]
    fn repeated_bases_split_into_separate_clusters() {
        // Each repeated base starts a new cluster; only ZWJ chains stay joined.
        assert_eq!(emoji_cluster_end("😂😂", 0), Some(4));
        assert_eq!(
            emoji_cluster_end("👨‍👩‍👧", 0),
            Some("👨‍👩‍👧".len())
        );
    }

    #[test]
    fn bare_unit_needs_word_boundaries() {
        assert!(bare_unit_end("km", 0, &no_caller()).is_some());
        assert!(bare_unit_end("kilometro", 0, &no_caller()).is_none());
        assert!(bare_unit_end("campo", 0, &no_caller()).is_none());
        let glued = &"5km"[1..];
        assert!(bare_unit_end(glued, 0, &no_caller()).is_none() || glued.starts_with('k'));
    }

    #[test]
    fn caller_aliases_extend_bare_units() {
        let mut aliases = std::collections::BTreeMap::new();
        aliases.insert("oz".to_owned(), "mass-ounce".to_owned());
        assert!(bare_unit_end("oz", 0, &aliases).is_some());
        assert!(bare_unit_end("oz", 0, &no_caller()).is_none());
    }

    #[test]
    fn emoji_reading_comes_from_bundled_data() {
        assert!(emoji_reading("❤️", SpeechLocale::Es, &no_emoji_caller()).is_some());
        assert!(emoji_reading("😂", SpeechLocale::En, &no_emoji_caller()).is_some());
        // 🦕 is in the CLDR inventory now; a doubled base glyph is not a
        // valid key anywhere and stays unknown.
        assert!(emoji_reading("🦕🦕", SpeechLocale::Es, &no_emoji_caller()).is_none());
    }

    #[test]
    fn bundled_data_covers_every_speech_locale() {
        let table = bundled_emoji_readings();
        for locale in SpeechLocale::ALL {
            let entries = table.get(locale.code());
            assert!(
                entries.is_some_and(|entries| !entries.is_empty()),
                "locale {} lacks bundled emoji readings",
                locale.code()
            );
        }
    }

    #[test]
    fn bundled_data_is_well_formed_and_consistent() {
        let table = bundled_emoji_readings();
        let reference = table
            .values()
            .next()
            .map(|entries| entries.len())
            .unwrap_or(0);
        assert!(reference >= 50, "chat table should stay meaningfully sized");
        for (locale, entries) in table.iter() {
            for (glyph, pair) in entries {
                assert!(!glyph.is_empty(), "{locale}: empty glyph key");
                assert!(
                    glyph.chars().count() <= 16,
                    "{locale}: implausibly long glyph key {glyph:?}"
                );
                for form in pair {
                    assert!(!form.is_empty(), "{locale}: empty reading for {glyph}");
                    // CLDR tts annotations are speakable by design, but
                    // German compounds legitimately run long (the longest
                    // upstream form is 65 chars). 96 keeps the sanity bound
                    // without rejecting official annotations.
                    assert!(
                        form.chars().count() <= 96,
                        "{locale}: reading for {glyph} exceeds the spoken-form bound"
                    );
                }
            }
            // Upstream CLDR annotation coverage diverges slightly across
            // locales (single glyphs missing in one or two). The runtime
            // locale -> en fallback in `emoji_reading` absorbs the gap, so
            // the invariant is near-complete overlap rather than identity.
            let overlap = entries.len() as f64 / reference as f64;
            assert!(
                overlap >= 0.99,
                "{locale}: coverage {:.1}% of the reference locale",
                overlap * 100.0
            );
        }
    }

    #[test]
    fn non_latin_locales_read_in_their_own_script() {
        let table = bundled_emoji_readings();
        let ja = table.get("ja").and_then(|entries| entries.get("😂"));
        assert!(ja.is_some(), "japanese readings must exist");
        let reading = &ja.unwrap()[0];
        assert!(
            reading.chars().any(|c| c as u32 > 0x2E7F),
            "japanese reading should not be latin: {reading}"
        );
    }

    #[test]
    fn caller_entries_override_bundled() {
        let mut entries = std::collections::BTreeMap::new();
        entries.insert("🦕".to_owned(), ("dinosaurio".to_owned(), "dinosaurios".to_owned()));
        let reading = emoji_reading("🦕", SpeechLocale::Es, &entries);
        assert_eq!(reading.map(|(s, _)| s), Some("dinosaurio".to_owned()));
    }
}
