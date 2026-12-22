//! Stop-string matching on a token stream.
//!
//! A stop string can span several tokens ("END" arriving as "EN" + "D"), so text that might still
//! turn into a stop string is held back until the next token settles it. Everything released
//! is final: it is never matched again, and the held-back part is shorter than the longest stop.

/// Streams text through a set of stop strings.
#[derive(Debug)]
pub struct StopMatcher {
    /// Non-empty stop strings (an empty one would match everywhere).
    stops: Vec<String>,
    /// Text not yet released: a suffix of what was pushed that is a proper prefix of some stop.
    held: String,
    hit: bool,
}

impl StopMatcher {
    pub fn new(stops: &[String]) -> Self {
        Self {
            stops: stops.iter().filter(|s| !s.is_empty()).cloned().collect(),
            held: String::new(),
            hit: false,
        }
    }

    /// True once a stop string has matched; nothing is released after that.
    pub fn is_hit(&self) -> bool {
        self.hit
    }

    /// Feeds `text`; returns the text that is safe to emit and whether a stop string matched.
    /// On a hit the returned text ends right before the stop string and the rest is dropped.
    pub fn push(&mut self, text: &str) -> (String, bool) {
        if self.hit {
            return (String::new(), true);
        }
        if self.stops.is_empty() {
            return (text.to_string(), false);
        }
        // Only `held` + the new text is searched: a match cannot end inside text released earlier,
        // because `held` was chosen to keep every possible beginning of one.
        let mut buf = std::mem::take(&mut self.held);
        buf.push_str(text);
        if let Some(at) = self.stops.iter().filter_map(|s| buf.find(s.as_str())).min() {
            self.hit = true;
            buf.truncate(at);
            return (buf, true);
        }
        let keep = self.longest_pending_prefix(&buf);
        let split = buf.len() - keep;
        self.held = buf.split_off(split);
        (buf, false)
    }

    /// Ends the stream without a hit: releases the held-back text, which turned out not to be
    /// the start of a stop string. After a hit it returns nothing.
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }

    /// Length of the longest suffix of `buf` that is a proper prefix of some stop string.
    fn longest_pending_prefix(&self, buf: &str) -> usize {
        let mut best = 0;
        for stop in &self.stops {
            // A proper prefix is shorter than the stop; a full match was handled by the caller.
            let max = (stop.len() - 1).min(buf.len());
            for k in (best + 1..=max).rev() {
                // `k` must split both strings between characters, or the comparison would mix
                // bytes of different characters.
                if stop.is_char_boundary(k)
                    && buf.is_char_boundary(buf.len() - k)
                    && buf.as_bytes().ends_with(&stop.as_bytes()[..k])
                {
                    best = k;
                    break;
                }
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matcher(stops: &[&str]) -> StopMatcher {
        let owned: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
        StopMatcher::new(&owned)
    }

    /// Feeds the pieces, then ends the stream the way the worker does: the text released, and
    /// whether a stop matched.
    fn run(stops: &[&str], pieces: &[&str]) -> (String, bool) {
        let mut m = matcher(stops);
        let mut out = String::new();
        for p in pieces {
            let (safe, hit) = m.push(p);
            out.push_str(&safe);
            if hit {
                assert_eq!(m.finish(), "", "nothing is flushed after a hit");
                return (out, true);
            }
        }
        out.push_str(&m.finish());
        (out, false)
    }

    #[test]
    fn no_stops_pass_through_at_once() {
        let mut m = matcher(&[]);
        assert_eq!(m.push("EN"), ("EN".to_string(), false));
        assert_eq!(m.finish(), "");
    }

    #[test]
    fn empty_stop_strings_are_ignored() {
        assert_eq!(run(&[""], &["ab", "c"]), ("abc".to_string(), false));
        assert_eq!(run(&["", "c"], &["ab", "c"]), ("ab".to_string(), true));
    }

    #[test]
    fn stop_spanning_two_tokens() {
        assert_eq!(run(&["END"], &["xEN", "D tail"]), ("x".to_string(), true));
    }

    #[test]
    fn stop_spanning_three_tokens() {
        assert_eq!(
            run(&["END"], &["a", "E", "N", "D", "more"]),
            ("a".to_string(), true)
        );
    }

    #[test]
    fn partial_prefix_is_held_back_until_settled() {
        let mut m = matcher(&["END"]);
        assert_eq!(m.push("hi EN"), ("hi ".to_string(), false));
        assert_eq!(m.push("D"), (String::new(), true));
    }

    #[test]
    fn false_start_is_released() {
        let mut m = matcher(&["END"]);
        assert_eq!(m.push("EN"), (String::new(), false));
        assert_eq!(m.push("X"), ("ENX".to_string(), false));
        assert_eq!(m.finish(), "");
    }

    #[test]
    fn overlapping_starts() {
        // "aaab" contains "aab" at 1; the first "a" is released, the stop is not.
        assert_eq!(
            run(&["aab"], &["a", "a", "a", "b"]),
            ("a".to_string(), true)
        );
        assert_eq!(run(&["aab"], &["aaab"]), ("a".to_string(), true));
        assert_eq!(run(&["aab"], &["aa", "ab"]), ("a".to_string(), true));
    }

    #[test]
    fn several_stops_earliest_match_wins() {
        assert_eq!(
            run(&["two", "one"], &["zero one two"]),
            ("zero ".to_string(), true)
        );
        // The later-listed stop completes first in the stream.
        assert_eq!(
            run(&["xyz", "b"], &["a", "b", "xyz"]),
            ("a".to_string(), true)
        );
        // A held prefix for one stop does not block another that matches.
        assert_eq!(
            run(&["abcd", "bc"], &["a", "b", "c"]),
            ("a".to_string(), true)
        );
    }

    #[test]
    fn longest_pending_prefix_over_all_stops() {
        let mut m = matcher(&["xy", "abcd"]);
        assert_eq!(m.push("1abc"), ("1".to_string(), false));
        assert_eq!(m.finish(), "abc");
    }

    #[test]
    fn multibyte_text() {
        // The stop string spans two tokens, each a whole character.
        assert_eq!(
            run(&["世界"], &["你好世", "界!"]),
            ("你好".to_string(), true)
        );
        // A held prefix made of a multi-byte character.
        let mut m = matcher(&["世界"]);
        assert_eq!(m.push("é世"), ("é".to_string(), false));
        assert_eq!(m.push("x"), ("世x".to_string(), false));
        // Bytes shared by different characters must not match: 世 = E4 B8 96, 丈 = E4 B8 88.
        assert_eq!(run(&["世界"], &["丈界"]), ("丈界".to_string(), false));
    }

    #[test]
    fn stop_at_the_very_start() {
        assert_eq!(run(&["END"], &["END"]), (String::new(), true));
        assert_eq!(run(&["END"], &["E", "ND after"]), (String::new(), true));
    }

    #[test]
    fn held_text_is_flushed_at_the_end_without_a_hit() {
        let mut m = matcher(&["END"]);
        assert_eq!(m.push("done E"), ("done ".to_string(), false));
        assert_eq!(m.finish(), "E");
        assert_eq!(m.finish(), "", "flushed once");
    }

    #[test]
    fn nothing_is_released_after_a_hit() {
        let mut m = matcher(&["END"]);
        assert_eq!(m.push("aEND"), ("a".to_string(), true));
        assert!(m.is_hit());
        assert_eq!(m.push("more"), (String::new(), true));
        assert_eq!(m.finish(), "");
    }

    #[test]
    fn released_text_equals_input_when_no_stop_occurs() {
        let pieces = ["The ", "quick E", "N", "brown ", "fox En", "d"];
        let (out, hit) = run(&["END"], &pieces);
        assert!(!hit);
        assert_eq!(out, pieces.concat());
    }

    #[test]
    fn any_chunking_matches_a_scan_of_the_whole_text() {
        let texts = [
            "aaabaab END END",
            "xENDy ENx EN",
            "世界世界a世b界",
            "abababc abc",
        ];
        let stop_sets: [&[&str]; 4] = [
            &["END"],
            &["aab", "ab"],
            &["世界", "界a"],
            &["abc", "bab", "x"],
        ];
        for text in texts {
            for stops in stop_sets {
                let whole = stops
                    .iter()
                    .filter_map(|s| text.find(s))
                    .min()
                    .map_or((text.to_string(), false), |at| {
                        (text[..at].to_string(), true)
                    });
                for size in 1..=4 {
                    let chars: Vec<char> = text.chars().collect();
                    let pieces: Vec<String> =
                        chars.chunks(size).map(|c| c.iter().collect()).collect();
                    let refs: Vec<&str> = pieces.iter().map(String::as_str).collect();
                    assert_eq!(run(stops, &refs), whole, "{text:?} {stops:?} size {size}");
                }
            }
        }
    }
}
