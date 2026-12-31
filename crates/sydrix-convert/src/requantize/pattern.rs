//! Tensor-name patterns: dot-separated components, `*` inside a component stands for any run of
//! characters of that one component (so `layers.*.ffn.experts.down` is the same tensor of every
//! layer, and never `mtp.0.ffn.experts.down` or `layers.0.ffn.experts.down.part0`).

/// Whether `name` is matched by `pattern`.
pub fn matches(pattern: &str, name: &str) -> bool {
    let mut p = pattern.split('.');
    let mut n = name.split('.');
    loop {
        match (p.next(), n.next()) {
            (None, None) => return true,
            (Some(pc), Some(nc)) if component(pc.as_bytes(), nc.as_bytes()) => {}
            _ => return false,
        }
    }
}

/// `*` and literals, by the usual two-pointer walk with one backtrack point.
fn component(pattern: &[u8], text: &[u8]) -> bool {
    let (mut p, mut t) = (0, 0);
    let mut star: Option<(usize, usize)> = None;
    while t < text.len() {
        if p < pattern.len() && pattern[p] == b'*' {
            star = Some((p, t));
            p += 1;
        } else if p < pattern.len() && pattern[p] == text[t] {
            p += 1;
            t += 1;
        } else if let Some((sp, st)) = star {
            p = sp + 1;
            t = st + 1;
            star = Some((sp, st + 1));
        } else {
            return false;
        }
    }
    pattern[p..].iter().all(|&c| c == b'*')
}

#[cfg(test)]
mod tests {
    use super::matches;

    #[test]
    fn a_star_is_one_component() {
        let p = "layers.*.ffn.experts.down";
        assert!(matches(p, "layers.0.ffn.experts.down"));
        assert!(matches(p, "layers.27.ffn.experts.down"));
        assert!(!matches(p, "mtp.0.ffn.experts.down"));
        assert!(!matches(p, "layers.0.ffn.experts.down.part0"));
        assert!(!matches(p, "layers.0.ffn.experts.gate_up"));
        assert!(!matches(p, "layers.ffn.experts.down"));
        assert!(!matches(p, "layers.0.1.ffn.experts.down"));
    }

    #[test]
    fn stars_inside_a_component_and_literals() {
        assert!(matches("*.0.ffn.experts.*", "mtp.0.ffn.experts.down"));
        assert!(!matches("layers.*.attn.qkv*", "layers.3.attn.qkv.part0"));
        assert!(matches("layers.*.attn.qkv.*", "layers.3.attn.qkv.part0"));
        assert!(matches("layers.*.attn.q*", "layers.3.attn.q_norm"));
        assert!(matches("lm_head", "lm_head"));
        assert!(!matches("lm_head", "lm_head2"));
        assert!(matches("l*d", "lm_head"));
        assert!(matches("*", "lm_head"));
        assert!(!matches("*", "layers.0"));
        assert!(!matches("", "lm_head"));
        assert!(matches("a*b*c", "aXbYbZc"));
        assert!(!matches("a*b*c", "aXbYbZ"));
    }
}
