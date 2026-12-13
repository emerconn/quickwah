//! Case-insensitive lookahead-capable trigger regex matching for Needle 3 tool definitions.
//!
//! Matches user utterances against per-tool `"triggers"` regex arrays (extracted during
//! [`crate::prompt::normalize_openai_tools`]) using [`fancy_regex::Regex`], supporting negative
//! lookaheads such as `^(?![\s\S]*\b(and|then|also)\b)...` while gracefully skipping any
//! malformed pattern.

use std::collections::HashMap;

use fancy_regex::Regex;

/// Returns normalized tool names (sorted deterministically) that have at least one
/// case-insensitive trigger regex matching `query`.
///
/// Malformed regex patterns or backtracking errors are silently skipped rather than panicking.
#[must_use]
pub fn match_triggered_tools<S: std::hash::BuildHasher>(
    triggers: &HashMap<String, Vec<String>, S>,
    query: &str,
) -> Vec<String> {
    let mut matched = Vec::new();
    for (tool_name, patterns) in triggers {
        let mut tool_hit = false;
        for pat in patterns {
            if pat.is_empty() {
                continue;
            }
            let ci_pat = format!("(?i){pat}");
            let Ok(re) = Regex::new(&ci_pat) else {
                continue;
            };
            if re.is_match(query).unwrap_or(false) {
                tool_hit = true;
                break;
            }
        }
        if tool_hit {
            matched.push(tool_name.clone());
        }
    }
    matched.sort();
    matched
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_case_insensitively_with_negative_lookahead() {
        let mut triggers = HashMap::new();
        triggers.insert(
            "set_lights".to_owned(),
            vec![r"^(?![\s\S]*\b(and|then|also)\b)[\s\S]*\blights?\b".to_owned()],
        );
        triggers.insert("get_weather".to_owned(), vec![r"\bweather\b".to_owned()]);

        assert_eq!(
            match_triggered_tools(&triggers, "Turn ON the Kitchen LIGHTS"),
            vec!["set_lights".to_owned()]
        );
        // Compound query with "and" is rejected by the negative lookahead.
        assert_eq!(
            match_triggered_tools(&triggers, "Turn off the lights and lock the door"),
            Vec::<String>::new()
        );
    }

    #[test]
    fn skips_malformed_regex_and_sorts_deterministically() {
        let mut triggers = HashMap::new();
        triggers.insert(
            "z_tool".to_owned(),
            vec!["[unclosed".to_owned(), r"\bping\b".to_owned()],
        );
        triggers.insert("a_tool".to_owned(), vec![r"\bping\b".to_owned()]);
        triggers.insert("bad_only".to_owned(), vec!["(unclosed".to_owned()]);

        assert_eq!(
            match_triggered_tools(&triggers, "PING now"),
            vec!["a_tool".to_owned(), "z_tool".to_owned()]
        );
    }
}
