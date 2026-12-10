//! Lightweight English spoken-number normalization for Home Assistant Assist STT transcripts.
//!
//! Home Assistant's built-in intent response templates (e.g. `HassClimateSetTemperature`'s
//! `slots.temperature | float`) require numeric digits rather than English words like `"seventy"`.
//! This module normalizes common spoken English numbers (`0..=999`) to ASCII digits while leaving
//! ordinary prose (such as `"turn on the kitchen one"`) untouched.

/// Normalizes spoken English number words in `text` to ASCII digits while preserving
/// surrounding punctuation and non-numeric words.
#[must_use]
pub fn normalize_english_numbers(text: &str) -> String {
    if text.trim().is_empty() {
        return text.to_owned();
    }

    let raw_tokens: Vec<&str> = text.split_whitespace().collect();
    let parsed: Vec<Token<'_>> = raw_tokens.iter().map(|&t| split_token(t)).collect();
    let mut out: Vec<String> = Vec::with_capacity(raw_tokens.len());

    let mut i = 0;
    while i < parsed.len() {
        if let Some((value, consumed, lead_punct, trail_punct)) = try_parse_number_span(&parsed, i)
        {
            out.push(format!("{lead_punct}{value}{trail_punct}"));
            i += consumed;
        } else {
            out.push(raw_tokens[i].to_owned());
            i += 1;
        }
    }

    out.join(" ")
}

struct Token<'a> {
    lead_punct: &'a str,
    core: &'a str,
    lower: String,
    trail_punct: &'a str,
}

fn split_token(raw: &str) -> Token<'_> {
    let start = raw.find(|c: char| c.is_alphanumeric()).unwrap_or(raw.len());
    let end = raw
        .rfind(|c: char| c.is_alphanumeric())
        .map_or(start, |idx| {
            idx + raw[idx..].chars().next().map_or(0, char::len_utf8)
        });
    let lead_punct = &raw[..start];
    let core = &raw[start..end];
    let trail_punct = &raw[end..];
    Token {
        lead_punct,
        core,
        lower: core.to_ascii_lowercase(),
        trail_punct,
    }
}

fn parse_unit(word: &str) -> Option<u32> {
    match word {
        "zero" => Some(0),
        "one" => Some(1),
        "two" => Some(2),
        "three" => Some(3),
        "four" => Some(4),
        "five" => Some(5),
        "six" => Some(6),
        "seven" => Some(7),
        "eight" => Some(8),
        "nine" => Some(9),
        _ => None,
    }
}

fn parse_teen(word: &str) -> Option<u32> {
    match word {
        "ten" => Some(10),
        "eleven" => Some(11),
        "twelve" => Some(12),
        "thirteen" => Some(13),
        "fourteen" => Some(14),
        "fifteen" => Some(15),
        "sixteen" => Some(16),
        "seventeen" => Some(17),
        "eighteen" => Some(18),
        "nineteen" => Some(19),
        _ => None,
    }
}

fn parse_tens(word: &str) -> Option<u32> {
    match word {
        "twenty" => Some(20),
        "thirty" => Some(30),
        "forty" => Some(40),
        "fifty" => Some(50),
        "sixty" => Some(60),
        "seventy" => Some(70),
        "eighty" => Some(80),
        "ninety" => Some(90),
        _ => None,
    }
}

fn parse_hyphenated_compound(word: &str) -> Option<u32> {
    let (left, right) = word.split_once('-')?;
    let tens = parse_tens(left)?;
    let unit = parse_unit(right).filter(|&u| u > 0)?;
    Some(tens + unit)
}

fn is_numeric_unit_word(lower: &str) -> bool {
    matches!(
        lower,
        "degree"
            | "degrees"
            | "percent"
            | "minute"
            | "minutes"
            | "second"
            | "seconds"
            | "hour"
            | "hours"
            | "am"
            | "pm"
            | "oclock"
            | "o'clock"
            | "volt"
            | "volts"
            | "watt"
            | "watts"
            | "foot"
            | "feet"
            | "inch"
            | "inches"
            | "meter"
            | "meters"
            | "mile"
            | "miles"
            | "kilometer"
            | "kilometers"
    )
}

fn is_numeric_prefix_word(lower: &str) -> bool {
    matches!(
        lower,
        "to" | "at" | "by" | "for" | "level" | "channel" | "volume" | "speed"
    )
}

/// Attempts to parse a spoken English number (`0..=999`) starting at `tokens[i]`.
/// Returns `(value, tokens_consumed, leading_punct, trailing_punct)`.
fn try_parse_number_span<'a>(
    tokens: &'a [Token<'a>],
    i: usize,
) -> Option<(u32, usize, &'a str, &'a str)> {
    let first = &tokens[i];
    if first.core.is_empty() {
        return None;
    }

    // 1. Hyphenated tens-unit compound (e.g. "seventy-two", "twenty-five").
    if let Some(val) = parse_hyphenated_compound(&first.lower) {
        return Some((val, 1, first.lead_punct, first.trail_punct));
    }

    // 2. "<unit> hundred [and] [<tens> [<unit>] | <teen> | <unit>]" (e.g. "one hundred", "two hundred and five").
    if let Some(hundreds_digit) = parse_unit(&first.lower).filter(|&u| u > 0) {
        if first.trail_punct.is_empty()
            && tokens
                .get(i + 1)
                .is_some_and(|t| t.lead_punct.is_empty() && t.lower == "hundred")
        {
            let mut total = hundreds_digit * 100;
            let mut consumed = 2;
            let mut trail = tokens[i + 1].trail_punct;

            if trail.is_empty() {
                let mut next_idx = i + 2;
                if tokens.get(next_idx).is_some_and(|t| {
                    t.lead_punct.is_empty() && t.trail_punct.is_empty() && t.lower == "and"
                }) {
                    next_idx += 1;
                }
                if let Some(rem) = tokens.get(next_idx).filter(|t| t.lead_punct.is_empty()) {
                    if let Some(val) = parse_hyphenated_compound(&rem.lower) {
                        total += val;
                        consumed = next_idx - i + 1;
                        trail = rem.trail_punct;
                    } else if let Some(tens) = parse_tens(&rem.lower) {
                        total += tens;
                        consumed = next_idx - i + 1;
                        trail = rem.trail_punct;
                        if trail.is_empty() {
                            if let Some(u_tok) =
                                tokens.get(next_idx + 1).filter(|t| t.lead_punct.is_empty())
                            {
                                if let Some(u) = parse_unit(&u_tok.lower).filter(|&u| u > 0) {
                                    total += u;
                                    consumed = next_idx - i + 2;
                                    trail = u_tok.trail_punct;
                                }
                            }
                        }
                    } else if let Some(teen) = parse_teen(&rem.lower) {
                        total += teen;
                        consumed = next_idx - i + 1;
                        trail = rem.trail_punct;
                    } else if let Some(u) = parse_unit(&rem.lower).filter(|&u| u > 0) {
                        total += u;
                        consumed = next_idx - i + 1;
                        trail = rem.trail_punct;
                    }
                }
            }

            return Some((total, consumed, first.lead_punct, trail));
        }
    }

    // 3. Tens + optional unit (e.g. "seventy", "seventy two").
    if let Some(tens) = parse_tens(&first.lower) {
        if first.trail_punct.is_empty() {
            if let Some(next) = tokens.get(i + 1).filter(|t| t.lead_punct.is_empty()) {
                if let Some(u) = parse_unit(&next.lower).filter(|&u| u > 0) {
                    return Some((tens + u, 2, first.lead_punct, next.trail_punct));
                }
            }
        }
        return Some((tens, 1, first.lead_punct, first.trail_punct));
    }

    // 4. Teens (10..=19): always unambiguous.
    if let Some(teen) = parse_teen(&first.lower) {
        return Some((teen, 1, first.lead_punct, first.trail_punct));
    }

    // 5. Single digits (0..=9): convert only in numeric contexts so prose like
    //    "turn on the kitchen one" is left untouched.
    if let Some(unit) = parse_unit(&first.lower) {
        let followed_by_unit = first.trail_punct.is_empty()
            && tokens
                .get(i + 1)
                .is_some_and(|t| is_numeric_unit_word(&t.lower));
        let preceded_by_numeric_cue = unit != 1
            && i > 0
            && tokens[i - 1].trail_punct.is_empty()
            && is_numeric_prefix_word(&tokens[i - 1].lower);

        if followed_by_unit || preceded_by_numeric_cue {
            return Some((unit, 1, first.lead_punct, first.trail_punct));
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_thermostat_and_percent_commands() {
        assert_eq!(
            normalize_english_numbers("Set thermostat to seventy degrees."),
            "Set thermostat to 70 degrees."
        );
        assert_eq!(
            normalize_english_numbers("Set thermostat to seventy-two degrees."),
            "Set thermostat to 72 degrees."
        );
        assert_eq!(
            normalize_english_numbers("Set thermostat to seventy two."),
            "Set thermostat to 72."
        );
        assert_eq!(
            normalize_english_numbers("Dim the kitchen lights to fifty percent."),
            "Dim the kitchen lights to 50 percent."
        );
        assert_eq!(
            normalize_english_numbers("Set brightness to one hundred percent."),
            "Set brightness to 100 percent."
        );
        assert_eq!(
            normalize_english_numbers("Set thermostat to two hundred and five."),
            "Set thermostat to 205."
        );
    }

    #[test]
    fn normalizes_timers_and_single_digits_in_numeric_context() {
        assert_eq!(
            normalize_english_numbers("Set a timer for five minutes."),
            "Set a timer for 5 minutes."
        );
        assert_eq!(
            normalize_english_numbers("Set a timer for one minute and thirty seconds."),
            "Set a timer for 1 minute and 30 seconds."
        );
        assert_eq!(
            normalize_english_numbers("Set volume to eight."),
            "Set volume to 8."
        );
        assert_eq!(
            normalize_english_numbers("Set fan speed to three."),
            "Set fan speed to 3."
        );
    }

    #[test]
    fn preserves_ordinary_prose_and_pronoun_one() {
        assert_eq!(
            normalize_english_numbers("Turn on the kitchen one."),
            "Turn on the kitchen one."
        );
        assert_eq!(
            normalize_english_numbers("Turn on the bedroom lights."),
            "Turn on the bedroom lights."
        );
        assert_eq!(
            normalize_english_numbers("What is the temperature outside?"),
            "What is the temperature outside?"
        );
    }

    #[test]
    fn distinguishes_one_percent_from_one_person_and_room_commands() {
        assert_eq!(
            normalize_english_numbers("Set all lights to one percent."),
            "Set all lights to 1 percent."
        );
        assert_eq!(
            normalize_english_numbers("There is one person in the bedroom."),
            "There is one person in the bedroom."
        );
        assert_eq!(
            normalize_english_numbers("Set the thermostat to sixty eight degrees."),
            "Set the thermostat to 68 degrees."
        );
        assert_eq!(
            normalize_english_numbers("Turn off the kitchen lights."),
            "Turn off the kitchen lights."
        );
    }
}
