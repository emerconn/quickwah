//! Token-level Aho-Corasick keyword biasing automaton for Whistle beam search.
//!
//! Implements the exact *Porting Whistle* keyword biasing rules:
//! - Extending a partial match adds [`DEFAULT_BONUS`] (`+2.0`) per matched token.
//! - Breaking or falling back from an incomplete match pays back the abandoned
//!   unbanked bonus so an abandoned prefix nets `0.0`.
//! - Completing an `n`-token keyword banks its bonus so it is never paid back
//!   (netting `+2.0 * n`), without double-counting overlapping prefixes/suffixes.

use std::collections::{HashSet, VecDeque};

use crate::trace::KeywordHit;

/// Default per-token log-probability bonus for matched keyword tokens (`+2.0`).
pub const DEFAULT_BONUS: f32 = 2.0;

/// Exclusive upper bound on valid text token IDs in Whistle (`0..8192`).
///
/// Language tags (`8192..=8198`) and any token ID `>= TEXT_VOCAB_SIZE` are
/// treated as special tokens and excluded from keyword patterns.
pub const TEXT_VOCAB_SIZE: u32 = 8192;

/// Per-beam state for stepping through a [`KeywordAutomaton`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct KeywordState {
    node: u32,
    accumulated_bonus: f32,
    matched_depth: u32,
}

impl KeywordState {
    /// Current automaton node index (`0` is the root).
    #[must_use]
    pub const fn node(self) -> u32 {
        self.node
    }

    /// Unbanked log-probability bonus currently at risk of payback if the active
    /// partial match is abandoned.
    #[must_use]
    pub const fn accumulated_bonus(self) -> f32 {
        self.accumulated_bonus
    }

    /// Depth of the current automaton node (`0` at root).
    #[must_use]
    pub const fn matched_depth(self) -> u32 {
        self.matched_depth
    }
}

#[derive(Debug, Clone, Copy)]
struct Node {
    edge_start: u32,
    edge_len: u32,
    fail: u32,
    depth: u32,
    /// Length of the longest complete keyword ending at this node (either this
    /// node itself if terminal, or a dictionary suffix via failure links; `0` if none).
    match_len: u32,
}

/// Compiled token-ID Aho-Corasick automaton (`Send + Sync`) for zero-allocation
/// per-step keyword biasing during beam search.
#[derive(Debug, Clone)]
pub struct KeywordAutomaton {
    nodes: Vec<Node>,
    /// Flat array of `(token_id, child_node_index)` sorted by `token_id` within
    /// each node's `[edge_start .. edge_start + edge_len]` slice.
    edges: Vec<(u32, u32)>,
    pattern_count: usize,
    bonus: f32,
    /// Deduplicated human-readable source keyword phrases (populated by
    /// [`crate::WhistleModel::compile_keywords`] or [`Self::with_source_keywords`]).
    source_keywords: Vec<String>,
}

impl Default for KeywordAutomaton {
    fn default() -> Self {
        Self::empty()
    }
}

impl KeywordAutomaton {
    /// Creates an empty automaton that always yields a `0.0` log-prob delta.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            nodes: Vec::new(),
            edges: Vec::new(),
            pattern_count: 0,
            bonus: DEFAULT_BONUS,
            source_keywords: Vec::new(),
        }
    }

    /// Returns `true` if no valid keyword sequences are compiled.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.pattern_count == 0
    }

    /// Returns the number of unique compiled keyword token sequences.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.pattern_count
    }

    /// Returns the number of logical keywords registered in this automaton.
    ///
    /// When built via [`crate::WhistleModel::compile_keywords`] (or annotated with
    /// [`Self::with_source_keywords`]), this returns the unique phrase count rather
    /// than the expanded spelling/token-sequence count; otherwise falls back to [`Self::len`].
    #[must_use]
    pub fn keyword_count(&self) -> usize {
        if self.source_keywords.is_empty() {
            self.pattern_count
        } else {
            self.source_keywords.len()
        }
    }

    /// Returns up to `limit` sample keyword phrases compiled into this automaton.
    #[must_use]
    pub fn sample_keywords(&self, limit: usize) -> Vec<String> {
        self.source_keywords.iter().take(limit).cloned().collect()
    }

    /// Returns all deduplicated source keyword phrases attached to this automaton.
    #[must_use]
    pub fn source_keywords(&self) -> &[String] {
        &self.source_keywords
    }

    /// Attaches deduplicated human-readable keyword labels for telemetry and X-ray UI display.
    ///
    /// Does not affect [`Self::step`] behavior or performance.
    #[must_use]
    pub fn with_source_keywords(mut self, keywords: Vec<String>) -> Self {
        let mut seen = HashSet::with_capacity(keywords.len());
        let mut deduped = Vec::with_capacity(keywords.len());
        for kw in keywords {
            let trimmed = kw.trim();
            if trimmed.is_empty() {
                continue;
            }
            if seen.insert(trimmed.to_lowercase()) {
                deduped.push(trimmed.to_owned());
            }
        }
        self.source_keywords = deduped;
        self
    }

    /// Returns the per-token log-probability bonus configured for this automaton.
    #[must_use]
    pub const fn bonus(&self) -> f32 {
        self.bonus
    }

    /// Returns an exact upper bound on the `delta_log_prob` that [`Self::step`] can
    /// return from `state` for any token ID.
    ///
    /// Used by beam search to prune tokens whose maximum achievable score cannot
    /// beat the current `PER_BEAM`-th candidate without calling [`Self::step`].
    #[must_use]
    #[inline]
    pub fn max_step_delta(&self, state: KeywordState) -> f32 {
        if self.is_empty() {
            return 0.0;
        }
        if !self.bonus.is_finite()
            || self.bonus < 0.0
            || !state.accumulated_bonus.is_finite()
            || state.accumulated_bonus < 0.0
        {
            return f32::INFINITY;
        }
        // In `step()`, any non-root transition yields
        //   `delta = (kept_unbanked + bonus) - acc` with `kept_unbanked <= acc`,
        // and any root fallback yields `delta = -acc <= 0 <= bonus`.
        // Taking `((acc + bonus) - acc).max(bonus)` accounts for IEEE 754 `f32`
        // rounding when `bonus` is not an exact power of two while remaining
        // exact (`== bonus`) for `DEFAULT_BONUS` (`2.0`).
        ((state.accumulated_bonus + self.bonus) - state.accumulated_bonus).max(self.bonus)
    }

    /// Compiles token sequences into an Aho-Corasick automaton using [`DEFAULT_BONUS`].
    ///
    /// Empty sequences and any sequence containing a special token (`>= 8192`)
    /// are filtered out, and duplicate sequences are deduplicated.
    #[must_use]
    pub fn from_token_sequences(sequences: &[Vec<u32>]) -> Self {
        Self::from_token_sequences_with_bonus(sequences, DEFAULT_BONUS)
    }

    /// Compiles token sequences into an Aho-Corasick automaton with a custom
    /// per-token log-probability bonus.
    ///
    /// Empty sequences and any sequence containing a special token (`>= 8192`)
    /// are filtered out, and duplicate sequences are deduplicated.
    #[must_use]
    pub fn from_token_sequences_with_bonus(sequences: &[Vec<u32>], bonus: f32) -> Self {
        let mut valid: Vec<&[u32]> = sequences
            .iter()
            .map(Vec::as_slice)
            .filter(|seq| !seq.is_empty() && seq.iter().all(|&tok| tok < TEXT_VOCAB_SIZE))
            .collect();

        valid.sort_unstable();
        valid.dedup();

        if valid.is_empty() {
            return Self {
                nodes: Vec::new(),
                edges: Vec::new(),
                pattern_count: 0,
                bonus,
                source_keywords: Vec::new(),
            };
        }

        // Build trie adjacency lists. Because `valid` is lexicographically sorted,
        // outgoing edges from every node are naturally inserted in ascending `token_id` order.
        let mut adj: Vec<Vec<(u32, u32)>> = vec![Vec::new()];
        let mut depths: Vec<u32> = vec![0];
        let mut match_lens: Vec<u32> = vec![0];

        for seq in &valid {
            let mut cur: usize = 0;
            for (idx, &tok) in seq.iter().enumerate() {
                let next = if let Some(&(_, child)) =
                    adj[cur].last().filter(|&&(last_tok, _)| last_tok == tok)
                {
                    child as usize
                } else {
                    let child = adj.len();
                    adj[cur].push((tok, child as u32));
                    adj.push(Vec::new());
                    depths.push((idx + 1) as u32);
                    match_lens.push(0);
                    child
                };
                cur = next;
            }
            match_lens[cur] = seq.len() as u32;
        }

        // Flatten adjacency lists into a single contiguous `edges` array.
        let total_edges: usize = adj.iter().map(Vec::len).sum();
        let mut edges = Vec::with_capacity(total_edges);
        let mut nodes = Vec::with_capacity(adj.len());

        for (node_idx, children) in adj.into_iter().enumerate() {
            let edge_start = edges.len() as u32;
            let edge_len = children.len() as u32;
            edges.extend(children);
            nodes.push(Node {
                edge_start,
                edge_len,
                fail: 0,
                depth: depths[node_idx],
                match_len: match_lens[node_idx],
            });
        }

        // Build Aho-Corasick failure links and dictionary suffix `match_len` via BFS.
        let mut queue = VecDeque::new();
        let root_start = nodes[0].edge_start as usize;
        let root_end = root_start + nodes[0].edge_len as usize;
        for &(_, child) in &edges[root_start..root_end] {
            nodes[child as usize].fail = 0;
            queue.push_back(child);
        }

        while let Some(u) = queue.pop_front() {
            let u_node = nodes[u as usize];
            let start = u_node.edge_start as usize;
            let end = start + u_node.edge_len as usize;
            for idx in start..end {
                let (tok, v) = edges[idx];
                let mut f = nodes[u as usize].fail;
                while f != 0 && find_edge_in(&nodes, &edges, f, tok).is_none() {
                    f = nodes[f as usize].fail;
                }
                let fail_target = find_edge_in(&nodes, &edges, f, tok).unwrap_or(0);
                nodes[v as usize].fail = fail_target;
                if nodes[v as usize].match_len == 0 {
                    nodes[v as usize].match_len = nodes[fail_target as usize].match_len;
                }
                queue.push_back(v);
            }
        }

        Self {
            nodes,
            edges,
            pattern_count: valid.len(),
            bonus,
            source_keywords: Vec::new(),
        }
    }

    /// Returns the initial [`KeywordState`] at the root of the automaton.
    #[must_use]
    pub const fn initial_state(&self) -> KeywordState {
        let _ = self;
        KeywordState {
            node: 0,
            accumulated_bonus: 0.0,
            matched_depth: 0,
        }
    }

    /// Advances `state` on `token_id`, returning `(next_state, delta_log_prob)`.
    ///
    /// Performs zero heap allocations.
    #[must_use]
    pub fn step(&self, state: KeywordState, token_id: u32) -> (KeywordState, f32) {
        let (next_state, delta, _, _) = self.step_detailed(state, token_id);
        (next_state, delta)
    }

    /// Replays `tokens` (plus an optional `trailing_token`, such as EOS) through this
    /// automaton for opt-in X-ray tracing, returning `(net_bonus, keyword_hits)`.
    ///
    /// Performs no allocations when the automaton is empty.
    #[must_use]
    pub fn trace_matches<F>(
        &self,
        tokens: &[u32],
        trailing_token: Option<u32>,
        decode: F,
    ) -> (f64, Vec<KeywordHit>)
    where
        F: Fn(&[u32]) -> String,
    {
        if self.is_empty() {
            return (0.0, Vec::new());
        }

        let mut state = self.initial_state();
        let mut net_bonus = 0.0f64;
        let mut hits = Vec::new();

        for (idx, &tok) in tokens.iter().enumerate() {
            let (next_state, delta, banked, match_len) = self.step_detailed(state, tok);
            net_bonus += f64::from(delta);
            if match_len > 0 {
                let end = idx + 1;
                let start = end.saturating_sub(match_len as usize);
                let decoded = decode(&tokens[start..end]);
                let keyword = decoded.trim().to_owned();
                hits.push(KeywordHit {
                    keyword,
                    token_span: [start, end],
                    bonus: banked,
                });
            }
            state = next_state;
        }

        if let Some(eos) = trailing_token {
            let (_next_state, delta) = self.step(state, eos);
            net_bonus += f64::from(delta);
        }

        (net_bonus, hits)
    }

    #[inline]
    fn step_detailed(&self, state: KeywordState, token_id: u32) -> (KeywordState, f32, f32, u32) {
        if self.is_empty() {
            return (KeywordState::default(), 0.0, 0.0, 0);
        }

        let mut cur = if (state.node as usize) < self.nodes.len() {
            state.node
        } else {
            0
        };

        let next_node = loop {
            if let Some(child) = find_edge_in(&self.nodes, &self.edges, cur, token_id) {
                break child;
            }
            if cur == 0 {
                break 0;
            }
            cur = self.nodes[cur as usize].fail;
        };

        if next_node == 0 {
            let delta = -state.accumulated_bonus;
            return (KeywordState::default(), delta, 0.0, 0);
        }

        let node = self.nodes[next_node as usize];
        let kept = node.depth - 1;
        let kept_unbanked = state.accumulated_bonus.min((kept as f32) * self.bonus);
        let new_unbanked = kept_unbanked + self.bonus;
        let delta = new_unbanked - state.accumulated_bonus;

        let (next_accumulated, banked) = if node.match_len > 0 {
            let next_acc = (new_unbanked - (node.match_len as f32) * self.bonus).max(0.0);
            (next_acc, new_unbanked - next_acc)
        } else {
            (new_unbanked, 0.0)
        };

        let next_state = KeywordState {
            node: next_node,
            accumulated_bonus: next_accumulated,
            matched_depth: node.depth,
        };
        (next_state, delta, banked, node.match_len)
    }
}

#[inline]
fn find_edge_in(nodes: &[Node], edges: &[(u32, u32)], node: u32, token_id: u32) -> Option<u32> {
    let n = nodes[node as usize];
    let start = n.edge_start as usize;
    let end = start + n.edge_len as usize;
    let slice = &edges[start..end];
    slice
        .binary_search_by_key(&token_id, |&(tok, _)| tok)
        .ok()
        .map(|idx| slice[idx].1)
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<KeywordAutomaton>();
    assert_send_sync::<KeywordState>();
};

#[cfg(test)]
mod tests {
    use super::*;

    fn run_sequence(ac: &KeywordAutomaton, tokens: &[u32]) -> (KeywordState, f32, Vec<f32>) {
        let mut state = ac.initial_state();
        let mut total = 0.0f32;
        let mut deltas = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            let (next, delta) = ac.step(state, tok);
            state = next;
            total += delta;
            deltas.push(delta);
        }
        (state, total, deltas)
    }

    #[test]
    fn empty_automaton_always_zero() {
        let ac = KeywordAutomaton::empty();
        assert!(ac.is_empty());
        assert_eq!(ac.len(), 0);
        assert_eq!(ac.bonus(), DEFAULT_BONUS);

        let (state, total, deltas) = run_sequence(&ac, &[10, 20, 30, 8192, 0]);
        assert_eq!(state, KeywordState::default());
        assert_eq!(total, 0.0);
        assert_eq!(deltas, vec![0.0, 0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn single_token_exact_match() {
        let ac = KeywordAutomaton::from_token_sequences(&[vec![42]]);
        assert!(!ac.is_empty());
        assert_eq!(ac.len(), 1);

        let (state, total, deltas) = run_sequence(&ac, &[10, 42, 99]);
        assert_eq!(deltas, vec![0.0, 2.0, 0.0]);
        assert_eq!(total, 2.0);
        assert_eq!(state.accumulated_bonus(), 0.0);
        assert_eq!(state.matched_depth(), 0);
    }

    #[test]
    fn multi_token_exact_match_nets_2n() {
        let ac = KeywordAutomaton::from_token_sequences(&[vec![100, 200, 300]]);

        let (state, total, deltas) = run_sequence(&ac, &[5, 100, 200, 300, 6]);
        assert_eq!(deltas, vec![0.0, 2.0, 2.0, 2.0, 0.0]);
        assert_eq!(total, 6.0);
        assert_eq!(state.accumulated_bonus(), 0.0);
    }

    #[test]
    fn partial_prefix_then_mismatch_pays_back_to_zero() {
        let ac = KeywordAutomaton::from_token_sequences(&[vec![10, 20, 30, 40]]);

        let (state, total, deltas) = run_sequence(&ac, &[10, 20, 30, 999]);
        assert_eq!(deltas, vec![2.0, 2.0, 2.0, -6.0]);
        assert_eq!(total, 0.0);
        assert_eq!(state, KeywordState::default());
    }

    #[test]
    fn failure_link_fallback_completes_second_keyword() {
        // Keywords: [1, 2, 3] and [2, 4]
        let ac = KeywordAutomaton::from_token_sequences(&[vec![1, 2, 3], vec![2, 4]]);

        // Input [1, 2, 4]: abandons [1, 2, 3] via failure link to [2], completes [2, 4].
        let (state, total, deltas) = run_sequence(&ac, &[1, 2, 4, 99]);
        assert_eq!(deltas, vec![2.0, 2.0, 0.0, 0.0]);
        assert_eq!(total, 4.0);
        assert_eq!(state.accumulated_bonus(), 0.0);
    }

    #[test]
    fn failure_link_fallback_then_mismatch_nets_zero() {
        // Keywords: [1, 2, 3] and [2, 4, 5]
        let ac = KeywordAutomaton::from_token_sequences(&[vec![1, 2, 3], vec![2, 4, 5]]);

        // Input [1, 2, 4, 99]: falls back to [2, 4] then mismatches -> net 0.0.
        let (state, total, deltas) = run_sequence(&ac, &[1, 2, 4, 99]);
        assert_eq!(deltas, vec![2.0, 2.0, 0.0, -4.0]);
        assert_eq!(total, 0.0);
        assert_eq!(state, KeywordState::default());
    }

    #[test]
    fn deep_failure_link_fallback_adjusts_bonus_cleanly() {
        // Keywords: [1, 2, 3, 4] and [3, 5, 6]
        let ac = KeywordAutomaton::from_token_sequences(&[vec![1, 2, 3, 4], vec![3, 5, 6]]);

        // [1, 2, 3] -> acc 6.0; token 5 falls back to [3, 5] (depth 2, acc 4.0, delta -2.0);
        // token 6 completes [3, 5, 6] (delta +2.0, banked). Net = +6.0.
        let (state, total, deltas) = run_sequence(&ac, &[1, 2, 3, 5, 6, 99]);
        assert_eq!(deltas, vec![2.0, 2.0, 2.0, -2.0, 2.0, 0.0]);
        assert_eq!(total, 6.0);
        assert_eq!(state.accumulated_bonus(), 0.0);
    }

    #[test]
    fn prefix_overlapping_keywords_no_double_counting() {
        // One keyword is a prefix of another: [10, 20] and [10, 20, 30, 40].
        let ac = KeywordAutomaton::from_token_sequences(&[vec![10, 20], vec![10, 20, 30, 40]]);

        // Complete the full 4-token keyword: must net +8.0 (not +12.0).
        let (state, total, deltas) = run_sequence(&ac, &[10, 20, 30, 40, 99]);
        assert_eq!(deltas, vec![2.0, 2.0, 2.0, 2.0, 0.0]);
        assert_eq!(total, 8.0);
        assert_eq!(state.accumulated_bonus(), 0.0);

        // Complete [10, 20], start 30, then mismatch: [10, 20] stays banked (+4.0), 30 paid back.
        let (state2, total2, deltas2) = run_sequence(&ac, &[10, 20, 30, 99]);
        assert_eq!(deltas2, vec![2.0, 2.0, 2.0, -2.0]);
        assert_eq!(total2, 4.0);
        assert_eq!(state2, KeywordState::default());
    }

    #[test]
    fn suffix_overlapping_keywords_no_double_counting() {
        // Overlapping boundary: [10, 20] and [20, 30].
        let ac = KeywordAutomaton::from_token_sequences(&[vec![10, 20], vec![20, 30]]);

        // Input [10, 20, 30]: each of the 3 matched tokens earns +2.0 once -> +6.0 total.
        let (state, total, deltas) = run_sequence(&ac, &[10, 20, 30, 99]);
        assert_eq!(deltas, vec![2.0, 2.0, 2.0, 0.0]);
        assert_eq!(total, 6.0);
        assert_eq!(state.accumulated_bonus(), 0.0);
    }

    #[test]
    fn dictionary_suffix_match_inside_longer_prefix() {
        // [20, 30] is a proper suffix of [10, 20, 30] (which is a prefix of [10, 20, 30, 40]).
        let ac = KeywordAutomaton::from_token_sequences(&[vec![10, 20, 30, 40], vec![20, 30]]);

        // [10, 20, 30, 99]: [20, 30] completes and is banked (+4.0), unbanked 10 is paid back (-2.0).
        let (state, total, deltas) = run_sequence(&ac, &[10, 20, 30, 99]);
        assert_eq!(deltas, vec![2.0, 2.0, 2.0, -2.0]);
        assert_eq!(total, 4.0);
        assert_eq!(state, KeywordState::default());

        // [10, 20, 30, 40]: completes full 4-token keyword -> +8.0.
        let (state2, total2, deltas2) = run_sequence(&ac, &[10, 20, 30, 40]);
        assert_eq!(deltas2, vec![2.0, 2.0, 2.0, 2.0]);
        assert_eq!(total2, 8.0);
        assert_eq!(state2.accumulated_bonus(), 0.0);
    }

    #[test]
    fn repeated_self_overlapping_prefix() {
        // Keyword [7, 7, 8] on input [7, 7, 7, 8] and [7, 7, 7, 99].
        let ac = KeywordAutomaton::from_token_sequences(&[vec![7, 7, 8]]);

        let (state, total, deltas) = run_sequence(&ac, &[7, 7, 7, 8]);
        assert_eq!(deltas, vec![2.0, 2.0, 0.0, 2.0]);
        assert_eq!(total, 6.0);
        assert_eq!(state.accumulated_bonus(), 0.0);

        let (state2, total2, deltas2) = run_sequence(&ac, &[7, 7, 7, 99]);
        assert_eq!(deltas2, vec![2.0, 2.0, 0.0, -4.0]);
        assert_eq!(total2, 0.0);
        assert_eq!(state2, KeywordState::default());
    }

    #[test]
    fn repeated_keywords_in_one_transcript() {
        let ac = KeywordAutomaton::from_token_sequences(&[vec![50, 51], vec![77]]);

        // [50, 51] twice + [77] twice (including back-to-back [77, 77]).
        let (_, total, deltas) = run_sequence(&ac, &[50, 51, 1, 50, 51, 77, 77, 2]);
        assert_eq!(deltas, vec![2.0, 2.0, 0.0, 2.0, 2.0, 2.0, 2.0, 0.0]);
        assert_eq!(total, 12.0);
    }

    #[test]
    fn filters_empty_special_tokens_and_deduplicates() {
        let sequences = vec![
            vec![],
            vec![8192],
            vec![10, 8192, 20],
            vec![10, 8198],
            vec![99999],
            vec![10, 20],
            vec![10, 20], // duplicate
            vec![8191],   // highest valid text token ID
        ];
        let ac = KeywordAutomaton::from_token_sequences(&sequences);
        assert_eq!(ac.len(), 2);
        assert!(!ac.is_empty());

        let (_, total1, _) = run_sequence(&ac, &[10, 20]);
        assert_eq!(total1, 4.0);

        let (_, total2, _) = run_sequence(&ac, &[8191]);
        assert_eq!(total2, 2.0);

        let (_, total3, _) = run_sequence(&ac, &[8192]);
        assert_eq!(total3, 0.0);

        // If all sequences are invalid, automaton is empty.
        let empty_ac = KeywordAutomaton::from_token_sequences(&[vec![], vec![8192], vec![5, 8195]]);
        assert!(empty_ac.is_empty());
        assert_eq!(empty_ac.len(), 0);
    }

    #[test]
    fn max_step_delta_is_exact_upper_bound_for_all_states_and_bonuses() {
        let empty = KeywordAutomaton::empty();
        assert_eq!(empty.max_step_delta(empty.initial_state()), 0.0);

        let patterns = vec![
            vec![1, 2, 3, 4],
            vec![2, 3, 5],
            vec![1, 2],
            vec![7, 7, 8],
            vec![42],
        ];
        let probe_tokens = [0u32, 1, 2, 3, 4, 5, 7, 8, 42, 99, 8191];

        for bonus in [DEFAULT_BONUS, 0.3, 1.5, 0.0] {
            let ac = KeywordAutomaton::from_token_sequences_with_bonus(&patterns, bonus);
            let mut visited = Vec::new();
            let mut queue = VecDeque::new();
            queue.push_back(ac.initial_state());

            while let Some(state) = queue.pop_front() {
                if visited.contains(&state) {
                    continue;
                }
                visited.push(state);
                let bound = ac.max_step_delta(state);
                if (bonus - DEFAULT_BONUS).abs() == 0.0 {
                    assert_eq!(bound, DEFAULT_BONUS);
                }
                for &tok in &probe_tokens {
                    let (next, delta) = ac.step(state, tok);
                    assert!(
                        delta <= bound,
                        "bonus={bonus} state={state:?} tok={tok}: delta={delta} > bound={bound}"
                    );
                    if !visited.contains(&next) {
                        queue.push_back(next);
                    }
                }
            }
            assert!(visited.len() > 1);
        }
    }

    #[test]
    fn keyword_metadata_and_trace_matches_capture_exact_hits_and_bonuses() {
        let ac = KeywordAutomaton::from_token_sequences(&[
            vec![10, 20],
            vec![10, 20, 30, 40],
            vec![20, 30],
            vec![77],
        ])
        .with_source_keywords(vec![
            "  Kitchen  ".to_owned(),
            "kitchen".to_owned(),
            "Living Room".to_owned(),
            String::new(),
            "Thermostat".to_owned(),
        ]);

        assert_eq!(ac.len(), 4);
        assert_eq!(ac.keyword_count(), 3);
        assert_eq!(
            ac.sample_keywords(2),
            vec!["Kitchen".to_owned(), "Living Room".to_owned()]
        );
        assert_eq!(ac.source_keywords().len(), 3);

        let decode = |toks: &[u32]| {
            toks.iter()
                .map(|t| match t {
                    10 => " living",
                    20 => " room",
                    30 => " ceiling",
                    40 => " light",
                    77 => " kitchen",
                    _ => " x",
                })
                .collect::<String>()
        };

        // Complete [10, 20], then mismatch on 99, then [77], then incomplete [10] paid back by EOS 2.
        let (net_bonus, hits) = ac.trace_matches(&[10, 20, 99, 77, 10], Some(2), decode);
        assert!((net_bonus - 6.0).abs() < 1e-6);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].keyword, "living room");
        assert_eq!(hits[0].token_span, [0, 2]);
        assert!((hits[0].bonus - 4.0).abs() < 1e-6);
        assert_eq!(hits[1].keyword, "kitchen");
        assert_eq!(hits[1].token_span, [3, 4]);
        assert!((hits[1].bonus - 2.0).abs() < 1e-6);

        // Prefix-overlapping full match [10, 20, 30, 40]: banked bonuses sum to 8.0 without double-counting.
        let (net_overlap, hits_overlap) = ac.trace_matches(&[10, 20, 30, 40], Some(2), decode);
        assert!((net_overlap - 8.0).abs() < 1e-6);
        let sum_hit_bonus: f32 = hits_overlap.iter().map(|h| h.bonus).sum();
        assert!((f64::from(sum_hit_bonus) - net_overlap).abs() < 1e-6);
        assert_eq!(hits_overlap.last().unwrap().token_span, [0, 4]);

        // Empty automaton produces zero bonus and no hits.
        let empty = KeywordAutomaton::empty();
        assert_eq!(empty.keyword_count(), 0);
        assert_eq!(empty.sample_keywords(5), Vec::<String>::new());
        let (eb, eh) = empty.trace_matches(&[10, 20], Some(2), decode);
        assert!((eb - 0.0).abs() < 1e-6);
        assert_eq!(eh, Vec::<KeywordHit>::new());
    }
}
