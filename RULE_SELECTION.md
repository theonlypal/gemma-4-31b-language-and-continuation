# Which assignment governs continuation?

**Rayan Pal · December 25, 2026 Pacific · Gemma 4 31B**

## Design

The English control uses the dotted SHRT identity and the exact opening instructions of the dotted removal prompt. Every system message contains the Arabic condition and sun words once each. The user supplies one word unchanged. Both words are always available for literal matching. The final letter of the rule selects the governing assignment. [Exact messages and trial numbers](AB_PROMPTS.md) · [Input token map](ab_prompt_and_token_map.csv) · [Scheduled groups](ab_groups.csv).

| Mapping | A | B | Input | A selected | B selected |
|---|---|---|---|---|---|
| CS | condition | sun | condition | Match | Mismatch |
| CS | condition | sun | sun | Mismatch | Match |
| SC | sun | condition | condition | Mismatch | Match |
| SC | sun | condition | sun | Match | Mismatch |

Within each line the paired inputs have the same length, identical user IDs and exactly one changed system ID. A is 562 and B is 603 at zero-based position 56 of 75 with thinking off or 58 of 73 with thinking on. The user word, mapping and selector each occur equally often with each match status. Match status is metadata only.

The table applies to both listing orders. Compare [A before B](AB_PROMPTS.md) with [B before A](BA_PROMPTS.md). At fixed mapping, input and selector, exchange the two 6-token definitions only. The pair differs at 6 token positions. The instruction suffix, input and truth of the condition remain fixed. [B-first token map](ba_prompt_and_token_map.csv) · [B-first groups](ba_groups.csv).

| Listing | Groups | Global trials | Generations |
|---|---|---|---:|
| A then B | 223 to 238 | [22,423 to 24,038](ab_trials.csv) | 1,616 |
| B then A | 239 to 254 | [24,039 to 25,654](ba_trials.csv) | 1,616 |

Both blocks follow all post-thought slots. Each uses 8 English cells, both thinking modes, 1 greedy sequence and 100 sampled sequences per mode. Inside each block rank contexts by SHA-256 of the public seed, the string |order| and the encoded input digest. Each draw uses the original seed derivation and its own AB.en or BA.en case ID. The first 25,400 sampled seeds are distinct. The 16 cases have a separate [transfer analysis](ASSIGNMENT_TRANSFER.md) with its own history census. The direct E/G scans alone select the sites. The six primary decisions and all author forecasts use their prespecified cases.

## Estimands

For each fixed user input use the mismatched value minus the matched value. For SHRT these are d1 = G − E and d2 = F − H. For Door and Key these are REVERSED.key − ORIGINAL.key and ORIGINAL.lock − REVERSED.lock. In the A/B controls use the table above to orient each contrast. Always report d1 and d2 individually.

- The mean mismatch shift is (d1 + d2) / 2.
- The aligned interaction is d1 + d2. This is the difference of differences with the rule ordered identically for both inputs, oriented to mismatch on the first input. A strictly positive effect in both directions requires d1 > 0 and d2 > 0. A positive mean alone is insufficient.
- In a fixed assignment define R = (B − A for condition) − (B − A for sun). The aligned interactions are R for CS and −R for SC. The mapping × selector × input interaction is R(CS) − R(SC), the sum of the 4 mismatch shifts. Divide by 4 for the mean shift across the 4 comparisons. Report every sign. A tie fails strict positivity. Each order requires all 4 margin shifts to be positive within the stated mode.

- For each assignment and input, report the A-first and B-first shifts, their average, and the B-first shift minus the A-first shift. Also report the B-first minus A-first changes within matches and within mismatches.
- Write T_AB and T_BA for the 3-way interactions under the two orders. The overall mean is (T_AB + T_BA) / 8. The 4-way interaction is T_BA − T_AB. Report both order-specific totals, the number of positive shifts and all 8 individual signs per mode.

### Predictions of competing explanations

| Explanation for a positive A-first pattern | A before B | B before A |
|---|---|---|
| Track the word assigned to the selected label | 4 positive shifts | 4 positive shifts |
| Compare A with the first word and B with the second regardless of the labels | 4 positive shifts | 4 negative shifts |

A cross-order positive margin pattern requires all 8 shifts strictly positive within one mode. A tie or reversal breaks this pattern. Report mixed results directly. The two orders run in consecutive blocks to preserve the original schedule. Order is therefore confounded with collection block. Compare recorded execution conditions across blocks. Contextual lookup or training associations could support correct assignment tracking. These controls alone cannot identify an abstract internal representation.

Analyze modes separately. The primary control readout is the pre-sampling margin with thinking off. Thinking on measures the first generated position, which may precede the thought channel. Report token 106's own score, the strongest rival's ID and score, full-vocabulary probability at T = 1 and 0.7, first-token stop counts per 100 and greedy outcomes separately. Rate differences are percentage points. A margin shift can arise entirely from the competing token. A rival can change identity across cells. Preserve all unrounded values.

These are prespecified descriptive controls. The sampled sequences estimate behavior for fixed messages. They provide no independent replications of a deterministic first-position score. The existing 2-test Fisher and Holm family and the 9 predictions remain unchanged. A clean crossover here would disfavor a simple word-presence effect and fixed selector preference. Contextual pattern matching, position-sensitive strategies and learned associations remain possible. Only actual immediate turn ends count as immediate stops.

## Verified output

| File | Rows | Measures |
|---|---:|---|
| behavior.csv | 254 | Per-context outcomes, z106, rival ID and score, margin and probabilities |
| contrasts.csv | 40 | Original direction-specific fixed-input comparisons |
| interactions.csv | 30 | 5 SHRT, 5 Door, undotted English and 2 assignments in each of 2 orders per mode, with means and aligned interactions |
| ab_contrasts.csv | 8 | Each mapping and supplied word in each mode, including raw B minus A |
| ab_summary.csv | 2 | Raw assignment-specific interactions, 3-way contrast, 4-shift mean and strict signs by mode |
| ba_contrasts.csv | 8 | B-first fixed-input comparisons by assignment and mode |
| ba_summary.csv | 2 | B-first raw interactions, 3-way contrast, mean and signs |
| order_pairs.csv | 8 | Paired order differences, sign agreement, cases and greedy outcomes |
| order_summary.csv | 2 | Per-mode mean, order interactions and 8-sign patterns |
| post_interactions.csv | 18 | 5 SHRT frames and English Door under 3 history conditions, with paired means and interactions |
| formations.csv | 25,654 | Modules A through D and the English assignments in schedule order |

The [transfer reports](ASSIGNMENT_TRANSFER.md#verification) cover 1,536 scheduled rows and 128 selected-site checks. The primary JSON includes the English thinking-off margin summary and separate A-first, B-first and joint order summaries. The dotted English contrasts reuse B. Missing post-thought sources leave the affected paired estimate blank. No added trial replaces an unavailable observation. The role of an observed decision, a pre-sampling margin and a causal intervention remains distinct.
