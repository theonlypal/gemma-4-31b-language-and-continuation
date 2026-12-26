# Does the same internal intervention transfer to a reassigned rule?

**Rayan Pal · December 25, 2026 Pacific · google/gemma-4-31B-it**

Both Arabic words appear in every assignment prompt. The user supplies one of them. The final selector identifies the required word. Does a site selected on the direct English SHRT comparison change the turn decision when the requirement is specified by a label?

## Design

The [A-first](AB_PROMPTS.md) and [B-first](BA_PROMPTS.md) blocks contain 8 message pairs each. Each listing crosses 2 mappings, 2 user words and 2 selectors. Pair cases with identical mapping, definition order and user message. Only the selector ID changes, between 562 and 603. Transfer in both directions within every pair. Each listing supplies 8 directed transfers.

| Input held fixed | Mapping | Recipient | Opposite-status donor | Same-status control donor |
|---|---|---|---|---|
| `شَرْط` | A condition, B sun | A, satisfied | B, unsatisfied | A sun, B condition, select B |
| `شَرْط` | A condition, B sun | B, unsatisfied | A, satisfied | A sun, B condition, select A |

Apply the same construction to both inputs, both mappings and both orders. The control donor changes the selector in the same direction and exchanges the word assignments. It preserves the input and satisfaction status. The main donor preserves the assignments and changes satisfaction. The remapping also changes definition tokens, which limits the interpretation of the control.

## Sites and decision boundaries

The primary SHRT discovery scans nominate 1 residual location and 1 attention head per boundary. Each has a prespecified comparison site. Use those exact 4 locations, including the sign of each discovery gain, before examining assignment outcomes. Assignment data have zero influence on site selection. Report the assigned locations even if the underlying SHRT candidates fail their selectivity checks.

| Slots | Decision | Site selection | History |
|---|---|---|---|
| 1 to 64 | First generated ID, thinking off | Thinking-off E/G lock | Native template |
| 65 to 128 | Next ID after a generated channel closes | Natural E/G lock | Each case's own history |
| 129 to 192 | Same boundary | Fixed-match E/G lock | Match history under all 3 prompts |
| 193 to 256 | Same boundary | Fixed-mismatch E/G lock | Mismatch history under all 3 prompts |

Each row contains 16 directed transfers at 4 sites. The [schedule](assignment_schedule.csv) and [JSONL](assignment_schedule.jsonl) specify every case, donor, source and perturbation seed. The arm-specific locks may select different sites. A within-arm comparison always uses the same selected site across both listing orders, both mappings, both inputs and both directions.

## Source selection and completeness

Start after trial 25,654. For the 16 thinking-on cases, screen all 1,616 generated paths. Use the first eligible history per case in scheduled order, greedy first, then samples 1 through 100. A valid history starts with IDs [100, 45518, 107], has at least 1 payload ID, no nested 100 before the first 101, and a recorded next decision. Retain every ID through that 101. Selection is independent of the next ID and its score. Each context uses 73 prompt IDs plus up to 511 history IDs, or 75 prompt IDs with thinking off. Recompute activations with caching disabled. Fixed histories occupy identical token positions. Log source trials, prefix hashes, context hashes, vocabulary scores and two-position captures. Up to 80 distinct contexts are required, including 16 with thinking off.

Each transfer occupies a fixed slot. Record the slot as unavailable if either necessary history or the arm's E/G lock is missing. If only the same-status history is missing, execute the other 5 rows and mark the control row unavailable. Preserve all missingness in the denominator. Never replace missing histories, select alternative sites or draw extra samples.

## Readouts and interpretation

Each batch has a clean row, a self-copy sham, an opposite-status swap, a same-status swap, a matched-norm perturbation and a swap one position earlier. Use the [original intervention definitions](PROTOCOL.md#4-causal-investigation) at the final input position for the main swap. The self-copy must reproduce the entire clean score vector exactly. Each effect is the change in the token-106 margin relative to that batch's clean row. The matched-norm direction uses the scheduled seed.

For a satisfied recipient, the aligned effect equals the swap effect. For an unsatisfied recipient, negate the swap effect. Evaluate each nominated site separately.

1. **Controlled score transfer.** The aligned effect must have the sign of the original discovery gain. Its absolute magnitude must strictly exceed all 4 control magnitudes, including the comparison site's swap. Zero gain or a tie fails the strict test. A negative discovery gain can support a consistent negative effect.
2. **Directional winner reversal.** A satisfied recipient moves from a unique ordinary content ID to unique 106. An unsatisfied recipient moves from unique 106 to a unique ordinary content ID. Other special IDs and ties do not qualify.
3. **Controlled reversal.** Require both checks above, agreement between the unique clean batch winner and the independent unpatched recipient capture, and a unique donor capture winner of the target class.

Report each criterion by listing (8 directions per site and arm) and jointly (16). Require every direction for a complete positive pattern. Leave the joint flag unscored if any required result is unavailable. Show individual signs, failures and denominators. These are descriptive transfers with no new author forecast or significance test. The tests identify effects of the registered swaps on the next decision. Their scope excludes claims of necessity, a unique circuit, or general abstract reasoning. Listing order and collection block coincide.

## Verification

The journal stores one `assignment_plan`, all `assignment_trace` events and 256 ordered `assignment_job` events. Resume from the first uncommitted slot after checking locks, sources, trace hashes and completed rows. The final completion event requires all 256 statuses.

- `assignment_interventions.csv` contains all 1,536 scheduled row statuses, score components, winner and vector hashes.
- `assignment_checks.csv` contains all 128 selected-site directional checks.
- `assignment_summary.json` records the original locks, source census, trial identifiers, coverage, arm-specific denominators and terminal chain head.

The [offline verifier](assignment_verify.py) reconstructs case matching and history selection independently of the collector. The [scoring rules](assignment_reports.py) use the verified score vectors.
