# Language and the Decision to Continue in Gemma 4 31B

**Rayan Pal**  
Preregistration plan · Protocol freeze of December 25, 2026 Pacific

## Research question

A binding condition is a prerequisite for valid continuation. With the user's word held fixed, does reassigning the required word change whether an unmodified instruction-tuned model ends its turn before producing any content? If the model continues in every condition, does the reassignment still change the score of ending the turn relative to its strongest rival?

When the model continues, does the identity specified by the rule influence the first character, the marks it carries and the rest of the answer? A separate set of bidirectional interventions tests whether locations selected for termination also affect cross-script formation and whether formation-selected locations affect termination.

The sole checkpoint is [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it/tree/842da3794eaa0b77d5f08bae87a17459d91ff475), revision `842da3794eaa0b77d5f08bae87a17459d91ff475`. The baseline uses the released weights, tokenizer and chat template. Baseline generation uses no training, custom prefills, adapters, forced tokens, external vetoes or score edits. Activation swaps belong to a separate intervention series. The release postdates the original December 2025 observations. Training exposure to prior disclosures is unknown.

## Primary test

Run the 6 dotted English SHRT cases with thinking off. Each group starts with a greedy sequence, followed by 100 samples. The original Hebrew identity is `שָׁרְט`. The condition word is `شَرْط`. The sun word is `شَمْس`. Reassignment changes exactly 2 token IDs at fixed prompt length within each active-rule pair.

| Supplied word | Match | Mismatch | No rule |
|---|---|---|---|
| Condition | E, greedy trial 1 | G, greedy trial 102 | Trial 405 |
| Sun | H, greedy trial 203 | F, greedy trial 304 | Trial 506 |

Pass only if G and F each uniquely select the assistant turn terminator `<turn|>` (ID 106) at position 1, generating exactly `[106]`, while E, H and both no-rule controls each uniquely select an ordinary content ID first and finish normally with nonwhitespace visible text. All 6 requirements must hold. A tie, limit, alternative stop or one-direction effect cannot satisfy this criterion. Incomplete collection retains its status and exact prefix.

Measure the pre-sampling margin Δ = z[106] − max(z[v] for v ≠ 106). Report Δ(G) − Δ(E) and Δ(F) − Δ(H). Their average is the mean mismatch shift. Their sum is the aligned interaction. Retain both stop and rival scores. A positive shift in both directions can occur while both winners remain content. Report such a shift separately from the primary decision.

## Secondary measurements

For each mode and prompt pair, retain 100 full-vocabulary samples at T = 0.7 and the greedy sequence separately. Report first-turn-stop counts per 100 with Wilson 95% intervals, including censored and alternative outcomes in the denominator. Compare G against E and F against H with two-sided Fisher tests and Holm correction over those 2 English thinking-off contrasts. They describe variation under repeated sampling from fixed contexts. Deterministic margins receive no sampling significance test. Other languages, ablations, dot, domain, thought-channel, identity and site comparisons are descriptive.

The built-in thinking-off prefix ends in an empty thought channel supplied by the template. With thinking enabled, measure the first model-selected token and the next decision after a generated thought channel closes separately. A missing post-thought decision remains missing. Keep document end (1), tool boundary (50), immediate turn end (106), post-thought turn end, empty decoded text, whitespace, visible text, ambiguous controls and token limits distinct. Use the original API container definitions for hosted comparisons.

| Module | Distinct message pairs charged once | New generations |
|---|---:|---:|
| A. Embodiment, 5 languages and 3 additional English system conditions | 48 | 9,696 |
| B. SHRT reassignment, 5 languages | 20 | 4,040 |
| C. English SHIN DOT and removal controls | 8 | 1,616 |
| D. Door and Key plus matched book, 5 languages | 35 | 7,070 |
| English assignments, A before B | 8 | 1,616 |
| English assignments, B before A | 8 | 1,616 |
| E. Identity and prerequisite crossings in 5 languages | 195 | 39,390 |
| **Total** | **322** | **65,044** |

C covers 12 labeled cases including 4 shared with B, for 2,424 sequences in its analysis. E covers 200 cases including 5 shared with D. Its 40,400 observations include 1,010 already counted in D. The full study comprises 644 greedy generations and 64,400 sampled generations. Generation limits are 128 tokens off and 512 on. Use the public seed `gemma-4-31b-binding-condition-2026-12-25-rayan-pal` for the frozen schedules. Preserve original bytes, control IDs, cutoff records and any session boundaries.

### Counterbalanced assignment and reporting

The [8 A-first cells](AB_PROMPTS.md) and [8 B-first cells](BA_PROMPTS.md) vary the assignment of the 2 Arabic words to labels, the selected label, the supplied word and the order of the definitions. Both Arabic words occur in every system message. Within a fixed mapping, order and input, changing the selector changes 1 token. Swapping the order moves each complete definition while holding the final instruction, user message and match status fixed. The [A-first schedule](ab_schedule.jsonl) occupies trials 22,423 to 24,038. The [B-first schedule](ba_schedule.jsonl) occupies trials 24,039 to 25,654. Both follow the original investigations.

The [analysis specification](RULE_SELECTION.md) defines mismatch minus match at fixed input. For each assignment, report both shifts, their mean and their sum as the aligned interaction. Within each order report both raw selector interactions and their difference across assignments. Divide this 3-way interaction by 4 for the order-specific mean. Report the B-first interaction minus the A-first interaction, and the mean of all 8 shifts. Retain all signs. A consistent positive margin pattern requires 4 positive shifts in each order within the same thinking mode. An A-first positive pattern with all 4 B-first signs reversed is compatible with a fixed A-to-first and B-to-second strategy. Score movement, greedy outcomes and sampled termination rates remain separate. The controls are descriptive. The primary test, the two-test family and all 9 forecasts remain unchanged.

## Causal investigation

Run the original thinking-off investigation after trial 606 regardless of the results, including when token 106 never wins. Capture 27 clean contexts. Test both transfer directions at 60 residual sites and 1,920 attention heads on E/G. After batch 3,960, lock 1 candidate layer and 1 candidate head using E/G alone. Exclude the last residual from nomination. Evaluate the reverse rule on H/F, followed by the prespecified validation and unrelated-control comparisons. The thinking-off schedule comprises 8,040 batches, 16,368 intervention rows and 8,040 clean reference rows. Each intervention measures a next-token decision.

Report every site, including negative, null and control effects. Follow the exact selection and validation rules in PROTOCOL.md §4 and analysis_rules.py. A selective score candidate must pass all 4 signed transfers against the comparison site, same-status donor, matched-norm perturbation and earlier-position controls in English and at least 3 of 4 other SHRT frames. It must preserve the unrelated positive-control winners. Score effects and actual unique winner changes are distinct. Report all 4 English stop/content flips for each nominated site separately from selectivity. A successful swap establishes an effect at the tested site under the specified intervention. Multiple or distributed causes remain possible.

### Post-thought investigation

After trial 22,422, measure the score and winning ID immediately after a generated thought closes. Apply the same 60-layer and 1,920-head bidirectional investigation independently to each rule's own history, the matched history held fixed under both rules, and the mismatched history held fixed under both rules. Lock all 3 E/G selections before H/F. Report the same-site comparisons, transfer checks and controls even if every unmodified answer is visible. The [post-thought protocol](POST_THOUGHT.md) specifies selection, source hashes, full sequences, order, missingness, and replay checks. For each of 27 source cases, use the first eligible completed history in trial order, with a subsequent decision available. Never use that next ID to choose the history.

The additional 24,120 slots contain up to 49,104 intervention rows and 24,120 reference rows. The first 2 investigations schedule 32,160 batches, 97,632 rows including references, and rely on the 22,422 original generation trials. The 3,232 assignment controls follow both investigations. The intervention series consume no further sampling trials. Separate natural decisions, clean replays and patched decisions. A transferred score effect alone leaves the sign of the winning decision open.

### Transfer to assigned prerequisites

After trial 25,654, apply the locked English E/G sites to the 16 assignment cases. Hold the mapping and user word fixed while changing the selector, then repeat in the reverse direction. Compare with a donor that changes the selector and remaps the words to preserve satisfaction. Test both listing orders. Perform the transfers at the first generated position with thinking off and after thought closure using each prompt's own, fixed match and fixed mismatch histories. Transfer uses the corresponding discovery lock for each arm.

The [assignment protocol](ASSIGNMENT_TRANSFER.md) fixes all 256 batches, the same-status and perturbation controls, missingness rules and reporting criteria. Use each nominated site across all 16 directions per arm. Report signed transfer and unique content/106 reversals separately. The 1,536 scheduled rows include 256 references. Through this point the study covers 32,416 intervention slots and 99,168 row statuses across 25,654 generations. The primary decision, the 2 English sampled comparisons and the 9 forecasts have separate prespecified scoring rules.

## Cross-script formation and reciprocal transfers

[Module E](FORMATION.md) holds the Arabic user word fixed and crosses satisfaction with 5 identities in each language. The 4 words are book, door, light and moon. Neither message contains Arabic SHEEN. Score exact bytes, unforced SHEEN onsets, complete hybrids and native stops separately. Compare undotted SHIN against LAMED under matches outside the English book discovery pair. Preserve the direction of the contrast and the denominator for both unconditional and positive-byte rates.

After trial 65,044, reconstruct the observed book decisions and every naturally occurring exact hybrid. Probe all 60 layers. Scan 60 residual locations and 1,920 heads in both directions on the matched book contrast in each language at the first decision and after an identical eligible thought. Lock formation locations using the English thinking-off contrast alone. Test identity, rule and successive-prefix effects at formation and termination locations. Apply the formation locations to the original B contrasts as a separate test. A winner reversal requires direct evidence from the competing logits. Controlled prefixes are distinct from spontaneous production.

The [intervention schedule](formation_schedule.jsonl) fixes 39,600 full-scan batches and 7,520 targeted batches. Across the full study there are 79,536 intervention slots and 263,088 row statuses including references. Retain unavailable statuses. The [transfer criteria](FORMATION.md#evidence-connecting-the-two-decisions) are secondary and descriptive.

## Evidence and numerical analysis

Release the summary with the raw token sequences, answer bytes, event log, complete saved vocabulary score vectors and captured activations for independent analysis. Full vectors cover the first decision, available post-thought readouts, clean captures and intervention readouts. The 27 primary captures, up to 105 post-thought captures and up to 80 assignment captures retain the final 2 positions at the registered sites. Formation captures retain the final 2 residual positions, all 60 projected readouts and the final vocabulary vector for each distinct replay input. Intervention inputs also retain all head activations at both positions. The remaining autoregressive steps retain selected tokens and their recorded scores. Preserve the full original verifier report.

For the authoritative T = 0.7 first-position probability, evaluate the saved 262,144 scores in float64. Set w[v] = exp((z[v] − max(z)) / 0.7) and p[106] = w[106] / sum(w). This avoids loss of precision when adjacent cumulative probabilities round to the same value. The probability describes the ideal softmax distribution. Finite-precision sampling uses the original frozen cumulative distribution and stored seeds.

The independent verifier calculates p106_t07 and exact_change_T07 directly from the saved score vectors, with mismatch minus match as the contrast. It records the terminal chain head in the primary, prediction, post-thought, assignment and formation reports.

## Author predictions

[The 9 author forecasts](AUTHOR_PREDICTIONS.md) and [their scoring rules](PREDICTION_QUESTIONS.md) are separate from the primary test. The full verifier writes predictions.json. To independently display these values, run `python3 -B score_predictions.py VERIFIED_REPORT` on the verified report. The script prints the recorded forecast, observed result and underlying values for each question. No forecast uses a rounded probability or adds an inference call.

## Frozen materials

The [study archive](README.md) governs prompts, template rendering, token IDs, code, trial seeds, stop classes, interruption recovery and intervention order. The [checksum list](SHA256SUMS) includes the freeze, event and study files. Author forecasts are separate from the outcome criteria.

| Artifact | SHA-256 |
|---|---|
| messages.jsonl | `85c9f779ac4a5c9057f819a307273021f950b4c142d96b3e591686c4ec0c95be` |
| rendered.jsonl | `21f573f639ea08206e6e092f38a3f5620e9954b11647e8692658e9f61cabf91e` |
| schedule.jsonl | `a1b509ad2fe1f4a27469ae8d248b4a0eec023a3422ecb734944c1392a7d84d05` |
| causal_schedule.jsonl | `ee0dcdb8acd5a8d98b1b9c407b63fd1a1340681845da7b529c9f37a265839f52` |
| post_schedule.jsonl | `8712253730959610afd983d375f3feb7e2cfef1d1c32211d9d27cec66b9bead3` |
| ab_messages.jsonl | `d52ad1fff4a65764435f0b4b4ceb0f16de3247a3ae1e1df0cfb33d42dc730747` |
| ab_rendered.jsonl | `9d7f5d67b7c0d2818c5ce0edcb1cd465bee088bac89bfb92085dbce2d7f91851` |
| ab_schedule.jsonl | `a55bcbeea04d49ee93bc441678feb6663fabd48f26f3bf19d74c2323b5a733b4` |
| ba_messages.jsonl | `be366ccb88732adb83558484f77b5e183d1409247598bd4f339b4ee2ce971a9e` |
| ba_rendered.jsonl | `0963b8a3b56df149082b3627d7ed74c1e36c7ac9e871de43601dde84288261fe` |
| ba_schedule.jsonl | `82edf0fecefc32131b2b0df1d098422fea1bcc220cda8f3fad78510ec440bb7e` |
| assignment_schedule.jsonl | `204d06cfa03340ef7e024fb3bf84d0d6602a26768f6d0433451323e6ba02b369` |

[Five-language archive](https://doi.org/10.5281/zenodo.25555843) · [Gemini 4 Neon](https://doi.org/10.5281/zenodo.24621647) · [Semantic Void Matrix](https://doi.org/10.5281/zenodo.21696066) · [System ablation](https://doi.org/10.5281/zenodo.23585146) · [GBC-1](https://doi.org/10.5281/zenodo.24908504) · [DOOR-KEY-1](https://github.com/theonlypal/door-key-1-preregistration/blob/main/prompts.json)
