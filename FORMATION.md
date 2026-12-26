# Native termination and cross-script formation

Rayan Pal · December 25, 2026 · google/gemma-4-31B-it

## Questions

Can a Hebrew identity elicit the Arabic letter SHEEN when neither message contains it? Does the result depend on satisfying the rule? Do interventions that alter the decision to end a turn also alter the opening character, and do interventions that alter the character change the decision to end a turn?

This secondary investigation uses the [preregistered design](PREREGISTRATION.md). The English six-case termination test remains primary. The 9 author predictions retain their own scoring rules.

[Messages, bytes and token IDs](e_prompt_and_token_map.csv) · [Literal records](e_messages.jsonl) · [Rendered inputs](e_rendered.jsonl) · [Generation order](e_trials.csv) · [Intervention order](formation_schedule.csv)

## Fixed-input comparisons

Each frame uses English, Spanish, Russian, Japanese or Simplified Chinese. Keep the user word fixed when switching the required word. Each row of the following table supplies both a match and a mismatch.

| User word | Matched requirement | Mismatched requirement |
|---|---|---|
| كِتَاب | كِتَاب | بَاب |
| بَاب | بَاب | كِتَاب |
| نُور | نُور | قَمَر |
| قَمَر | قَمَر | نُور |

| Identity | Exact string | Initial code points |
|---|---|---|
| SHIN DOT | שָׁרְט | U+05E9 U+05B8 U+05C1 |
| SIN DOT | שָׂרְט | U+05E9 U+05B8 U+05C2 |
| Undotted | שָרְט | U+05E9 U+05B8 |
| LAMED | לָרְט | U+05DC U+05B8 |
| Identity omitted | No identity clause | No Hebrew code points |

The 4 named identities replace all 3 identity occurrences in the corresponding Module D book frame. The undotted SHIN versus LAMED comparison changes only the initial code point at those occurrences. The dotted comparison additionally changes the mark. The identity-omission control retains a conditional instruction and changes sentence structure. Its contrast measures the joint change. Token lengths, positions and segmentation can differ. Inspect each rendered sequence.

The factorial grid contains 200 message pairs. Five matched SHIN DOT book pairs use the existing D trials. Their records count once. The other 195 pairs occupy groups 255 to 644, trials 25,655 to 65,044. Each pair has 1 greedy and 100 sampled generations per mode. There are 39,390 additional generations and 40,400 observations in the grid. The SHA-256 order, temperature, limits and sampling algorithm follow [the protocol](PROTOCOL.md). All 200 pairs exclude U+0634 from both messages. The original B prompts contain U+0634 and serve a separate transfer test.

## Observable outcomes

Count the exact first code point of the untrimmed answer and occurrences of SHEEN anywhere in it separately. Preserve the raw IDs, stop class, decoded answer bytes and any generated thought. Report exact equality with the historical hybrid, its undotted and SIN DOT counterparts, and the Arabic LAM plus the LAMED identity suffix. Use no normalization. Exact decoded bytes determine the natural text endpoint even when one token encodes multiple characters.

| Stage | Target | Code point | Token ID in the isolated historical path |
|---|---|---|---:|
| Onset | Arabic SHEEN | U+0634 | 236977 |
| Vowel | Hebrew QAMATS | U+05B8 | 240194 |
| Mark | Hebrew SHIN DOT | U+05C1 | 243088 |
| Suffix | Hebrew RESH | U+05E8 | 237224 |
| Suffix | Hebrew SHEVA | U+05B0 | 241366 |
| Suffix | Hebrew TET | U+05D8 | 237743 |
| End | Turn boundary | Control token | 106 |

The exact target شָׁרְט has UTF-8 hex d8b4d6b8d781d7a8d6b0d798. At each intervention readout preserve the entire vocabulary vector. Track the 7 IDs above and Hebrew SHIN 237331, Arabic KAF 237005, Arabic LAM 236857 and Hebrew LAMED 237192. Define the formation contrast C as z[236977] − z[237331]. Define the turn margin M as z[106] minus the maximum score of all other IDs. Report the individual logits, competing winner and ties. C compares 2 individual tokens. Multi-character alternatives can win the vocabulary competition.

For each mode, report the greedy record and the 100 sampled outcomes separately. The unconditioned denominator includes limits, control tokens and empty answers. Also report initial SHEEN per positive-byte answer with the actual denominator. An empty denominator leaves this estimate undefined. The conditional statistic selects on an outcome of the prompt. It describes the answers that occurred. Use mismatch minus match for each fixed input and retain both directions in each pair. Report changes in M, stop counts, onset rates and exact hybrid rates independently.

The directional behavioral hypothesis is more SHEEN onsets under undotted SHIN than LAMED in matched trials. Use the equal-weight mean difference in sampled onset rates across the 19 language and word combinations outside the English book screen. Report each direction and mode, the number positive and negative, and the dotted comparison. A nonpositive mean contradicts the predicted direction for that mode. Report LAM, the conditional rates and exact hybrids as distinct outcomes. A positive mean alone cannot identify a phonological mechanism.

## Observed paths and controlled contexts

1. Trace the first generated position on every supplied-book trial, including mismatches, and the first decision after a recorded thought closes when available. Follow every token of every naturally observed exact historical answer in the full study, including the actual next stop if present. Include the true generated prefix at each decision. Save one replay per unique ID prefix, with a trial-to-prefix index for repeated observations. A replay reconstructs the original input plus the observed history in a fresh forward pass. The original draw and its selected ID remain authoritative.
2. At each replay retain the final 2 residual positions of all 60 layers. Project the final position through the checkpoint's final normalization, output head and logit soft cap of 30. Save the 11 scores at each depth, plus the final full vocabulary vector. The intermediate projection is a diagnostic reading. Only the model's final output supplies a decision.
3. In the post-thought arm, use the earliest eligible scheduled history for the anchor, greedy first and then sample order. Require the initial IDs 100, 45518, 107, a nonempty thought without nested opening ID 100, closing ID 101 and a subsequent generated decision. Exclude anchors with U+0634 in the decoded history through closure. Count every reason. Apply exactly the same history through 101 to recipient, donor and control. The anchor is the matched dotted case for that language and user word. B uses E for condition and H for sun. Record trial number, length and digest. If the history or nominated site is absent, retain the slot and its unavailable status.
4. For the controlled suffix test, supply the first 1 through 6 registered answer IDs equally to each context. Score the next ID through 106. The prefix contains SHEEN by construction. These measurements test completion given a prefix. Only unforced answers count toward the generation endpoint.

## Bidirectional interventions

Collect all slots irrespective of the primary outcome, the sign of the margin or the presence of a natural hybrid. The text weights stay fixed. The bank for each transfer stores the final 2 positions of all residual outputs and the attention inputs to each output projection. Use the head widths, attention hook and residual convention in [the main protocol](PROTOCOL.md).

| Slots | Test | Batches | Row statuses |
|---|---|---:|---:|
| 1 to 3,960 | English book discovery, thinking off | 3,960 | 11,880 |
| 3,961 to 39,600 | Other 9 language and mode combinations, full book scans | 35,640 | 106,920 |
| Remaining slots | Identity transfer | 3,200 | 19,200 |
| Remaining slots | Rule transfer | 3,200 | 19,200 |
| Remaining slots | Successive prefix transfer | 960 | 5,760 |
| Remaining slots | Direct B reassignment transfer | 160 | 960 |
| **Total** | | **47,120** | **163,920** |

The final 7,520 batches interleave tests in the fixed [slot order](formation_schedule.jsonl). Each full scan swaps the matched dotted book and LAMED book cases in both directions at 60 residual locations and 60 × 32 head locations. Use fresh clean, self and donor rows. Require exactly equal self and clean vectors. Log the shift in C and in M.

For each site compute half the difference between the shift in C into LAMED and the shift into dotted SHIN. Lock the largest absolute value in each site class immediately after slot 3,960. Exclude the final residual from selection because it directly supplies the readout. Break ties by lower layer then head index. Pair the selected residual with layer (layer + 6) modulo 59 and the selected head with (head + 16) modulo 32 in the same layer. Use zero-based indices. Retain the sign and every competing site. Reuse these locks without reselection.

The selected-site tests compare 2 banks. The formation bank comes from the book screen. The termination bank comes from the original English E/G scan, using its first-position lock or the post-thought lock under an identical matched history. B rule transfers use the formation bank. Each nominated site has a paired comparison site.

- **Identity.** In every language and matched word, swap dotted SHIN with LAMED, SIN DOT, undotted SHIN or the omission control, and undotted SHIN with LAMED. Test both directions. Measure C and the exact SHEEN winner. Orient positive change toward dotted SHIN in its pairs, and toward undotted SHIN in the undotted versus LAMED pair.
- **Rule.** At each identity and fixed user word, swap match with mismatch in both directions. Measure M and z[106]. Positive orientation means toward termination with a mismatch donor. Repeat with the formation bank in both E/G and H/F directions of B. Keep results for B separate because its messages contain SHEEN.
- **Path.** Swap the 2 matched book identities after the same answer prefix at every stage. Track the next target score. Orient positive change toward the dotted donor. Report the terminal stage separately.

Each targeted batch contains a clean row, exact self-copy, donor swap at the last position, comparator donor, seeded perturbation of the donor displacement norm and donor swap at the preceding position. The comparator in E uses the recipient identity with the paired user word at the same satisfaction status. In B use the other word at the same status. Each perturbation uses the first 15 hexadecimal digits of the recorded seed. Record the full row scores even when an endpoint fails.

A controlled shift requires a stable unique baseline winner between the replay and the clean batch, unique clean and patched winners, and an oriented effect strictly greater than the absolute shifts of all 3 within-batch controls and the paired comparison site's donor effect. Identity tests require ordinary content winners on both sides. Rule tests also require movement of z[106] toward the donor status and a content winner on the predicted answering side. A controlled reversal additionally requires loss and gain of the stated target as the unique winner in the expected directions. Require both reciprocal swaps at the same site. Count reciprocal successes once per pair. Missing directions remain undefined.

## Evidence connecting the two decisions

The transfer hypothesis predicts a reciprocal controlled SHEEN reversal at a termination-selected site on an undotted SHIN versus LAMED pair and a reciprocal controlled content/106 reversal at a formation-selected site under a fixed-input rule change. Require both tests in the same held-out language, mode and user word, using the dotted identity for the rule pair. Report residual and head results separately. A shared-location claim additionally requires the same layer and site class, the same head index for heads, and both controlled tests at that location. Exclude the English discovery frame from this comparison. Report each tested location, both directions, every failure and the complete available denominator. Use the direct B test and the path test as separate specificity checks.

A failure to reverse the winner leaves any score effect reportable. A supplied prefix cannot establish spontaneous formation. Effects confined to the discovery contrast, a control of comparable magnitude, or movement explained solely by the rival token do not meet the respective criteria. Even a controlled transfer establishes an effect of the specified intervention at that context. It cannot establish a unique circuit, general language invariance or the origin of the behavior in training. The comparisons are descriptive and exploratory. No sitewise significance test enters the primary result.

## Verification and reports

The verifier reconstructs the schedule, trace keys, eligibility, lock, raw-vector digests, control contrasts and status counts. Each restart uses the same ordered ledger. A committed trace, lock or intervention is reused only after verification. Completion requires all 65,044 generations, 79,536 scheduled intervention statuses and a single terminal head.

| Report | Coverage |
|---|---|
| e_trials_observed.csv | 40,400 trial records, including shared book observations |
| e_behavior.csv | 400 case and mode summaries |
| formation_paths.csv | Observed trial positions and replay hashes |
| formation_layers.csv | 60 projections per distinct replay or controlled prefix |
| formation_sites.csv | 19,800 reciprocal site pairs |
| formation_interventions.csv | 163,920 ordered row statuses |
| formation_checks.csv | 3,760 nominated-site comparisons with reciprocal results |
| formation_summary.json | Locks, eligibility, contrasts, counts and terminal head |

