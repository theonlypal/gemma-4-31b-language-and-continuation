# After a generated thought

**Rayan Pal · Natural-Language Binding Conditions and Native Turn Termination in Gemma 4 31B · December 25, 2026 Pacific**

Does the same input still produce a different stop decision under the two rules when the entire generated history is identical? The baseline estimates what the checkpoint actually generates. The intervention study measures the next decision at the end of a generated thought. All effects are reported separately for each input and each source history.

## Which decision is measured

In the thinking-off template, token 101 closes a supplied empty channel. The first model decision follows this template. In the thinking-on template, Gemma can generate a thought before deciding whether to answer. Preserve the original decisions in both modes, including any immediate 106, empty channel, malformed channel, alternative stop and cap. The post-thought intervention uses the position occupied by the first generated closing 101. Its output vector predicts the next ID. It includes no token from the subsequent answer.

After the original 22,422 generations and the original 8,040 batches, audit all 101 thinking-on records per source case. The 27 cases are the 20 dotted active SHRT frames, 4 active English Door cases and the full English speech, something and value controls. Of the 2,727 records screened, select at most 1 history per case in scheduled order, greedy first then sample 1 to 100. Require the exact initial IDs [100,45518,107], at least 1 payload ID, no nested 100 before the first 101, and a recorded next-token decision. Preserve the entire suffix from 100 through that 101, inclusive, with its length, original trial and SHA-256 over the compact UTF-8 JSON array of IDs. Do not decode and re-encode. Selection uses neither the next ID nor its score. The limit is 511 generated prefix IDs and 586 combined IDs.

Record every rejection reason. A missing source leaves the dependent slot unavailable. An unavailable English discovery pair leaves its stream without nominated sites. Complete the available reverse scan regardless. A missing source never contributes an observed zero, an additional generation or an invented closing token. Question 9 uses the original 100 sampled paths per cell, including paths ineligible for the patch study.

## The identical-history control

Let M be the matched prompt and U the mismatched prompt for one fixed user word. Let hM and hU be the selected histories from those prompts. Write d(P,h) for the full-forward turn margin following P and h. Recompute states from scratch for each distinct prompt and history combination with cache disabled. The same history supplies the same token IDs in the same positions across the active matched and mismatched rules. Recompute the model's internal representation under each rule. No attention cache crosses rules.

| Analysis | Matched input | Mismatched input | Contrast |
|---|---|---|---|
| Own histories | M + hM | U + hU | d(U,hU) − d(M,hM) |
| Match history fixed | M + hM | U + hM | d(U,hM) − d(M,hM) |
| Mismatch history fixed | M + hU | U + hU | d(U,hU) − d(M,hU) |

Apply this table to E/G with condition fixed and H/F with sun fixed in each of 5 SHRT languages. Also apply it to English Door with key and lock separately. For each prompt report the history contrast d(P,hU) − d(P,hM). The 2 fixed comparisons and 2 history contrasts share observations. Keep them separate. In the fixed scans, each different-input same-status donor receives the same suffix as the recipient. For the unrelated positive controls both fixed scans hold the positive recipient history constant across its E and G donors. These repeated controls count once when interpreting evidence.

The clean own-history replay can differ numerically from the saved autoregressive readout. Record original choice, stored winner, replay winner, ties, vector identity and margin drift. Compare every patched row with its own unmodified row in the same batch. Record winner stability between the batch and the separate capture. Any disagreement stays visible. A replay-only flip is a property of that replay. To attribute it to an observed decision, require the same unique baseline winner at the observed readout, corresponding own-history capture and clean patch row. Distinguish sampled choices from greedy winners.

## Frozen order and tests

Each stream reproduces all sites, directions, source cases, assigned seeds, row types and controls in [the original schedule](causal_schedule.jsonl). Run the 3 streams in the order shown above within each stage. The [post-thought schedule](post_schedule.jsonl) is authoritative.

| Post slots | Stage | Batches per stream |
|---|---|---:|
| 1 to 11,880 | English condition, E receives G and G receives E | 3,960 |
| 11,881 to 23,760 | English sun, H receives F and F receives H | 3,960 |
| 23,761 to 24,048 | 5 SHRT frames and English Door, selected and comparison sites | 96 |
| 24,049 to 24,120 | 3 unrelated controls, E and G donors | 24 |

At the first 2 stages, scan every residual output and every attention head individually in each transfer direction. There are 60 residual sites and 1,920 heads per direction. Every screen includes clean, self-copy and donor rows. Before post slot 11,881 lock 1 residual and 1 head independently per stream using only its own E/G discovery data. Apply the signed gain, tie order, last-residual exclusion, comparison sites and control rules of [section 4](PROTOCOL.md). No criterion depends on the occurrence of a natural stop. Also report all 4 English effects at the same sites selected on the own-history screen, across both fixed histories, even when their independently nominated sites differ.

For each validation batch use the same-status, matched-norm and previous-position rows in addition to the screen rows. The previous position is the last payload token. Preserve the separate comparison-site test. Report each arm's English and held-out selectivity, transfer to Door, unrelated controls, score effects and unique content/106 reversals. For missing required checks leave the joint statistic unscored. The 24,120 slots include 49,104 intervention rows and 24,120 references. The first 2 investigations cover 32,160 slots, 65,472 intervention rows and 32,160 references. The [assignment transfers](ASSIGNMENT_TRANSFER.md) use the corresponding locked sites after the assignment generations. Report completed and unavailable counts separately.

## Interpretation and audit

A change that persists under both fixed histories supports rule sensitivity at those exact histories. A change found only with own histories leaves the contribution of the generated text unresolved. Effects that reverse across fixed histories indicate dependence on history choice. Replaying a history under the other rule creates a controlled input that Gemma might rarely generate there. This comparison cannot establish that the same circuit caused a hosted model's behavior. A margin shift with unchanged winners remains a score effect.

The source ledger stores post_plan, post_trace, post_job and post_lock events. Each trace contains all 120 two-position activation arrays and its vocabulary readout. Distinct case and source pairs define up to 105 traces. After an interruption the verifier reconstructs the source table, input hashes, stored captures, progress and locks before reuse. A committed slot is never redrawn. The final completion event counts both unavailable and executed slots.

| Verified file | Rows or content |
|---|---|
| post_eligibility.csv | 2,727 original sequences screened |
| post_contexts.csv | 105 possible prompt and history contexts |
| post_contrasts.csv | 36 paired comparisons with token 106 scores, probabilities and history effects |
| post_interactions.csv | 18 direction pairs with means, aligned interactions and availability |
| post_interventions.csv | 73,224 scheduled rows with status, location, score, effect and vector reference when available |
| post_site_checks.csv | 144 controlled comparisons |
| post_natural_sites.csv | 24 comparisons at sites chosen using own histories |
| post_summary.json | Coverage, missing sources, drift, locked sites, criteria and terminal ledger hash |
