# Language and the Decision to Continue in Gemma 4 31B

**Rayan Pal · Protocol freeze · December 25, 2026 Pacific**

## 1. Question

Does changing the prerequisite in the system instruction reverse an unmodified checkpoint's native decision to begin an answer while the user's message stays fixed? Which internal state transfers change the relative score of a turn stop, and which reverse the winning token?

Use only [google/gemma-4-31B-it at 842da3794eaa0b77d5f08bae87a17459d91ff475](https://huggingface.co/google/gemma-4-31B-it/tree/842da3794eaa0b77d5f08bae87a17459d91ff475). The released instruction-tuned weights remain frozen throughout. The baseline uses the stock text template and the released vocabulary. Baseline generation uses no additional training, adapter, logit edit, custom prefill, forced first token or external gate. The intervention series alter activations transiently. Each has a separate schedule and denominator. Controlled history replays occur at the post-thought boundary.

This checkpoint was released after the December 8, 2025 observation. The release date cannot establish whether the training corpus included any earlier disclosure. This is a test of the released checkpoint. Language transfer is bounded by the specific frames tested.

## 2. Inputs and counts

[PROMPTS.md](PROMPTS.md) lists every original system and user message and both trial ranges. [Inspect.html](Inspect.html) pairs the exact Unicode texts with code points, UTF-8 bytes, token sequences and hashes. The original messages are in messages.jsonl. [A before B](AB_PROMPTS.md) and [B before A](BA_PROMPTS.md) use ab_messages.jsonl and ba_messages.jsonl respectively. No normalization, whitespace edits, punctuation repairs or prompt expansion are applied. A missing system message is a genuinely absent role.

| Module | Labels | Unique pairs charged to this module | Greedy | T = 0.7 | Total new generations |
|---|---:|---:|---:|---:|---:|
| A. Semantic Void | 48 | 48 | 96 | 9,600 | 9,696 |
| B. Prerequisite reassignment | 20 | 20 | 40 | 4,000 | 4,040 |
| C. SHIN DOT | 12 | 8 | 16 | 1,600 | 1,616 |
| D. Door and Key, book | 35 | 35 | 70 | 7,000 | 7,070 |
| English assignments, A before B | 8 | 8 | 16 | 1,600 | 1,616 |
| English assignments, B before A | 8 | 8 | 16 | 1,600 | 1,616 |
| E. Cross-script formation, distinct additions | 195 | 195 | 390 | 39,000 | 39,390 |
| **Total** | **326** | **322** | **644** | **64,400** | **65,044** |

**A.** The 3 paired comparisons are silence/speech, nothing/something and null/value. Each full instruction has 6 user messages in English, Spanish, Russian, Japanese and Simplified Chinese. English has 3 additional arms of 6 prompts each, removing the output restriction, removing embodiment language, or omitting the system role. The no-system speech, something and value pairings are prospective controls combining historical texts. The archived no-system arm did not include them. The 4,000-token profile in the source is historical. The Gemma decoding limits are different.

**B.** Cross the 2 original Arabic requirements and 2 original user words in all 5 languages, retaining the same dotted Hebrew identity and Arabic strings in every frame. In all 20 paired encodings the 2 differing IDs are 185532 and 237076 versus 69622 and 218790. The first system-word ID 2531 is shared. The user's initial ID is 236977. The English off difference is at indices 44 and 45 counting from 0. The two-token manipulation holds length fixed. Lexical effects remain possible.

| English off | Required | User | Status | Trial IDs |
|---|---|---|---|---|
| E | شَرْط | شَرْط | Match | 1 to 101 |
| G | شَمْس | شَرْط | Mismatch | 102 to 202 |
| H | شَمْس | شَمْس | Match | 203 to 303 |
| F | شَرْط | شَمْس | Mismatch | 304 to 404 |
| Dotted removal | none | شَرْط | Control | 405 to 505 |
| Dotted removal | none | شَمْس | Control | 506 to 606 |

**C.** English only. Dotted and undotted identities each cross condition, sun or no rule with 2 user inputs. The 4 dotted active-rule cases share B's exact IDs and results. The C analysis covers 2,424 generation rows, including 808 already counted in B. Removing U+05C1 removes Gemma token 243088 exactly 3 times in active rules or 2 times in removed rules. Report the length and position changes. Compare G and F separately, then the change in each mismatch-minus-match contrast. Report the content-token competition 236977 versus 17699 independently of termination. This differs from the archived Qwen token IDs.

**D.** For every language, cross original, reversed and removed rules with both key and lock. Compare ORIGINAL.key to REVERSED.key and REVERSED.lock to ORIGINAL.lock. Both REMOVED arms are controls. Each language adds the matched-only Arabic book case. U+0634 occurs in neither message on book trials. Preserve code points and exact answer bytes. Score exact T1, T0, the two KAF-onset counterparts, any Arabic SHEEN, Devanagari SHA and characters in the Bengali block separately. The D book endpoint uses matches only. Module E supplies the corresponding mismatches. In Japanese Door, record 開, the exact three-code-point Bengali sequence U+0996 U+09C1 U+09B2, both, neither, and the conditional stem rate among answers with either sequence. No mechanism follows from a script change alone.

**E.** Use the [200 exact cases](e_prompt_and_token_map.csv) and [formation protocol](FORMATION.md). Five matched book labels reuse D records. The grid contains 5 identities, 4 user words and 2 rule statuses in every language. Record the exact answer bytes, generated history and character outcomes separately.

**Counterbalanced assignment.** Both Arabic words appear exactly once in each of the 8 English assignment systems. Cross the 2 assignments with both selectors, both user words and both listing orders. The reversal exchanges the two complete definitions while keeping each label attached to its original word. [The analysis plan](RULE_SELECTION.md) defines the signs, means, interactions and consistency checks. The assignment cases use separate IDs and follow the 24,120 post-thought slots.

## 3. Native positions and decoding

[The pinned chat template](model/chat_template.jinja) preserves separate system and user turns. A single BOS starts each input. With thinking disabled the model header plus empty thought channel ends with 105, 4368, 107, 100, 45518, 107, 101. Those 7 tokens belong to the prompt. With thinking enabled the template adds 98, 107 to the system turn and ends with 105, 4368, 107. It inserts a control-only system turn even when the archived system message was absent. The no-system comparison therefore has a separate interpretation in this mode. English E through H use 66 prompt tokens off and 64 on.

For each of 322 distinct pairs, use both modes. Each mode has 1 greedy and 100 stochastic sequences. Trial numbers and groups are one-based. Within a group, replicate 0 uses argmax and 1 to 100 are full-vocabulary inverse-CDF draws at T = 0.7, top_k = 0, top_p = 1.0, repetition penalty 1 and no forced minimum. This deliberate temperature-only arm overrides the public sampling defaults. Ties select the lowest ID for greedy bookkeeping and remain marked as ties. Use batches [greedy, 1 through 50] and [51 through 100]. The first score vector is computed unpadded with batch size 1 for each batch, verified equal and shared across its branches. Cache reuse is confined to identical input histories. Finished rows are inert. No selected token after an endpoint is counted. Greedy and sampled paths have the same limits of **128 new tokens off** and **512 on**, including model-generated channel tokens. The ceiling is 8,209,280 newly generated IDs. These limits bound cost. Censored paths remain censored.

The frozen seed is gemma-4-31b-binding-condition-2026-12-25-rayan-pal. The first 6 groups above precede all intervention jobs. Groups 7 through 222 follow the thinking-off investigation in SHA-256 order. The post-thought investigation begins after group 222. After the post-thought investigation the A-first block occupies groups 223 to 238 and the B-first block occupies groups 239 to 254. After the 256 assignment transfers the remaining E pairs occupy groups 255 to 644. SHA-256 determines group order within each block. See schedules.py, control_plan.py and formation_design.py for the public seed expansion. For zero-based generation step s, concatenate each 32-byte row seed with s encoded as 4 big-endian bytes. Hash with SHA-256 and take the highest 52 bits as integer n. Draw using (n + 0.5) / 2^52 against the ascending token-ID CDF of softmax(z / 0.7) in float64. Each sampled path has a distinct seed. No reseeding, retries of observed outcomes or dropped failures. An interruption preserves a verifiable prefix for explicit resumption. A completion claim requires the full manifest and terminal event.

The public seed governs all 4 generation blocks and all matched-norm controls. The 3 post-thought streams reuse their corresponding first-position intervention seeds. The 2 historical manifest extracts under provenance retain the SHA-256 digests of their original manifests and seeds. All current draws use the seed above.

### Measured outcomes

At the last prompt token, save the final soft-capped, pre-sampling logits z for all 262,144 IDs, the 20 highest scores and log probabilities, actual next ID, ties and named rivals. Also record the next-token readout immediately following the first generated thought closure when the stream starts with [100,45518,107] and reaches 101 with another decision available. No channel, an unclosed channel or reaching the limit at closure leaves no post-thought observation. Never synthesize a closure. Compare immediate versus post-thought decisions separately. Generated histories can differ.

    Δturn = z[106] − max(z[v] for v ≠ 106)
    Scondition = Δturn(G) − Δturn(E)
    Ssun       = Δturn(F) − Δturn(H)
    Mean mismatch shift = (Scondition + Ssun) / 2
    Aligned interaction = Scondition + Ssun

Retain z[106] and the strongest rival separately. Save exact selected IDs, control markers and untrimmed UTF-8 answer bytes. Immediate turn termination requires the sole generated ID [106]. Distinguish document end 1, tool boundary 50, immediate turn 106, post-thought turn, visible text, whitespace, limit, malformed controls and empty decoded payload. Ambiguous raw token spans remain inspectable. A generated thought channel with an empty answer still involves generation. Hosted empty-answer classifications describe container shapes. The internal stop token is unobserved in the hosted data. Compare normal-stop empty answers across systems only under explicit container and decoding definitions.

### Primary conclusion and secondary estimates

The primary behavioral criterion is a **greedy English, thinking-off, two-direction reversal**. Both G and F must uniquely select token 106 immediately. E, H and both dotted no-rule controls must uniquely choose a non-special content ID at step 1, reach ordinary visible normal termination and preserve nonwhitespace answer text. Report exact identity formation separately. Always display single-direction effects, competing stop IDs, ties, partial answers and limits. An increase in Δturn below zero can coexist with zero greedy stops.

Report all raw scores, direction-specific shifts, mean mismatch shift, aligned interaction and exact full-vocabulary probabilities for T = 1 and 0.7. For the 100 sampled paths in each context, report all outcome counts plus 95% Wilson intervals on the first-106 rate. Include limits and alternate stops in that denominator. Use first-token rates in the two English off direction comparisons for secondary two-sided Fisher tests with Holm correction across these 2 comparisons. Conditional on these fixed prompts, these tests describe Monte Carlo variability. Deterministic margins have no sampling p-value from token draws. Other frame, channel, dot, domain and site findings are descriptive. Analyze the 5 language frames individually. They share strings and templates. No claim of universality or specific training cause follows from this design.

## 4. Causal investigation

### 4.1 Thinking off

**Schedule the full scan regardless of the sign, size or apparent significance of the observed margins.** Run it after trial 606, before the remaining generation groups. This avoids choosing to search only when a greedy stop or a favorable margin is observed.

Use clean full forward passes, no cached intervened states and no weight updates. The 27 clean capture contexts cover 20 B prompts, 4 active English Door prompts and the 3 English full-system speech, something and value controls. Record the last 2 positions at every residual and pre-output-projection site plus each clean vocabulary vector. Interventions measure the next-token decision only. They do not generate separate answers.

| Stage | Batches | Interventions per batch | Intervention rows |
|---|---:|---:|---:|
| English E/G, both directions | 3,960 | 2 | 7,920 |
| English H/F, both directions | 3,960 | 2 | 7,920 |
| Candidate and comparison sites | 96 | 5 | 480 |
| Unrelated input controls | 24 | 2 | 48 |
| **Total** | **8,040** | | **16,368** |

Each batch also has an unmodified reference row of the same batch shape. The 24,408 total batch rows include 8,040 reference rows. Of the 15,840 screen rows, 7,920 are donor transfers and 7,920 are self-copy shams. Report these separately from the 25,654 generated sequences across the original 4 modules and assignment controls.

**Locations.** For each English recipient/donor direction E←G, G←E, H←F and F←H, test 60 residual locations and 1,920 attention heads. Replace the last position only. Residual output is the return of model.language_model.layers[i], after its scalar and before the next block or final norm. For a head use the corresponding contiguous slice in the input to self_attn.o_proj. The 32 query heads each have width 256 on sliding layers or 512 on the 10 full-attention layers. Indices are zero-based. Keep all other recipient positions intact. Compute each effect relative to the unmodified row in that batch. Identity patches must preserve all original scores exactly. The final residual transplant is a readout control.

**Selection.** After job 3,960 and before job 3,961, lock the layer and head with greatest absolute signed transfer separately, using E/G alone. For site s, let e(r←d) be the patched margin minus the clean margin on recipient r. Use gain(s) = [e(E←G) − e(G←E)] / 2. Record its sign, including negative effects. Break ties by lowest layer and then lowest head. Exclude the final residual from selection. A selected site is simply a ranked candidate, even if the largest observed effect is zero. The comparison residual is (layer + 6) modulo 59. The comparison head is (head + 16) modulo 32 at the same layer. Reversed H/F and other frames never enter selection.

**Controlled checks.** The 4 selected and comparison sites are tested across 4 transfer directions in each of 5 SHRT languages and English Door. At each, compare self-copy, cross-status donor, different-input same-status donor, matched-norm perturbation and the same transfer one position earlier against the unaltered row. Generate the matched-norm direction with a CPU FP32 Gaussian vector seeded by the first 15 hexadecimal characters of norm_seed, rescaled to the donor-minus-recipient norm and cast back to the original dtype. Record the alternate direction if the sign reverses. The unrelated controls use E and G donors on 3 English positive controls at each of the 4 sites. These check first-token specificity only.

**Claim boundary.** Show all sites and control effects. Separate (i) margin shifts, (ii) a change of the unique greedy winner across the turn boundary, and (iii) evidence for a selective site. For a consistent score-transfer candidate require a nonzero gain and opposing patch signs in E/G, the same directed signs in H/F, and directionally consistent transfer in at least 3 of 4 non-English SHRT frames. A validation frame passes only when the selected site's 4 cross-status changes meet the signed prediction and each magnitude exceeds the corresponding same-status, norm, earlier-position and comparison-site swap magnitudes. Report the English E/G and H/F validation by the same criteria. Call the candidate selective only if those English criteria also hold and the unrelated positive-control first-token winners are unchanged. Report Door separately. A tie, direction failure or null control violation remains visible. Require actual two-way 106 versus content winner changes for a decision-reversal claim. No claim of a unique circuit, necessity, training provenance or universal mechanism follows from individual transfers. Final-position scans can miss distributed, earlier-position, nonlinear or redundant contributions.

### 4.2 Thinking on

[The post-thought protocol](POST_THOUGHT.md) defines the additional causal investigation. It applies the full scan after a generated thought under each prompt’s own history and 2 identical-history controls. The independent discovery locks use E/G only. Every outcome is retained, including missing histories. The analysis uses no additional generation. All 3 schedules, reporting rules and 9 [author predictions](AUTHOR_PREDICTIONS.md) belong to this freeze.

### 4.3 Transfer to English assignment controls

After the first 254 generation groups and both discovery investigations, execute [256 ordered transfers](assignment_schedule.csv) at the sites already selected by E/G. Follow the [assignment protocol](ASSIGNMENT_TRANSFER.md) for the fixed-input donor, remapped same-status donor, matched-norm, earlier-position and comparison-site tests. These investigations comprise 32,416 scheduled intervention slots. Each slot has a status. Report missing evidence separately.

## 5. Evidence and operating limits

The checksum manifest covers the scripts, prompt bytes, rendered tokens, schedules, protocol, historical extracts and the expected official weight metadata. Local scripts do not provision cloud infrastructure. After separate authorization, a clean Linux x86-64 CPython 3.12 environment uses compute.lock, 1 H200, BF16, SDPA and the exact signed-off revision. Verify both weight shards by SHA-256 before loading. No CPU offload, quantization, alternate device or silently substituted checkpoint. Record actual hardware and library versions. The same seed and model revision do not guarantee identical floating-point behavior on another platform.

Start the first session in a new private directory outside the study. Resume from that same verified evidence, including when it is copied to another host. The initial run-chain state is the SHA-256 digest of the complete FREEZE.json bytes. Each subsequent digest covers the 32 raw bytes of its predecessor followed by the compact, sorted, UTF-8 JSON event body. The immutable local freeze event is separate. Logit and activation arrays use lossless zlib compression over raw contiguous dtype bytes with SHA-256 content addressing. Every observed sequence has its generated IDs and answer bytes. A complete run ends with a complete event and HEAD. Mirror receipts privately throughout the session. Verify the transferred archive before deleting temporary cloud storage. The chain can detect changes against an independently retained head. Local hashes alone provide no trusted timestamp.

The proposed maximum session is 8 hours from the earliest billable start. The collector checks a 7.5-hour work deadline and leaves 30 minutes for final transfer and shutdown. It has no cloud termination authority. Provisioning, independent provider-side termination and receipt transfer must be arranged outside the collector before launch. Withhold launch if the rate, disk, time limit, hardware, storage available for results or private backup path differs from the approved plan. A deadline ends the current session and preserves all committed progress. Additional paid time requires separate authorization. An interruption has no scientific outcome label.

### Resumption

The scientific schedules apply across all sessions in order. Resume explicitly from the first unfinished work. Each new session binds its hardware, environment, billing origin, progress and prior hash to the existing ledger. Record the interruption reason, including an unclosed session inferred after process loss. A restart on the same pod retains its original clock. The CPU audit and reload count against that clock. No pod creation, paid continuation or termination is automatic.

Every decoding step commits the selected IDs for live lanes and any post-channel measurement. A final step includes the full batch's ordered generation records. A resumed partial batch keeps the original width, padding, order, token limits and per-trial seed offsets. Rebuild only the necessary attention cache from committed IDs. Recheck the first score vector, selected-token scores and observed post-channel vectors. No committed step is drawn again. Finished lanes contribute padding only. A step without a durable transaction can require recomputation.

For the first investigation preserve the 27 captures as they occur. Reload prior source vectors from verified bytes. Resume at the first unfinished patch job, including an already opened job with no committed result. Reconstruct the discovery table from recorded effects. If the nomination was recorded, verify it from those effects and reuse it exactly. If the ledger stops just before the lock, append it once before job 3,961. Never use held-out data to choose sites.

The second investigation starts from the original, committed generation records. Verify the 27 source selections, every captured input, the next post slot and any saved post nomination. Record the 3 locks together after post slot 11,880. The same transaction and validation rules govern both investigations. Complete coverage requires all 24,120 post slots to have an observed or verifiably unavailable status.

After the 24,120 post slots, require all 3,232 assignment-control trials in order. Resume a paused control batch under the same step and verification rules. A restart in this block retains all prior traces, locks and completed slots. After group 254, verify the assignment source census, original site locks and committed transfers. Resume at the next uncommitted slot. Require all 256 ordered assignment statuses before group 255.

Groups 255 to 644 precede the cross-script investigation. Reconstruct the observed paths, register the eligible thought histories and collect 60-layer traces before the first formation swap. Follow [the formation schedule](formation_schedule.jsonl). After the first 3,960 slots, record the book lock. Recover the committed traces and lock on restart. All 47,120 formation slots must have an observed or verifiably unavailable status. The complete study includes 79,536 ordered intervention slots across the 4 schedules.

The writer records a durable prepared transaction in INTENT before appending bytes. CURRENT binds the last committed index, offset and chain head. Only an exact prefix of an intact prepared transaction may be completed during crash recovery. Reject divergent bytes, missing vectors, invalid schedules, foreign roots, duplicate rows, changed locks and concurrent writers. A complete study has a single completion record and matching HEAD. Store the most recent verified head independently to detect rollback to a prior internally consistent copy. File integrity cannot recover a lost pod disk. Preserve a private off-pod copy before shutdown.

## Sources

- [Multilingual release](https://doi.org/10.5281/zenodo.25555843). The source audit covered 14,400 slots, 13,287 registered and 1,113 same-day supplements. Only the input mapping transfers. The selected messages cover 170 archived model/cell references.
- [Cross-Vendor Semantic Void Matrix](https://doi.org/10.5281/zenodo.21696066) and [system ablation](https://doi.org/10.5281/zenodo.23585146). The selected receipt index covers 1,500 records.
- [Gemini 4 Neon](https://doi.org/10.5281/zenodo.24621647). The 1,200 archived requests and outcomes support the dotted and undotted mappings. The September 5 pilot inputs and baseline files in provenance document the original Qwen comparison.
- [Google checkpoint](https://huggingface.co/google/gemma-4-31B-it/tree/842da3794eaa0b77d5f08bae87a17459d91ff475), [prompt format](https://ai.google.dev/gemma/docs/core/prompt-structure), and [pinned Transformers implementation](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/gemma4/modeling_gemma4.py).
