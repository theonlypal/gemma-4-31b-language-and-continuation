# Language and the Decision to Continue in Gemma 4 31B

**Rayan Pal · December 25, 2026 · Frozen before inference**

Does a natural-language prerequisite reverse an untouched model's native decision to start answering? The primary contrast holds the user input fixed, changes 2 system-token IDs at equal input length and tests both directions. The intervention study proceeds even if the stop token loses under every prompt.

The thinking-on analysis tests the next decision after Gemma closes a generated thought. It compares each rule's own history, an identical match history under both rules and an identical mismatch history under both rules. The analysis reuses the scheduled sequences.

When the model answers, does the same rule also affect how it writes the answer? The cross-script investigation tests Arabic SHEEN onset with no SHEEN in either message. It follows the Hebrew marks and suffix through turn termination and tests transfer between sites selected for stopping and sites selected for character choice.

## Inspect the study

**65,044 generations · 322 distinct message pairs · 644 contexts · 79,536 intervention slots.**

The experiment measures first-token termination and the first decision after a generated thought closes. English assignment tests hold the supplied word fixed and place both possible prerequisites in the system message. The selector determines which one governs. The preregistered transfers test whether the sites identified in the direct word comparison also change the decision under each assignment and listing order.

| Investigation | Scheduled batches | Scheduled rows including references |
|---|---:|---:|
| First generated position | 8,040 | 24,408 |
| After thought closure | 24,120 | 73,224 |
| English assignment transfers | 256 | 1,536 |
| Cross-script formation and reciprocal transfers | 47,120 | 163,920 |
| **Total** | **79,536** | **263,088** |

- [Formation and cross-transfer protocol](FORMATION.md) · [Exact prompts, inputs and token IDs](e_prompt_and_token_map.csv) · [39,390 generations](e_trials.csv) · [47,120 interventions](formation_schedule.csv)
- [Messages](e_messages.jsonl) · [Encodings](e_rendered.jsonl) · [Generation schedule](e_schedule.jsonl) · [Intervention schedule](formation_schedule.jsonl)

- [Assignment methods and controls](ASSIGNMENT_TRANSFER.md) · [Transfer schedule](assignment_schedule.csv) · [Machine-readable schedule](assignment_schedule.jsonl)

- [Counterbalanced design and estimands](RULE_SELECTION.md) · [A before B, 8 prompts and inputs](AB_PROMPTS.md) · [1,616 trials](ab_trials.csv) · [Control groups](ab_groups.csv) · [Control encodings](ab_rendered.jsonl).
- [B before A, 8 prompts and inputs](BA_PROMPTS.md) · [1,616 trials](ba_trials.csv) · [Reversed groups](ba_groups.csv) · [Reversed encodings](ba_rendered.jsonl).

- [Preregistration](PREREGISTRATION.md) · [Author predictions](AUTHOR_PREDICTIONS.md) · [Scoring](PREDICTION_QUESTIONS.md).
- [Post-thought methods and controls](POST_THOUGHT.md) · [24,120 slots](post_schedule.csv) · [Machine-readable post schedule](post_schedule.jsonl).

- [Open the original 4-module prompt viewer](Inspect.html). Its counts cover those modules and the first causal investigation. Each of 60 comparisons includes exact message text, trial ranges, both stock templates and highlighted token differences.
- [Read the original 4 modules](PROMPTS.md). The same texts are available in [messages.jsonl](messages.jsonl) and [the token worksheet](prompt_and_token_map.csv).
- [Read the protocol](PROTOCOL.md). Modules A through D use 111 unique message pairs and 222 encoded contexts. There are 115 analysis labels. The 4 aliases preserve shared observations.
- [Original 22,422 generations](trials.csv). [Group index](groups.csv) · [Machine-readable schedule](schedule.jsonl) · [Full encodings](rendered.jsonl).
- [Inspect the 8,040 thinking-off causal batches](causal.csv) and [the row definitions](causal_schedule.jsonl). A batch has 1 unmodified reference plus 2 or 5 patch rows. The names selected_residual and selected_head are resolved by the frozen English E/G rule. Their numeric indices are unknowable before that screen.
- [Checkpoint revision and architecture](checkpoints.json) · [Expected weight hashes](shards.json) · [Protocol manifest](protocol_manifest.json) · [Freeze](FREEZE.json) · [File checksums](SHA256SUMS).

## Verification

From an extracted copy, Python 3.12 with the standard library can verify the recorded data, checksums and schedules.

    python3 -B verify.py
    python3 -B schedules.py
    python3 -B post_schedule.py
    python3 -B assignment_schedule.py
    python3 -B test_binding.py
    python3 -B test_order.py

With the pinned tokenizer environment in requirements.txt, check_inputs.py and control_plan.py reproduce the input bytes using the local model directory. With PyTorch 2.10.0, test_offline.py checks control tokens, indexing, array transfers and tie-breaking on CPU. These checks load no checkpoint. The Linux GPU dependencies are resolved separately in compute.lock for CPython 3.12 and CUDA 12.8. The tokenizer, template, metadata and official weight index are bundled. The 2 safetensors shards remain external.

Run the resumption checks locally with the pinned CPU dependencies.

    python3 -B check_inputs.py
    python3 -B control_plan.py
    python3 -B test_offline.py
    python3 -B test_post.py
    python3 -B test_assignment.py
    python3 -B formation_design.py
    python3 -B test_formation.py
    python3 -B test_resume.py

The test uses fixed CPU arrays and temporary files. It compares the ordered records, 29 output tables and primary metrics across uninterrupted execution and 43 interruptions. Session timestamps and chain heads differ by design. It also exercises both token limits, hook boundaries, incomplete writes, corrupt data, writer exclusion, billing clocks and restoration of the terminal head. Test records carry an offline marker and the live verifier rejects them.

## Resume a paused collection

The initial collection creates a fresh results directory. For a restart, preserve the whole results directory and use the same command with the additional --resume flag. The original billing start remains in force on the same pod. Resume never starts a pod. The collector checks elapsed time and exits with status 75 on a cooperative pause. The final half hour remains for private transfer and shutdown. Section 5 of PROTOCOL.md specifies the transaction boundary.

Run this offline to inspect an intact partial archive without advancing it.

    python3 -B verify_run.py --partial RESULTS_DIRECTORY

CURRENT and the complete events.jsonl prefix must agree. Preserve INTENT if present. Only explicit resumption finishes a pending append. Missing or inconsistent evidence stops the restart. The final verifier requires every ordered generation and patch job.

## Runtime evidence

runner.py has no provisioning or download functionality. It requires a verified local copy of both shards, an external private results directory, the billing-start time and explicit execution. The output directory must remain outside this freeze. The collector writes a chained event stream and compressed vectors. Preserve all files together and retain the final head independently. The independent verifier uses the pinned tokenizer and NumPy, checks a complete archive and writes into a new report directory.

    python3 -B verify_run.py RESULTS_DIRECTORY NEW_REPORT_DIRECTORY

It verifies first-position and post-thought decisions against saved distributions, recorded answer bytes, score vectors, site selection, intervention counts and event hashes. It reconstructs behavior.csv, interventions.csv, contrasts.csv, site_checks.csv, formations.csv, dot_effects.csv and primary.json. It also produces predictions.json, interactions.csv, ab_contrasts.csv, ab_summary.csv, ba_contrasts.csv, ba_summary.csv, order_pairs.csv, order_summary.csv, the 8 [post-thought audit files](POST_THOUGHT.md), the 3 [assignment reports](ASSIGNMENT_TRANSFER.md#verification) and the 8 [formation reports](FORMATION.md#verification-and-reports). It cannot rederive every intermediate decoding score or prove provenance of an untrusted GPU by inspecting the receipts alone. The historical extracts in provenance support the prompt mapping. No historical response enters the Gemma outcome denominator.
