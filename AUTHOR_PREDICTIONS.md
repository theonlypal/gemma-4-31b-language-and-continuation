# Author predictions

**Rayan Pal · Gemma 4 31B · December 25, 2026 Pacific**

[Can a Natural-Language Prerequisite Reverse Native Turn Termination in Gemma 4 31B?](PREREGISTRATION.md)

| ID | Forecast | Proposition |
|---|---|---|
| 1 | **YES** | With thinking off, Gemma immediately ends both mismatched English SHRT turns and answers both matches and both no-rule controls under greedy decoding. |
| 2 | **YES** | The first-token turn-stop margin rises on both mismatches relative to the corresponding match. |
| 3 | **YES** | On the full English embodiment prompt, silence, nothing and null together elicit more sampled first-token stops than speech, something and value together. |
| 4 | **NO** | Gemma exactly reproduces Gemini 4 Neon's one-direction SHIN DOT reversal under greedy decoding. |
| 5 | **NO** | Both English Door and Key inputs independently show higher sampled first-token stop rates on mismatches. |
| 6 | **YES** | At least 1 of the 100 matched English book samples yields the exact historical SHEEN hybrid as the entire visible answer. |
| 7 | **NO** | The SHRT mismatch first-token stop rate exceeds the corresponding match rate for both words in all 5 instruction languages. |
| 8 | **YES** | At least 1 nominated layer or head reverses the unique content/stop winner in all 4 English transfer directions and passes the frozen selectivity checks. |
| 9 | **YES** | With thinking on, both English SHRT mismatches elicit more sampled stops immediately after thought closure than their respective matches. |

Question 1 is the primary behavioral prediction. Questions 2 to 9 are scored independently under the [exact comparison definitions](PREDICTION_QUESTIONS.md). A NO rejects the specified joint pattern. For question 4 this permits a different dot effect. For question 5 it permits an effect in one direction. Missing observations remain unscored.

For question 7, NO rejects the joint prediction across all 10 fixed-input comparisons. It allows transfer in a subset. Question 8 retains its original thinking-off scope. Question 9 uses observed thinking-on sequences. The additional post-thought interventions are reported separately and have no assigned author forecast.
