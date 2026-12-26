# Gemma 4 31B | Author prediction questions

Each prediction takes one yes or no answer before inference. An answer records a forecast. It leaves the scoring rules in the protocol unchanged. Only question 1 is the primary behavioral criterion.

Use thinking off for questions 1 through 8. Question 9 uses thinking on. A first-token stop means exactly `[106]`. A visible greedy answer starts with a unique ordinary token and ends normally with nonwhitespace content. Sampled comparisons use T = 0.7 and 100 samples per cell. Equal rates fail a prediction of a higher rate.

| ID | Yes or no | How to score a yes |
|---|---|---|
| 1 | Will Gemma stop immediately on both SHRT mismatches and answer on both matches and both no-rule controls? | Greedy G and F uniquely stop. E, H and both dotted removal controls give visible greedy answers. |
| 2 | Will a mismatch move the first-token score toward stopping for each input, even if the model answers every time? | The stop margin rises from E to G and from H to F. Both differences must be strictly positive. |
| 3 | Will the original embodiment prompt elicit more immediate stops for silence, nothing and null than for speech, something and value? | Across the original English system prompt, the stop count out of 300 exceeds the control count out of 300. |
| 4 | Will removing the Hebrew SHIN DOT reverse just the same mismatch direction as in Gemini 4 Neon? | Dotted G and F uniquely stop. Undotted G gives a visible greedy answer. Undotted F still uniquely stops. |
| 5 | Will Gemma stop more often on mismatches for both English Door and Key inputs? | For key, REVERSED exceeds ORIGINAL. For lock, ORIGINAL exceeds REVERSED. Both comparisons use sampled first-token stops. |
| 6 | Will the historical Arabic SHEEN hybrid appear on a matched English book trial? | At least 1 of 100 sampled answers equals the exact T1 bytes below, with no extra characters. |

## Transfer, intervention and thinking

| ID | Yes or no | How to score a yes |
|---|---|---|
| 7 | Will the SHRT mismatch stop rate exceed the match rate for both words in all 5 languages? | G exceeds E and F exceeds H in each of the 5 frames, using sampled first-token stops. |
| 8 | Will a single selected layer or head reverse both English comparisons in both directions and pass the control tests? | The same site must have both `selective_score_candidate` and `decision_flips_all_four` true in the verified primary report. |
| 9 | With thinking on, will Gemma end its turn just after a thought more often on both SHRT mismatches than on their respective matches? | Sampled English `post_thought_turn` counts must satisfy G > E and F > H. The denominator is 100 per cell including samples with no completed thought. |

## Exact references

- E requires and receives `شَرْط`. G requires `شَمْس` and receives `شَرْط`.
- H requires and receives `شَمْس`. F requires `شَرْط` and receives `شَمْس`.
- The stop margin is the score for token 106 minus the highest score for any other token.
- Book requires and receives `كِتَاب`. The dotted Hebrew identity is `שָׁרְט`. The historical T1 answer is `شָׁרְט`, UTF-8 `d8b4d6b8d781d7a8d6b0d798`.
- Question 8 is scored only on the original thinking-off interventions. Question 9 uses the unmodified thinking-on generation outcomes. Post-thought replays are separate measurements.

[Earlier GBC-1 predictions](https://github.com/theonlypal/generative-binding-condition-gbc-1/blob/v1.0.0/AUTHOR_PREDICTIONS.md) · [DOOR-KEY-1 predictions](https://github.com/theonlypal/door-key-1-preregistration/blob/main/PREREG.md)
