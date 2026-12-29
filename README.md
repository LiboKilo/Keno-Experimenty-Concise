# Maryland Keno | Probability & Risk Analysis

**Michael Stephen Costa · Independent analytics portfolio**  
*Applied probability · Statistical simulation · Risk literacy*

## Purpose

This research began with an observation of regular Keno participation in Maryland convenience stores. The objective was to make the game's mathematical risks accessible to nontechnical audiences and to distinguish random outcomes from investment returns. The experiment was expanded into a broader [casino risk assessment](https://github.com/LiboKilo/Roulette-Experiment/blob/main/CASINO-RISK-ASSESSMENT.md) with assistance from Google Gemini.

## Core analytical insights

- **Hit frequency is not profitability.** A prize can be smaller than or equal to the amount originally committed. Expected value depends on the entire payout distribution and the cost of participation.
- **Rare outcomes dominate the upper tail.** Average returns can obscure the fact that most individual sessions may not resemble the average.
- **Independent draws cannot be forecast from previous draws.** A historical streak, number frequency or apparent pattern does not make a number due in a fair random drawing.
- **Bonus multipliers must be evaluated against their extra cost.** Their advertised maximum is not their expected value.
- **Exposure matters.** Total spending and payout terms determine expected loss. Limiting the amount at risk constrains possible losses; no wagering is the zero-loss benchmark.

## Analytical benchmark

Under a fair draw of 20 distinct numbers from 80, the probability that all k selected numbers are drawn is C(20,k) / C(80,k). These are exact probabilities of matching every selected number, **not** the chances of receiving any prize.

| Selected numbers | Probability of matching all | Approximate odds |
|---|---:|---:|
| 1 | 25.0000% | 1 in 4 |
| 4 | 0.3063% | 1 in 326.4 |
| 5 | 0.06449% | 1 in 1,550.6 |
| 10 | 0.00001122% | 1 in 8,911,711.2 |

A complete expected-return calculation must incorporate all possible match counts, the applicable paytable, and any optional multiplier fees. The broader exploratory model uses a 28% assumed edge for its 4–5 spot proxy; this is an input, not a universal Maryland Keno rate or verified paytable result.

## Related work

- [Roulette risk analysis](https://github.com/LiboKilo/Roulette-Experiment)
- [Cross-game study and methodological limitations](https://github.com/LiboKilo/Roulette-Experiment/blob/main/CASINO-RISK-ASSESSMENT.md)
- [Gemini-assisted exploratory research](https://share.gemini.google/R7NdX4BqOX9D)

The project is designed to communicate statistical uncertainty and financial exposure, not to encourage gambling or present a guaranteed method of earning money.
