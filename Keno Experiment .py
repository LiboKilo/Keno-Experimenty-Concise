#!/usr/bin/env python
# coding: utf-8

# # This experiment is intended to simply the the variables needed to measure the risk to reward  for play keno maryland lottery. obviously gambling is uncontrollable and unpredictable but in controlling the factors one can control,  i intend to show the outcomes give various imput factors to simplify risk and encourage startegy through its comprehension.

# In[2]:


import math
import pandas as pd

# 1. Exact hypergeometric match probability: 20 drawn from 80
def match_prob(spots: int, hits: int) -> float:
    return (math.comb(spots, hits) * math.comb(80 - spots, 20 - hits)) / math.comb(80, 20)

# 2. Classic Keno $1 base prize table (verify against current MD Lottery brochure)
PAYOUTS_1USD = {
    10: {0: 4, 5: 2, 6: 10, 7: 50, 8: 400, 9: 4000, 10: 100000},
    9:  {0: 2, 5: 5, 6: 20, 7: 100, 8: 2500, 9: 25000},
    8:  {4: 2, 5: 10, 6: 50, 7: 500, 8: 10000},
    7:  {3: 1, 4: 3, 5: 15, 6: 100, 7: 2500},
    6:  {3: 1, 4: 5, 5: 50, 6: 1000},
    5:  {3: 2, 4: 15, 5: 300},
    4:  {2: 1, 3: 5, 4: 50},
    3:  {2: 2, 3: 25},
    2:  {2: 10},
    1:  {1: 2},
}

# 3. Multiplier distributions (cost multipliers: Base=1x, Bonus=2x, Super Bonus=3x)
MODES = {
    "base": {"cost_mult": 1, "weights": {1: 1.0}},
    "bonus": {
        "cost_mult": 2,
        "weights": {1: 1.3/2.3, 3: 0.7/2.3 * 0.78, 4: 0.7/2.3 * 0.17, 5: 0.7/2.3 * 0.045, 10: 0.7/2.3 * 0.005},
    },
    "super_bonus": {
        "cost_mult": 3,
        "weights": {2: 0.42, 3: 0.14, 4: 0.25, 5: 0.135, 6: 0.035, 10: 0.012, 12: 0.006, 20: 0.002},
    },
}

def summarize_keno(spots: int, games: int, wager_per_game: float = 1.0, mode: str = "base", pktg: bool = False) -> dict:
    scale = 0.25 if pktg else 1.0
    m = MODES[mode]
    cost_per_game = wager_per_game * scale * m["cost_mult"]
    total_cost = cost_per_game * games

    table = PAYOUTS_1USD[spots]
    p_win_draw = sum(match_prob(spots, h) for h in table)
    ev_mult = sum(mult * w for mult, w in m["weights"].items())
    ev_prize_draw = sum(match_prob(spots, h) * prize * scale * wager_per_game for h, prize in table.items()) * ev_mult

    p_any_win_ticket = 1 - (1 - p_win_draw) ** games
    ev_ticket = ev_prize_draw * games

    return {
        "spots": spots,
        "mode": mode,
        "games": games,
        "ticket_cost": round(total_cost, 2),
        "p_win_draw": p_win_draw,
        "odds_1_in_draw": (1 / p_win_draw) if p_win_draw else float("inf"),
        "p_any_win_ticket": p_any_win_ticket,
        "rtp_pct": (ev_ticket / total_cost) * 100,
        "ev_net_ticket": ev_ticket - total_cost,
    }

# Compare all spot counts for a 20-game ticket at $1/game across modes
rows = [
    summarize_keno(spots=s, games=20, wager_per_game=1.0, mode=mode)
    for mode in MODES
    for s in range(1, 11)
]
df = pd.DataFrame(rows)

# Best hit-rate spots per mode & ticket-level win probability vs games
best_hit_rate = df.sort_values("p_win_draw", ascending=False).groupby("mode").first().reset_index()
print(best_hit_rate[["mode", "spots", "ticket_cost", "odds_1_in_draw", "p_any_win_ticket", "rtp_pct", "ev_net_ticket"]].to_string(index=False))

games_sweep = pd.DataFrame([summarize_keno(spots=4, games=g, wager_per_game=1.0, mode="base") for g in [1, 5, 10, 20, 50, 100]])
print("\n4-Spot Base ticket win probability by game count:")
print(games_sweep[["games", "ticket_cost", "p_any_win_ticket", "rtp_pct", "ev_net_ticket"]].to_string(index=False))


# How to Read the Output
# 
#     Hit frequency vs. payout: Lower spot counts (especially 4-spot) generally give the highest chance of some paying outcome per draw, whereas higher spots shift probability into rarer upper tiers (and 9–10 spot also keep a small 0-match consolation).
# 
#     Games per ticket: Raising games pushes p_any_win_ticket toward 100%, not rtp_pct—expected loss scales linearly with total spend.
# 
#     Bonus / Super Bonus trade-off: Bonus doubles the wager and Super Bonus triples it (with a guaranteed multiplier on wins), so compare rtp_pct and ev_net_ticket rather than assuming a bigger wheel improves the math.

# Next we create a scenario where we have 250 bucks to wager over an unspeciied number of games with the goal of making as much as possible with A) th least effort aka the steadiest, B)the least risk aka the safest, C)the fastest aka the fewest games played, and D) the most reckless. The goal is to break even, double initial risk capitol, triple initial risk capitol, and also interpret acceptable an expected losing games to determine upward trend. The scenarion below follows 1 to 10 games. To execute this we rely on a monte carlo distribution.

# In[4]:


import numpy as np
import pandas as pd

def analyze_budget_session(
    budget: float = 250.0,
    spots: int = 4,
    games_range: range = range(1, 11),
    mode: str = "base",
    n_sims: int = 20000,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    m = MODES[mode]
    table = PAYOUTS_1USD[spots]

    # Exact outcome distribution for a $1 base ticket (0 = no prize)
    hit_vals = list(table.keys())
    probs = [match_prob(spots, h) for h in hit_vals]
    p_zero = 1.0 - sum(probs)

    outcomes_base = np.array([0.0] + [float(table[h]) for h in hit_vals])
    outcome_probs = np.array([p_zero] + probs)

    mult_vals = np.array(list(m["weights"].keys()), dtype=float)
    mult_probs = np.array(list(m["weights"].values()), dtype=float)
    mult_probs = mult_probs / mult_probs.sum()  # ensure exact sum = 1.0

    rows = []
    for g in games_range:
        # Total budget spent across g games, adjusted for mode cost multiplier
        total_cost_per_game = budget / g
        base_wager_per_game = total_cost_per_game / m["cost_mult"]

        # Exact math
        p_win_draw = 1.0 - p_zero
        p_any_win = 1.0 - (1.0 - p_win_draw) ** g
        ev_mult = float(np.sum(mult_vals * mult_probs))
        ev_return_draw = float(np.sum(outcome_probs * outcomes_base)) * base_wager_per_game * ev_mult
        ev_total_return = ev_return_draw * g
        ev_net = ev_total_return - budget

        # Monte Carlo simulation for Profit / Total Loss odds
        base_draws = rng.choice(outcomes_base, size=(n_sims, g), p=outcome_probs)
        mult_draws = rng.choice(mult_vals, size=(n_sims, g), p=mult_probs)
        gross_returns = (base_draws * base_wager_per_game * mult_draws).sum(axis=1)
        net_profits = gross_returns - budget

        rows.append({
            "mode": mode,
            "spots": spots,
            "games": g,
            "cost_per_game": round(total_cost_per_game, 2),
            "base_wager": round(base_wager_per_game, 2),
            "p_any_win_%": round(p_any_win * 100, 1),
            "p_total_loss_%": round((gross_returns == 0).mean() * 100, 1),
            "p_profit_%": round((net_profits > 0).mean() * 100, 1),
            "ev_end_bankroll": round(ev_total_return, 2),
            "ev_net_profit_loss": round(ev_net, 2),
        })

    return pd.DataFrame(rows)

# Run for $250 budget, 1 to 10 games (4-spot default; swap spots=1..10 or mode='bonus'/'super_bonus')
budget_df = pd.concat([
    analyze_budget_session(budget=250.0, spots=4, mode="base"),
    analyze_budget_session(budget=250.0, spots=4, mode="bonus"),
    analyze_budget_session(budget=250.0, spots=4, mode="super_bonus"),
], ignore_index=True)

print(budget_df.to_string(index=False))


# In[5]:


import matplotlib.pyplot as plt

# 1. Summary statistics across game counts (and grouped by mode)
metrics = ["p_any_win_%", "p_total_loss_%", "p_profit_%", "ev_net_profit_loss"]
summary_stats = budget_df.groupby("mode")[metrics].agg(["mean", "median", "min", "max", "std"]).round(2)
display(summary_stats)

# 2. Quick visual explanation for one mode (e.g., base)
sub = budget_df[budget_df["mode"] == "base"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

axes[0].plot(sub["games"], sub["p_any_win_%"], marker="o", label="Any Win %")
axes[0].plot(sub["games"], sub["p_total_loss_%"], marker="s", label="Total Loss %")
axes[0].plot(sub["games"], sub["p_profit_%"], marker="^", label="Net Profit %")
axes[0].set_title("4-Spot Base ($250): Outcome Odds vs. Games")
axes[0].set_xlabel("Games per Ticket")
axes[0].set_ylabel("Probability (%)")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].bar(sub["games"], sub["ev_net_profit_loss"])
axes[1].axhline(0, linestyle="--", linewidth=1)
axes[1].set_title("Expected Net P/L (Flat Regardless of Split)")
axes[1].set_xlabel("Games per Ticket")
axes[1].set_ylabel("EV Net ($)")
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.show()


# # Now :
# 
# Here is the standalone Jupyter-ready Monte Carlo code modeling your four Keno profiles across 5, 10, 15, and 20 games with a $250 total budget (evenly split per game). It tracks:
# 
#     Break-even (>= $250), Double (>= $500), and Triple (>= $750) probabilities
# 
#     Total-loss risk ($0 returned)
# 
#     Expected losing games (draws returning $0) to benchmark normal variance vs. an upward trend
# 
#     Average games to break even (first-passage speed among runs that reach $250)

# In[6]:


import numpy as np
import pandas as pd

# Map your 4 described methods to Keno spot/mode profiles
STRATEGIES = {
    "A_Steadiest": {"spots": 4,  "mode": "base"},         # Highest hit frequency
    "B_Safest":    {"spots": 1,  "mode": "base"},         # Lowest variance / capped swings
    "C_Fastest":   {"spots": 6,  "mode": "super_bonus"},  # Faster multiplier spikes
    "D_Reckless":  {"spots": 10, "mode": "super_bonus"},  # Extreme tail upside
}

def simulate_strategy(budget=250.0, games=10, spots=4, mode="base", n_sims=20000, seed=42):
    rng = np.random.default_rng(seed)
    m = MODES[mode]
    table = PAYOUTS_1USD[spots]

    hit_vals = list(table.keys())
    probs = [match_prob(spots, h) for h in hit_vals]
    p_zero = 1.0 - sum(probs)

    outcomes_base = np.array([0.0] + [float(table[h]) for h in hit_vals])
    outcome_probs = np.array([p_zero] + probs)

    mult_vals = np.array(list(m["weights"].keys()), dtype=float)
    mult_probs = np.array(list(m["weights"].values()), dtype=float)
    mult_probs = mult_probs / mult_probs.sum()

    cost_per_game = budget / games
    base_wager = cost_per_game / m["cost_mult"]

    # Monte Carlo draw matrix: (n_sims, games)
    base_draws = rng.choice(outcomes_base, size=(n_sims, games), p=outcome_probs)
    mult_draws = rng.choice(mult_vals, size=(n_sims, games), p=mult_probs)
    payouts = base_draws * base_wager * mult_draws
    cum_returns = np.cumsum(payouts, axis=1)
    total_returns = cum_returns[:, -1]

    # First-passage speed to break even (among runs that ever reach >= budget)
    hit_be = cum_returns >= budget
    ever_hit_be = hit_be.any(axis=1)
    avg_games_to_be = (
        np.argmax(hit_be[ever_hit_be], axis=1).mean() + 1 if ever_hit_be.any() else np.nan
    )

    return {
        "games": games,
        "cost/game": round(cost_per_game, 2),
        "p_breakeven_%": round((total_returns >= budget).mean() * 100, 1),
        "p_double_%": round((total_returns >= 2 * budget).mean() * 100, 1),
        "p_triple_%": round((total_returns >= 3 * budget).mean() * 100, 1),
        "p_total_loss_%": round((total_returns == 0).mean() * 100, 1),
        "exp_losing_games": round((payouts == 0).sum(axis=1).mean(), 1),
        "avg_games_to_BE": round(avg_games_to_be, 1) if not np.isnan(avg_games_to_be) else None,
        "ev_end_$": round(total_returns.mean(), 2),
    }

rows = []
for g in [5, 10, 15, 20]:
    for name, cfg in STRATEGIES.items():
        res = simulate_strategy(budget=250.0, games=g, spots=cfg["spots"], mode=cfg["mode"])
        res["strategy"] = name
        rows.append(res)

df_strat = pd.DataFrame(rows)
cols = [
    "games", "strategy", "cost/game", "p_breakeven_%", "p_double_%",
    "p_triple_%", "p_total_loss_%", "exp_losing_games", "avg_games_to_BE", "ev_end_$"
]
print(df_strat[cols].to_string(index=False))


# # Here is the plain-English summary of the $250 Keno Monte Carlo results (5, 10, 15, and 20 games), built for someone who doesn't want to read raw probability matrices.
# The Bottom Line (Summary Stats Across All 4 Ticket Lengths)
# 
#     Expected finish: No matter how you split the $250, the average ending balance stays negative—roughly $125 on Safest, $145–$148 on Steadiest, $147–$162 on Fastest, and $151–$163 on Reckless.
# 
#     Breaking even ($250+): Typically happens about 1 in 5 to 1 in 12 times on Steadiest and Reckless, and much less often on Safest (as low as 1–2% on 15–20 games).
# 
#     Doubling ($500+) / Tripling ($750+): Rare across the board—usually ~3–6% to double on Steadiest, Fastest, and Reckless, and 0% on Safest at 10+ games.
# 
#     Wiping out ($0): High on short tickets (23–56% at 5 games), dropping sharply on longer tickets (<1–10% at 20 games).
# 
#     Normal losing games: Plan on ~75% of games paying $0 for Steadiest/Safest and ~85–90% for Fastest/Reckless.

# In[9]:


import numpy as np

# 1. Overall summary of df_strat
display(df_strat.describe().round(2))

# 2. Grouped summary by strategy
metrics = ["p_breakeven_%", "p_double_%", "p_triple_%", "p_total_loss_%", "ev_end_$"]
summary = df_strat.groupby("strategy")[metrics].agg(["mean", "median", "min", "max"]).round(1)
display(summary)

# 3. Break-even distribution by strategy
display(df_strat.groupby("strategy")["p_breakeven_%"].describe().round(1))

# 4. Expected ending bankroll (EV) summary from df_strat (replaces raw total_returns)
ev_col = df_strat["ev_end_$"]
print(
    f"EV Mean: ${ev_col.mean():.2f} | "
    f"Median: ${ev_col.median():.2f} | "
    f"Min–Max: ${ev_col.min():.2f}–${ev_col.max():.2f}"
)


# ### How to Read `df_strat` Summary Stats
# * **`count = 16` (top table):** Total **scenarios** (4 strategies × 4 ticket lengths: 5, 10, 15, and 20 games)—not 16 simulations. Each row used 20,000 Monte Carlo runs.
# * **`count = 4` (by strategy):** One row per ticket length (5, 10, 15, 20 games), so averages and medians summarize *across ticket lengths*, not individual bets.
# * **Column shift:** In the printed multi-index header, `min`/`max` appear slightly shifted under the next label—read each block strictly left-to-right (`mean`, `median`, `min`, `max`).
# * **EV line:** `$145.87` mean (`$147.56` median; `$124.82–$163.25` range) summarizes the **16 scenario averages**, not the dollar spread of individual tickets.
# 
# ---
# 
# ### Plain-English Summary ($250 Budget, 5–20 Games)
# * **Expected return:** On average you finish well below $250—roughly **$125 back** (-$125 net) on *Safest*, **$145–$148** on *Steadiest*, **$147–$162** on *Fastest*, and **$151–$163** on *Reckless*.
# * **Break even ($250+):** Roughly **1 in 5 to 1 in 12** tickets on *Steadiest* and *Reckless*, dropping to **1–2%** on *Safest* at 15–20 games.
# * **Double ($500+) / Triple ($750+):** Rare overall (**~3–6%** to double on *Steadiest*, *Fastest*, and *Reckless*; **0%** on *Safest* at 10+ games).
# * **Wipeout ($0 back):** High on short tickets (**23–56%** at 5 games), falling sharply on longer tickets (**<1–10%** at 20 games).
# * **Normal losing draws:** Expect **~75%** of draws to pay `$0` on *Steadiest*/*Safest*, and **~85–90%** on *Fastest*/*Reckless*.
# 
# ### Which Style Fits What Goal?
# | Style | Best For | Typical Catch | Best Ticket Length |
# | :--- | :--- | :--- | :--- |
# | **A. Steadiest** (`4-spot base`) | Most balanced chance to recover *something* | Averages **-$102 to -$105** net | **5 games** (~21% break-even) or **20 games** (~0% wipeout) |
# | **B. Safest** (`1-spot base`) | Avoiding big swings | Near **0% chance** to double/triple at 10+ games | **5–10 games** |
# | **C. Fastest** (`6-spot super`) | Faster multiplier spikes | **42%** wipeout at 5 games | **10–15 games** |
# | **D. Reckless** (`10-spot super`) | Highest tail upside | Highest `$0` wipeout risk | **5 games** (upside) or **15–20** (less wipeout) |
# 
# ### Spotting a Real Upward Trend vs. Noise
# * **Cold streaks are normal:** Losing 4 of 5 draws (or 11 of 15) is baseline math, not a sign a win is "due."
# * **Look for both signals:** Fewer `$0` draws than the table average **and** crossing `$250` earlier than the average break-even game (e.g., by game 3 on a 5-game ticket).

# In[ ]:




