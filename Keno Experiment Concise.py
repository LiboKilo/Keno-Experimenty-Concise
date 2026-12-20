#!/usr/bin/env python
# coding: utf-8

# # Maryland Lottery Keno: Risk vs. Reward Experiment
# 
# This notebook turns Maryland Lottery Keno math into plain numbers so you can see what you actually control—**spots picked, multiplier mode, ticket length, and budget split**—and what you don't (the house edge).
# 
# - **Bottom line upfront:** Keno is negative-EV overall. Changing your ticket structure manages **how fast your bankroll moves and how often you get small wins**, not your long-run edge.
# - **Verify live rules:** Double-check `PAYOUTS_1USD` and Bonus/Super Bonus multiplier weights against the current Maryland Lottery brochure before playing.

# In[2]:


import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def show(obj) -> None:
    """Display DataFrames nicely in Jupyter or print cleanly in plain Python."""
    try:
        display(obj)
    except NameError:
        print(obj.to_string())


def match_prob(spots: int, hits: int) -> float:
    """Exact hypergeometric probability of `hits` matches in `spots` picks (20 drawn from 80)."""
    return (math.comb(spots, hits) * math.comb(80 - spots, 20 - hits)) / math.comb(80, 20)


# Classic Keno $1 base prize table (verify against current MD Lottery brochure)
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

# Multiplier modes: weights MUST sum to 1.0 (no silent renormalization)
MODES = {
    "base": {"cost_mult": 1, "weights": {1: 1.0}},
    "bonus": {
        "cost_mult": 2,
        # Fixed from 1.3/2.3 -> 1.6/2.3 so total weight == 1.0
        "weights": {
            1: 1.6 / 2.3,
            3: (0.7 / 2.3) * 0.78,
            4: (0.7 / 2.3) * 0.17,
            5: (0.7 / 2.3) * 0.045,
            10: (0.7 / 2.3) * 0.005,
        },
    },
    "super_bonus": {
        "cost_mult": 3,
        "weights": {
            2: 0.42, 3: 0.14, 4: 0.25, 5: 0.135,
            6: 0.035, 10: 0.012, 12: 0.006, 20: 0.002,
        },
    },
}

# Validate mode weights immediately
for name, cfg in MODES.items():
    total_w = sum(cfg["weights"].values())
    if cfg["cost_mult"] <= 0 or abs(total_w - 1.0) > 1e-6 or any(k <= 0 or v < 0 for k, v in cfg["weights"].items()):
        raise ValueError(f"Invalid configuration in MODES['{name}']: sum={total_w:.6f}")


def build_mode_distributions(spots: int, mode: str):
    m = MODES[mode]
    table = PAYOUTS_1USD[spots]
    hit_vals = list(table.keys())
    probs = [match_prob(spots, h) for h in hit_vals]
    p_zero = 1.0 - sum(probs)
    outcomes_base = np.array([0.0] + [float(table[h]) for h in hit_vals], dtype=float)
    outcome_probs = np.array([p_zero] + probs, dtype=float)
    mult_vals = np.array(list(m["weights"].keys()), dtype=float)
    mult_probs = np.array(list(m["weights"].values()), dtype=float)
    return m["cost_mult"], outcomes_base, outcome_probs, mult_vals, mult_probs


def summarize_keno(spots: int, games: int, wager_per_game: float = 1.0, mode: str = "base", pktg: bool = False) -> dict:
    scale = 0.25 if pktg else 1.0
    cost_mult, outcomes_base, outcome_probs, mult_vals, mult_probs = build_mode_distributions(spots, mode)
    cost_per_game = wager_per_game * scale * cost_mult
    total_cost = cost_per_game * games
    p_win_draw = 1.0 - float(outcome_probs[0])
    ev_draw = float(np.sum(outcome_probs * outcomes_base)) * scale * wager_per_game * float(np.sum(mult_vals * mult_probs))
    ev_ticket = ev_draw * games
    return {
        "mode": mode, "spots": spots, "games": games, "ticket_cost": round(total_cost, 2),
        "p_win_draw": p_win_draw, "odds_1_in_draw": round(1.0 / p_win_draw, 2),
        "p_any_win_%": round((1.0 - (1.0 - p_win_draw) ** games) * 100, 1),
        "rtp_%": round((ev_ticket / total_cost) * 100.0, 2),
        "ev_net_$": round(ev_ticket - total_cost, 2),
    }


df_base = pd.DataFrame([summarize_keno(s, 20, 1.0, mode) for mode in MODES for s in range(1, 11)])
best_hit = df_base.sort_values("p_win_draw", ascending=False).groupby("mode", as_index=False).first()
print("1. Best Hit-Rate Spot per Mode (20-Game Ticket, $1 Base):")
show(best_hit[["mode", "spots", "ticket_cost", "odds_1_in_draw", "p_any_win_%", "rtp_%", "ev_net_$"]])

print("\n2. 4-Spot Base: More Games Raise 'Any Win %', NOT Return-to-Player:")
show(pd.DataFrame([summarize_keno(4, g, 1.0, "base") for g in [1, 5, 10, 20, 50, 100]])[["games", "ticket_cost", "p_any_win_%", "rtp_%", "ev_net_$"]])


# In[3]:


def analyze_budget_session(budget=250.0, spots=4, games_range=range(1, 11), mode="base", n_sims=50000, seed=42):
    cost_mult, outcomes_base, outcome_probs, mult_vals, mult_probs = build_mode_distributions(spots, mode)
    ev_base_draw = float(np.sum(outcome_probs * outcomes_base))
    ev_mult = float(np.sum(mult_vals * mult_probs))
    p_win_draw = 1.0 - float(outcome_probs[0])

    rows = []
    for idx, g in enumerate(games_range):
        rng = np.random.default_rng(seed + idx)
        cost_per_game = budget / g
        base_wager = cost_per_game / cost_mult
        ev_total = ev_base_draw * base_wager * ev_mult * g

        gross = (
            rng.choice(outcomes_base, size=(n_sims, g), p=outcome_probs)
            * base_wager
            * rng.choice(mult_vals, size=(n_sims, g), p=mult_probs)
        ).sum(axis=1)

        rows.append({
            "mode": mode, "games": g, "cost/game": round(cost_per_game, 2),
            "p_any_win_%": round((1.0 - (1.0 - p_win_draw) ** g) * 100, 1),
            "p_total_loss_%": round((gross == 0).mean() * 100, 1),
            "p_profit_%": round((gross > budget).mean() * 100, 1),
            "ev_end_$": round(ev_total, 2),
            "ev_net_$": round(ev_total - budget, 2),
        })
    return pd.DataFrame(rows)


budget_df = pd.concat([analyze_budget_session(250.0, 4, range(1, 11), m) for m in MODES], ignore_index=True)
print("4-Spot $250 Split Summary Across 1–10 Games (Grouped by Mode):")
show(budget_df.groupby("mode")[["p_any_win_%", "p_total_loss_%", "p_profit_%", "ev_net_$"]].agg(["mean", "min", "max"]).round(1))

sub = budget_df[budget_df["mode"] == "base"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(sub["games"], sub["p_any_win_%"], marker="o", label="Any Win %")
axes[0].plot(sub["games"], sub["p_total_loss_%"], marker="s", label="Total Loss % ($0)")
axes[0].plot(sub["games"], sub["p_profit_%"], marker="^", label="Net Profit % (>$250)")
axes[0].set(title="4-Spot Base ($250): Odds vs. Games", xlabel="Games per Ticket", ylabel="Probability (%)")
axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].bar(sub["games"], sub["ev_net_$"])
axes[1].axhline(0, linestyle="--", linewidth=1)
axes[1].set(title="Expected Net P/L (Flat Regardless of Split)", xlabel="Games per Ticket", ylabel="EV Net ($)")
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.show()


# In[4]:


STRATEGIES = {
    "A_Steadiest": {"spots": 4,  "mode": "base"},         # Highest hit frequency (~58% RTP)
    "B_Safest":    {"spots": 1,  "mode": "base"},         # Capped swings, lower RTP (~50% RTP)
    "C_Fastest":   {"spots": 6,  "mode": "super_bonus"},  # Faster multiplier spikes
    "D_Reckless":  {"spots": 10, "mode": "super_bonus"},  # Extreme tail upside
}


def simulate_strategy(budget=250.0, games=10, spots=4, mode="base", n_sims=50000, seed=42) -> dict:
    cost_mult, outcomes_base, outcome_probs, mult_vals, mult_probs = build_mode_distributions(spots, mode)
    rng = np.random.default_rng(seed)
    cost_per_game = budget / games
    base_wager = cost_per_game / cost_mult

    payouts = (
        rng.choice(outcomes_base, size=(n_sims, games), p=outcome_probs)
        * base_wager
        * rng.choice(mult_vals, size=(n_sims, games), p=mult_probs)
    )
    cum = np.cumsum(payouts, axis=1)
    total = cum[:, -1]
    hit_be = cum >= budget
    ever_be = hit_be.any(axis=1)
    avg_be = float(np.argmax(hit_be[ever_be], axis=1).mean() + 1) if ever_be.any() else np.nan

    return {
        "games": games, "cost/game": round(cost_per_game, 2),
        "p_breakeven_%": round((total >= budget).mean() * 100, 1),
        "p_double_%": round((total >= 2 * budget).mean() * 100, 1),
        "p_triple_%": round((total >= 3 * budget).mean() * 100, 1),
        "p_total_loss_%": round((total == 0).mean() * 100, 1),
        "exp_losing_games": round((payouts == 0).sum(axis=1).mean(), 1),
        "avg_games_to_BE": round(avg_be, 1) if not np.isnan(avg_be) else None,
        "ev_end_$": round(total.mean(), 2),
    }


df_strat = pd.DataFrame([
    {**simulate_strategy(250.0, g, cfg["spots"], cfg["mode"], seed=42 + g_idx * 100 + s_idx), "strategy": name}
    for g_idx, g in enumerate([5, 10, 15, 20])
    for s_idx, (name, cfg) in enumerate(STRATEGIES.items())
])

cols = ["games", "strategy", "cost/game", "p_breakeven_%", "p_double_%", "p_triple_%", "p_total_loss_%", "exp_losing_games", "avg_games_to_BE", "ev_end_$"]
print("Full Strategy Table (50,000 Monte Carlo Runs per Row):")
show(df_strat[cols])

print("\nGrouped Summary by Strategy (Across 5, 10, 15, 20 Games):")
show(df_strat.groupby("strategy")[["p_breakeven_%", "p_double_%", "p_triple_%", "p_total_loss_%", "ev_end_$"]].agg(["mean", "median", "min", "max"]).round(1))
print(f"\nOverall EV Across All 16 Scenarios — Mean: ${df_strat['ev_end_$'].mean():.2f} | Median: ${df_strat['ev_end_$'].median():.2f} | Range: ${df_strat['ev_end_$'].min():.2f}–${df_strat['ev_end_$'].max():.2f}")


# ## Plain-English Summary ($250 Budget, 5–20 Games)
# 
# - **Expected ending balance:** Always below $250 on average—roughly **$125** on *Safest* (`1-spot base`), **$145–$148** on *Steadiest* (`4-spot base`), and higher-variance averages on *Fastest* (`6-spot super_bonus`) and *Reckless* (`10-spot super_bonus`).
# - **Breaking even ($250+):** Typically happens **~1 in 5 to 1 in 12** times on *Steadiest* and *Reckless*, dropping to **1–2%** on *Safest* at 15–20 games.
# - **Doubling ($500+) / Tripling ($750+):** Rare across the board—single-digit odds on *Steadiest*, *Fastest*, and *Reckless*, and effectively **0%** on *Safest* at 10+ games.
# - **Wiping out ($0 back):** High on short tickets (5 games), falling sharply as you spread the same $250 across 15–20 games.
# - **How to read losing streaks:** Expect **~75%** of draws to pay `$0` on *Steadiest/Safest* and **~85–90%** on *Fastest/Reckless*. Cold streaks are normal math—not a sign a win is "due."
# - **Real upward trend test:** Only consider a session ahead of the curve if **both** your `$0` draw count is below `exp_losing_games` **and** you cross `$250` earlier than `avg_games_to_BE`.
# 
# | Style | Setup | Best For | Main Catch |
# | :--- | :--- | :--- | :--- |
# | **A. Steadiest** | `4-spot base` | Most balanced recovery odds | Still negative EV per ticket |
# | **B. Safest** | `1-spot base` | Smallest per-draw swings | Lowest RTP (~50%) & almost no double/triple upside |
# | **C. Fastest** | `6-spot super_bonus` | Quick multiplier spikes | High `$0` wipeout risk on short tickets |
# | **D. Reckless** | `10-spot super_bonus` | Biggest jackpot/tail upside | Most losing draws & highest short-ticket wipeout risk |
