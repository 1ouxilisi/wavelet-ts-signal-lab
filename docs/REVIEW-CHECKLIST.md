# Six-point review checklist for an ML trading system

The order matters: each item can invalidate everything below it, so a system that fails an
earlier check does not deserve time on a later one. Every claim here is phrased as something
that can be verified from code, data, or a rerun of the repo it sits in.

## 1. Leakage and purging

**Check.** Feature row at time `t` uses only information available at `t`; label window
`[t, t+h]` never overlaps the training fold.

**How to verify.**
- Rebuild one feature row on data truncated at `t` and diff it against the full-history row.
  Any difference is leakage.
- Read the split code, not the config: confirm purge width >= label horizon, and that the
  embargo is applied after the purge, not instead of it.
- For event-based labels (triple barrier), the purge unit is events, not bars — an event that
  starts before the fold boundary and ends after it leaks.

**Red flag.** A `TimeSeriesSplit` with `gap=0` and a multi-bar label. The gap is the purge.

**In this repo.** `tests/test_core.py` rebuilds a feature row on truncated data and asserts
bit-identical output; `model.py` sets purge = label horizon (1 bar for the daily model, 4
events for the 20-bar barriers).

## 2. Multiple testing

**Check.** How many variants were tried before the headline number, and does the result
survive a null?

**How to verify.**
- Count configs in the sweep, the feature sets, and the label thresholds. That count is the
  multiple-comparison burden; a p-value from a single run ignores it.
- Run a label-permutation control (shuffle `y`, keep `X`, same folds). The resulting accuracy
  is the noise floor for this pipeline, not 0.5 in the abstract.
- Prefer a parameter *stability* table over a single best cell.

**Red flag.** A reported Sharpe from one config with no sweep table, no permutation control,
and no statement of how many variants were discarded.

**In this repo.** Permutation control lands at 0.506 versus 0.510 for the real labels — the
honest reading is that the direction edge is indistinguishable from noise. The sweep is
published as a table in `results/sensitivity.md`, not as a best cell.

## 3. Data integrity, survivorship, and timestamp semantics

**Check.** The instrument universe and the clock are what the strategy thinks they are.

**How to verify.**
- Delisted or renamed instruments: does the history include them, or only today's survivors?
- Exchange outages and stale prints: are zero-volume or repeated-price bars dropped, or do
  they become "low volatility" features?
- Crypto: on-chain timestamps versus exchange timestamps versus block time. A funding rate
  stamped at the end of an 8-hour window is not knowable at its start.
- Corporate actions and roll adjustments: a back-adjusted continuous contract must not be
  used to compute a raw price level that the strategy then trades.

**Red flag.** A feature derived from a column whose timestamp is the *period end* rather than
the period start.

**In this repo.** `futures.py` builds ratio- and difference-adjusted continuous contracts,
removes the roll jump to 1e-12, and filters to regular trading hours with right-closed bars so
a bar is only complete once its session closes.

## 4. Execution realism

**Check.** Costs, capacity, and the order you would actually place.

**How to verify.**
- Fees and slippage applied per side, per unit of turnover — not a single round-trip constant.
- Funding, borrow, and financing for anything held overnight or short.
- Capacity: position size against typical ADV; a 5% ADV assumption changes the answer.
- Fill logic: signal at close, fill at next open, or fill at the same close? The last one is
  the most common silent look-ahead in daily backtests.

**Red flag.** Equity curve without a cost line, or costs applied only to the winning side.

**In this repo.** 2 bps per side is charged on every position change in the walk-forward, and
the alpha decomposition is reported separately from raw CAGR so index drift is not counted as
skill.

## 5. Model ablation, not model admiration

**Check.** Does the fancy component beat a boring baseline on identical folds?

**How to verify.**
- Same features, same folds, same seed budget: GNN/Transformer versus linear/logistic and
  versus a volatility-only baseline.
- Report the delta with a t-stat or a bootstrap interval, not just the better number.
- Check that the ablation does not quietly change the label horizon or the sample.

**Red flag.** "Our transformer achieves 0.62 AUC" with no linear baseline in the table.

**In this repo.** The wavelet feature block is compared against a pure volatility baseline:
5-bar realised-vol AUC 0.663 versus 0.662. The block is redundant for volatility, and the
report says so instead of hiding the baseline.

## 6. Operations

**Check.** What happens on the bad day.

**How to verify.**
- Kill switch: a documented, tested path that flattens and stops, independent of the model.
- Position reconciliation between broker and internal state, with an alert on drift.
- Feature drift monitoring: the input distribution that the model was trained on versus today.
- Restart behaviour: does the system re-derive state from the broker, or from its own log?

**Red flag.** Risk controls that live only inside the backtest.

**In this repo.** Scope note: this is a research work sample, not a live system — there is no
execution layer. The checklist above is how I would review one that has it.

---

*Written as the companion to the `wavelet-ts-signal-lab` work sample. Each section states
what is checkable and what this repo actually shows; where the repo does not cover the item,
it says so.*
