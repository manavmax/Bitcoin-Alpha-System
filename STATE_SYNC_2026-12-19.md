# STATE SYNC — 2026-12-19 (read-only)

Scope: read-only state-sync across v1 (`~/Developer/Bitcoin-Alpha-System`) and v3
(`~/Developer/Bitcoin-Alpha-System-v2/btc-alpha-v3`). Nothing fixed, retrained,
committed, or changed except this file and one Session Log entry. Everything below
was re-derived today from commands/files; anything I could not verify says "unverified".
Analysis scripts: `/tmp/kilo/*.py` (throwaway, not committed).

---

## Plain-language summary (for the owner)

- Both systems kept working every single day since Nov 13. Data was fetched and a
  decision was recorded daily, now automatically via launchd (v3). No missing days.
- The champion lost badly: BTC fell ~40% (≈74k on Nov 11 → ≈45k mid-Dec) and the
  long-only paper book is down **37% since July (live Sharpe −2.79)**. The monitor
  is in ALERT (rolling-90d Sharpe −4.67). December alone: −23%.
- The pinned **Dec 4 champion review never happened** — no record of it anywhere.
- Every Nov 13 data-integrity finding is still unfixed: labels still use future data,
  the live record still cannot be exactly regenerated (4 of the last 60 recorded
  decisions disagree with today's rebuild), the monitor's "live drawdown" is still
  mislabeled, and the gate number everyone quotes is still built from a report
  frozen on Sep 4.
- v2evolved's formal rejection is still not written down, although it fails its own
  pre-registered criteria (its window Sharpe is −1.12 and one week is 63% of P&L).
- v1 wakes up: after 30 straight NO_TRADE days in November it now issues LONGs and
  SHORTs again (last 30 days: 9 LONG / 3 SHORT / 18 NO_TRADE). Model 7 is still out
  of the pipeline, the FRED key is still committed in source (in a broken form), and
  the README still omits the audit verdict.
- No new models, research, or data sources were started in either repo since Nov 13.

---

## STEP 0 — Which repo is this?

Working directory = **version 1**: `/Users/manavsharma/Developer/Bitcoin-Alpha-System`

| item | v1 (this repo) | v3 |
|---|---|---|
| path | `~/Developer/Bitcoin-Alpha-System` | `~/Developer/Bitcoin-Alpha-System-v2/btc-alpha-v3` (own `.git`, nested inside the `Bitcoin-Alpha-System-v2` wrapper repo) |
| branch | `main` | `Daily-Updates` |
| HEAD | `81112fd` 2026-12-19 13:25:41 +0530 "Daily Updates" | `854982c` 2026-12-19 13:32:11 +0530 "Daily Updates" |
| uncommitted | clean (0 modified, 0 untracked) | 8 modified tracked files — today's daily data (`data/canonical/btcusdt_1d.parquet`, `data/features/*`, `data/paper/monitor_report.json`, `reports/tearsheet_2026-12.md`) |
| stashes | none | none |
| remotes | `origin https://github.com/manavmax/Bitcoin-Alpha-System.git` | `origin git@github.com:manavmax/Bitcoin-Alpha-System-v3.git` |
| other branches | only `main`/`origin/main` | local `main` (stale 2026-07-20), `main2` (2026-07-16), `main3` (2026-08-28), `validation/trial-budget-and-negative-results` (2026-09-28); remote HEAD → `main3`; daily PRs merge `Daily-Updates`→`main3` (latest PR #64, `7107209`, 2026-12-19) |

Disk: 46 GiB free of 228 GiB (`df -h`, 2026-12-19).

Note: the **outer wrapper repo** `Bitcoin-Alpha-System-v2` (branch `Daily-Updates`, same HEAD as
inner for daily commits) tracks `btc-alpha-v3/*` files **and a root `.env` with real keys**
(see STEP 8 #9). Remote-visibility of these private repos: unverified.

## STEP 1 — Timeline since 2026-11-13

**v1**: 19 commits (`e4d4811` Nov 15 → `81112fd` Dec 19), all titled "Daily Updates".
Commit-gap days: Nov 13/14 (none), Nov 17-18, Nov 21-24, Nov 26-27, Nov 29-Dec 6 —
the pipeline kept running through the gaps (signal store has every day; STEP 2).

**v3**: 28 commits incl. merges (`089403a`/`0fe1d60` Nov 13/15 → `7107209` PR #64 Dec 19).
Commit gap **Nov 16 → Dec 6** while daily runs continued (ledger + raw files prove it).
Theme: **100% daily data accrual.** No code or governance commits since Nov 13:
last commits touching `validation/` = `820227f` Sep 12, `tests/` = `626b5d5` Sep 26,
`models/`+`monitoring/` = `e3e63ae` Sep 5, `ops/` = `43e43ba` Oct 30 (inner repo paths).

**Vault session-log entries after "Session 21"** (2026-11-12): exactly one —
"Session — 2026-11-15 — backfill of the Nov 12–14 gap + launchd jobs restored"
(`AlphaBit Brain/60 Session Log.md:621-655`). Nothing after Nov 15.

**New branches/tags/stashes/experiments**: none. **New or changed governance documents**: none —
`FORWARD_BOOK_PREREGISTRATION.md` mtime Sep 4 15:17, `TRIAL_BUDGET_POLICY.md` Sep 4 15:18,
`50 Decisions Log.md` last edited Sep 5, all vault notes except the Session Log stale since Sep 5
(file mtimes listed in STEP 3). `N_TRIALS` **40**, unchanged (`backtest/run.py:40`).

## STEP 2 — Daily collection continuity, 2026-11-13 → 2026-12-19

**v3 — data collected every calendar day.** Evidence: one raw kline zip per day
(`data/raw/binance/klines_1d/BTCUSDT-1d-2026-11-12.zip` … `-2026-12-18.zip`; mtimes show
6 batching days: Nov 20-24 fetched Nov 25 11:10, Nov 26-27 on Nov 28, Nov 29-30 on Dec 1,
Dec 1-2 on Dec 3, Dec 3-5 on Dec 6 — multi-day catch-ups, no missed days).

**v3 — ledger/signal row written every business day.** `data/paper/ledger.csv` (2,970 rows;
2,803 backfill + **167 live**) has exactly one live row per day 11-13 → 12-18 (36 rows), zero
missing business days. recorded_at lag: 34/36 within 3 days; worst = Nov 20 recorded Nov 25
(**100.2 h**); from Dec 6 onward every row recorded next morning 07:40–08:45 UTC. Last
successful run: **today** — ledger row for 12-18 recorded 2026-12-19T07:58:12Z; commits
13:25/13:32 IST.

**Who runs it**: `launchctl list` shows `com.btcalpha.daily` and `com.btcalpha.monitor`
**loaded** (last exit 2 = the monitor's designed ALERT exit; daily job's own run succeeded —
`~/Library/Logs/btcalpha_daily.log` shows a full pipeline run today ending in the ALERT JSON).
Plist = single 09:15 IST slot with catch-up-on-wake (`StartCalendarInterval` 9:15, `RunAtLoad false`),
runs `caffeinate -is .venv-daily/bin/python3.11 run_daily.py`. `run_daily.py` contains **no git
step** — the "Daily Updates" commits (13:15–13:50 IST, both repos within minutes of each other)
are a separate manual/agent habit: **who commits is unverified**, and the habit lapsed Nov 16–Dec 6
while runs continued. Python env: `/Users/manavsharma/Developer/Bitcoin-Alpha-System-v2/.venv-daily`
(python3.11). Dashboard job **disabled** (`com.btcalpha.dashboard.plist.disabled`; port 8787 dead).
`data/logs/run_daily.log` still stale since 2026-08-26 (the unused `run_daily_cron.sh` path).

**Anomaly (unexplained)**: one read of `ledger.csv` mid-session returned 3,411 rows ending
2026-12-19 with `position=2.0` (champion only ever emits 0/1); three re-reads and every later
read show the stable 2,970-row file ending 12-18, mtime unchanged (Dec 19 13:30 IST). Could not
reproduce; consistent with a non-atomic/concurrent write caught mid-flight. Append-only behavior
under concurrency: unverified.

**v1 — signal store updated every calendar day.** `model8_meta_classifier/results/model8_final_signal.csv`
(3,274 rows, 2018-01-01 → 2026-12-18) has a row for **every** day 11-13 → 12-18 (36/36; 12-19 not
yet written at analysis time). Runs ~13:24 IST daily (`model8_final_signal.csv` + `daily_report.pdf`
mtime Dec 19 13:24), commits 13:25. **No ledger, no monitor, no recorded_at** — recording lag not
measurable; runner mechanism **unverified** (no launchd job covers v1, no crontab, no logs).

## STEP 3 — [v3] Governance outcomes

**(a) The 2026-12-04 champion review was NOT held.** Evidence: zero commits Dec 3–6 in either
repo (`git log --since=2026-12-03 --until=2026-12-06` empty); the only files touched Dec 3–6 are
raw data zips (`find -newermt`); no vault, decisions-log, or report mention exists — every
"Dec 4 review" reference is forward-looking (`60 Session Log.md:592,605,617,653`;
`INVESTIGATION_2026-11-13.md:26,51,68,100,124`). **Where it would be recorded**
(`FORWARD_BOOK_PREREGISTRATION.md` criterion 6: human sign-off in `AlphaBit Brain/50 Decisions
Log.md`): absent. Numbers against the pre-registered criteria, computed today over the
registration window (167 live days, 2026-07-05 → 2026-12-18):

| criterion | required | actual today | verdict |
|---|---|---|---|
| 1. DSR ≥ 0.90 on full costed series at honest N | 0.90 | 0.3792 @ N=40 (last computed Sep 4; never recomputed fresh) | FAIL |
| 2. Live Sharpe > 0 with ±1 SE excluding 0 (≈ >2.0 at n=90) | > ~2.0 | **−2.79** (SE ≈ 0.06/day-obs) | FAIL |
| 3. Timing + stability gates pass | pass | unverified (not recomputed this session) | — |
| 4. ≥ 60 live days recorded within 3 days | ≥ 60 | **132** of 167 (124 ≤2d; max lag 17.9d) | PASS |
| 5. No single week > 50% of live P&L | ≤ 50% | **unverified** this session | — |
| 6. Human sign-off in Decisions Log | recorded | absent | FAIL |

Disclosures owed at that review, all still outstanding: **oc_missing definition change**
(STEP 4 #2), **funding incident** (STEP 4 #3), **the false "recorded ≤2 days" tearsheet
caption** (124/167 within 2 days, 43 not, max 17.9 days), and the **stale gate number**
(STEP 4 #5). Per the registration, the review date rule ("90 live days or 2026-12-04, whichever
is LATER") has now been passed by 15 days with no recorded decision — the registration's own
voiding clause ("reviewing after seeing the outcome") makes holding it late legally delicate;
that is a decision for the owner, not something this report can fix.

**(b) v2evolved rejection: still NOT recorded anywhere** (EVOLUTION_LOG.md's last entry is the
Sep 4 sizer section; Decisions Log ends at item 19, Sep 5). Computed today over its own
registered window (`openevolve/PROMOTION_CRITERIA.md`: live rows ≥ 2026-08-27; window now
2026-08-27 → 2026-12-18, 114 live rows):

| criterion | threshold | actual | verdict |
|---|---|---|---|
| 1. Shadow Sharpe > 0 | > 0 | **−1.122** | FAIL |
| 2. MaxDD ≤ 1.5× champion same window | ≤ −61.0% | −5.99% | pass |
| 3. Abstention < 90% | < 90% | 83.3% | pass (barely) |
| 4. No week > 50% of shadow P&L | ≤ 50% | **62.8%** | FAIL |

→ **REJECT by its own registration** (criteria 1 and 4 fail). Note the daily-generated
`strategy_ranking.json` ranks v2evolved #1 of 6 books on a PSR-style rank score (0.389 vs
champion 0.007) — an artifact of its 82% abstention; it is `promotable: false` there and by
the Sep 4 pre-registration regardless.

**(c)** No new pre-registration (prereg file untouched since Sep 4 15:17), no new forward book,
**no new charged trial — N_TRIALS = 40** (`backtest/run.py:40`, unchanged since Sep 4).

**(d) Champion freeze intact.** `git diff e3e63ae..HEAD` (e3e63ae = 2026-09-05, the last commit
touching any frozen file) over `models/train_direction.py`, `models/build_dataset.py`,
`validation/triple_barrier.py`, `models/evolved_shadow.py`, `backtest/run.py` = **empty**.
The Sep 5 changes themselves were documented multi-frequency plumbing (`--freq 1d/4h/1h`,
suffix'd output paths; features/thresholds/cost/labeler untouched — `git show e3e63ae`).
No commit after e3e63ae touches any of them. `git log e3e63ae..HEAD -- <those paths>` = empty.

## STEP 4 — [v3] Status of each Nov 13 finding

| # | finding | status | evidence |
|---|---|---|---|
| 1 | `triple_barrier.py` `avg_vol` = full-sample mean (labels use future data; history rewritten 8×) | **NOT FIXED** | `validation/triple_barrier.py:14` still `avg_vol = float(daily_vol.mean())`; no commit to `validation/` since Sep 12 |
| 2 | `oc_missing` definition changed on all history at `626b5d5` | **UNRESOLVED / undisclosed** | `features/registry.py:137` still Tier.CONFIRMED; current data: `oc_missing=1` on **3,411 of 3,412 rows** (all history; NaN on today) |
| 3 | Funding REST failure + fallback that can't fill appended dates → 12-13 live decisions non-reproducible | **Operationally healed, code UNCHANGED (latent risk)** | `ingest/consolidate_derivatives.py` last touched `626b5d5` (Sep 26); today `funding_n=3` for every day through 12-18 (REST working; `derivatives_daily.parquet` tail). If REST fails on a fresh month the same gap reappears |
| 4 | Monitor `live_drawdown` mislabeled (whole history vs live window); tearsheet "recorded ≤2 days" caption false | **NOT FIXED** | `monitoring/monitor.py:79` `live_dd = eq.iloc[-1]/eq.cummax().iloc[-1] − 1` where `df = df[df.date >= led.date.min()]` and the ledger's min date is the 2018-11-01 **backfill** start → today's monitor report "−43.22%" is full-history current DD; true live-window MaxDD is **−40.7%** (tearsheet_2026-12). Caption still false: 124/167 rows ≤2d, 43 longer, max 17.9d. (The monitor's rolling-90d Sharpe IS a live-window number — last 90 days are all live.) |
| 5 | `data/results/backtest_report.json` stale (ends 2026-09-03) | **NOT FIXED** | file mtime **Sep 4 21:07**; `tearsheet_2026-12.md` still prints "Champion gate: DSR 0.3792" from it; fresh recompute still never done |

**Overview items**: key rotation + repo visibility — **not done** (outer repo still tracks
`.env` with `COINALYZE_API_KEY`/`FRED_API_KEY`, committed `02b0cc9` Jul 20; remote visibility
unverified). `ops/reconcile_daily.py` — **not built** (`ops/` holds only localize.py,
migrate/relabel_ledger_modes.py, monitor plist reference). Vault/README drift — **unchanged**
(vault notes stale since Sep 5; v1 README mtime Oct 8, no audit verdict). **launchd — FIXED**
(Nov 15: daily+monitor bootstrapped and verified firing; dashboard disabled).

**tests/test_integrity.py (run today, `.venv-daily`, read-only): 3/4 pass, 1 FAIL**

| test | result |
|---|---|
| test_feature_registry_direction_alignment | PASS |
| test_dv_missing_alias_and_values | PASS |
| test_dashboard_payload_contract | PASS |
| test_live_shadow_parity_v2evolved | **FAIL — max diff 0.5297 vs 1e-6** (was 0.6897 on Nov 13) |

**Regeneration check (last 60 live ledger rows vs today's `direction_signal.csv`)**:
**4/60 position mismatches** — 2026-10-25 (ledger LONG, regen NO_TRADE), 2026-11-11,
2026-11-20, 2026-11-22 (ledger NO_TRADE, regen LONG) — and **17/60 `p_up` values differ
> 1e-6, max abs diff 0.3946** (e.g. 10-21: 0.2665 vs 0.4115). The champion's live record is
**still not reproducible** from current code+data; the recorded P&L itself is intact
(append-only), but the system cannot yet re-derive its own history — the credibility gap named
on Nov 13, unchanged.

## STEP 5 — [v3] Live numbers (per book; live-mode rows; next-day close return, 15 bps/side; Sharpe ×√365)

| book | live days | net return | Sharpe | MaxDD (live window) | abstention | coverage | last-30d return | last-30d Sharpe |
|---|---|---|---|---|---|---|---|---|
| champion | 167 | **−37.1%** | **−2.79** | −40.7% | 64.7% | 35.3% | −30.9% | −6.05 |
| ch1_with_basis | 167 | −26.9% | −2.28 | −32.2% | 65.3% | 34.7% | −16.7% | −4.92 |
| ch2_long_short | 158 | −45.7% | −3.07 | −47.6% | 41.1% | 58.9% | −45.2% | −8.36 |
| ch3_ls_deep | 158 | −40.8% | −3.05 | −45.7% | 57.6% | 42.4% | −41.7% | −7.65 |
| ch5_volgate | 155 | −37.6% | −3.25 | −40.0% | 78.1% | 21.9% | −31.0% | −6.05 |
| v2evolved | 117 | −3.2% | −0.83 | −6.0% | 82.1% | 17.9% | ~0.0% (all NO_TRADE) | n/a |

All books end 2026-12-18. Monitor: **ALERT** — `live_rolling_90d_sharpe −4.67 < floor −2.87`
(`data/paper/monitor_report.json`, as_of 2026-12-19T14:49Z). Monthly live: Jul −2.8%, Aug +5.5%,
Sep −1.4%, Oct −2.0%, **Nov −17.5% (Sharpe −5.83), Dec-to-date −23.0% (Sharpe −6.54, coverage 11%)**
(tearsheet_2026-12).

**vs the Nov 12 figures**: live days 130 → **167** (+37); live Sharpe 0.17 → **−2.79**;
rolling-90d 0.716 → **−4.67**; DSR 0.3792 unchanged (never recomputed). Market context: BTC
spot ≈74,015 (Nov 11) → ≈44,000–47,300 (Dec 15-19) per v1 `data/raw/btc_price_daily.csv` — a
~40% drawdown; the champion took 12 LONG days of 36 since 11-13 (63% November coverage) into
that decline. The collapse is dominated by a real market crash plus the long-only structure;
data artifacts are not the primary driver, though they prevent clean re-derivation.

## STEP 6 — [v1] Health and changes

- **Pipeline still running daily**: `model8_final_signal.csv` + `daily_report.pdf` written
  today 13:24 IST; commits 13:25. Runner mechanism unverified (no scheduler, no logs).
- **Last 30 days of signals**: **9 LONG / 3 SHORT / 18 NO_TRADE** — the 30-day NO_TRADE streak
  (Nov 12 report) is **broken**; SHORT became tradable again in December (first tradable signals
  ~Dec 11-14; direction mix last 30d: 16 LONG / 14 SHORT). Last 60 days: 44 NO_TRADE / 10 LONG / 6 SHORT.
- **Data source health**: fresh (Dec 19): `btc_price_daily.csv` (close 47,276.25 on 12-19 — the
  trailing all-zero column is Binance's `ignore` field, not a zero price), `derivatives.csv`,
  `macro.csv`, `volatility.csv`, most `onchain_*.csv`. **Dead/empty (0 data rows)**:
  `onchain_hash_rate`, `onchain_miner-revenue`, `onchain_miner_revenue`, `onchain_nupl`,
  `onchain_sopr`, `onchain_tx_revenue_usd`, `onchain_tx_volume_usd`; **header-only (dead since
  Sep 28)**: `onchain_difficulty.csv`, `onchain_hashrate_blockchair.csv`; **stale**:
  `model2_volatility_features.csv` (Sep 28), `model6_macro_features.csv` (Sep 28), `ohlcv.csv` (Oct 1).
  `onchain_all.csv` last row carries 5 NaNs.
- **Stub / Model 7 / τ / Model-8 input issues — all UNFIXED**: `champion_challenger/evaluate_and_update.py`
  and `dashboard/app.py` still 0 bytes; Model 7 absent from `run_daily_pipeline.py` (0 mentions)
  and its results stale since Oct 8; τ mismatch persists (`src/live_daily_inference.py:10`
  THRESHOLD=0.6 vs `model8_backend/run_model8.py:109` frozen 0.70 vs
  `reports/generate_daily_report.py:44` tau=0.6); `model8_dataset.csv` `signal_2` is still raw
  Close (44,038.03 … on 12-16..12-18).
- **Secrets**: v1 `.env` untracked (good). **But `model8_meta_classifier/data_pipeline/fetch_macro.py:5`
  still commits a FRED key** in a broken form: `FRED_KEY = os.getenv("9f51582cc2298729f11bc25e49986271")`
  — the secret is used as the env-var *name*, so the macro fetch returns None (silently broken)
  and the key sits in tracked history (last commit `95bafce`, Oct 1). The other fetcher
  (`model_6_macro_liquidity/src/fetch_fred_data.py:9`) correctly reads `FRED_API_KEY`.
- **README**: unchanged since Oct 8 — still no audit verdict.
- **New tests/validation**: none since Nov 13 (zero new tracked files).

## STEP 7 — New work

**None.** No new models, strategies, paper experiments, evolution runs, or data sources in
either repo since Nov 13. v3 `research/` last modified Sep 4; openevolve outputs Aug 27;
v1 has zero new tracked files since Nov 13 (`git log --diff-filter=A --since=2026-11-13` empty).
The only non-routine activity was the Nov 12/13/15 vault entries, the Nov 15 backfill +
launchd restoration, and daily accrual. Nothing started-but-unfinished. All recent work is
therefore diagnostic-only by default; nothing went live, so no governance status needed.

## STEP 8 — Top 10 things the owner most needs to know

1. **DECISION NEEDED — the pinned Dec 4 champion review never happened and is now overdue by 15
   days.** Criteria 1/2/6 already fail on today's numbers (DSR 0.3792; live Sharpe −2.79; no
   sign-off). Ignoring it leaves the registration in limbo and every future claim unanchored.
2. **CONFIRMED WRONG — "the live track is healthy" is no longer true.** Champion live −37.1%,
   Sharpe −2.79, monitor ALERT (rolling-90d −4.67 < floor −2.87), Nov −17.5%/Dec −23.0%. Driven
   by a real ~40% BTC crash against a long-only book. Ignoring it makes any external statement
   about the record misleading.
3. **UNEXPLAINED (validity) — the live record still cannot be reproduced.** 4/60 recorded
   positions and 17/60 p_up values disagree with today's regeneration (max p_up gap 0.39);
   `test_live_shadow_parity_v2evolved` FAILS at 0.5297. Recorded P&L is intact; re-derivation
   is not. This was the named credibility gap for the review — still open.
4. **CONFIRMED WRONG — monitor numbers still mislabeled.** "live_drawdown −43.2%" is computed
   from the 2018 backfill start (`monitor.py:79`), not the live window (−40.7%); the tearsheet
   "recorded ≤2 days" caption is still false (124/167; max lag 17.9 days). Anyone reading the
   monitor report gets the wrong risk picture.
5. **FRAGILE — the labeler defect that rewrites history is unfixed** (`triple_barrier.py:14`
   full-sample `avg_vol`). Every rebuild silently re-pasts labels; it is the root cause feeding
   #3 and will keep regenerating different histories.
6. **DECISION NEEDED — `oc_missing` all-history definition change remains undisclosed/unresolved**
   (=1 on 3,411/3,412 rows; champion trains on it as a constant). Disclosure was explicitly owed
   at the Dec 4 review.
7. **FRAGILE — the funding gap can recur.** The REST→zip→forward-fill chain is unchanged since
   Sep 26; it is healed only because REST currently works (funding_n=3 through 12-18). A repeat
   of the Nov 13 transient failure during a fresh month re-creates non-reproducible live days.
8. **DECISION NEEDED — record the v2evolved rejection.** Its window closed and it fails its own
   criteria 1 and 4 (Sharpe −1.122; worst week 62.8% of P&L — computed today from
   `ledger_v2evolved.csv` against `PROMOTION_CRITERIA.md`). Leaving it unrecorded is exactly the
   bookkeeping gap flagged on Nov 12. (Watch the misleading `strategy_ranking.json` #1 rank —
   an abstention artifact.)
9. **CONFIRMED WRONG — secrets still committed.** Outer repo tracks root `.env` with real
   COINALYZE/FRED keys (`02b0cc9`, still present in HEAD); v1 still carries a FRED key inside
   `getenv()` in `fetch_macro.py:5` (which also silently breaks v1's macro fetch). Rotate before
   any visibility change; fix the broken getenv line.
10. **FRAGILE — operations are thinner than they look.** The daily job fires on wake (09:15 IST
    slot, catch-up), the commit habit is a separate manual/agent routine that already lapsed once
    (Nov 16–Dec 6), the dashboard is disabled, the monitor's exit-2 ALERT reaches no one, and the
    quoted gate DSR 0.3792 still comes from a report frozen Sep 4 (never recomputed — the Nov 13
    "recompute fresh before reviewing" instruction was not executed).

**Could this affect the validity of the live record or the Dec 4 outcome?** The recorded P&L
itself is append-only and intact, and the collapse is mostly a real market decline. But the
Dec 4 outcome is *vacant* (never held), and the record's *credibility* — reproducibility (#3),
monitor labeling (#4), the undisclosed oc_missing change (#6), and the stale gate number (#10) —
is compromised until those are fixed. No outcome was recorded, so nothing needs to be
retracted; it needs to be done properly or explicitly abandoned.

---

*Report generated 2026-12-19 (read-only session). Analysis scripts: `/tmp/kilo/ledger_analysis.py`,
`live_numbers.py`, `v2evolved_check.py`, `repro_check.py`. Companion vault entry: `AlphaBit Brain/60 Session Log.md`.*
