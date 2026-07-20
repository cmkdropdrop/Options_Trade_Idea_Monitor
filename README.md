# Energy Options Surface Monitor + Classic Trade Idea Generator

## 3-minute reviewer path

**Desk question.** Given today's WTI and Henry Hub volatility surfaces, which familiar
option structures are worth reviewing first, what current features support them, and does
the evidence clear the risk and validation hurdles?

**Five structures reviewed.** ATM straddle · 25D downside risk reversal · 25D butterfly ·
10D/25D put wing · 30x90 ATM calendar.

**Current decision — `NO_TRADE`.** As of 14 July 2026, all 26 primary candidates remain
`NO_TRADE`; none of the ten family/horizon models clears every Development, fixed-holdout
and contextual-uplift requirement. This is the correct fail-closed result: an unusual
surface or a high attribution score can rank the research queue, but it cannot substitute
for predictive evidence, conservative costs and a complete validation path.

<a href="docs/figures/dashboard_reviewer_path.png">
  <img src="docs/figures/dashboard_reviewer_path.png" alt="Dashboard showing the current NO_TRADE verdict and Surface Monitor" width="820">
</a>

**Historical worked case.** The [WTI butterfly execution-mechanics drill](outputs/historical_worked_case.json)
shows the other half of the process: complete quote coverage, costs, Greeks and scenario
limits carried through a listed-structure review. It is deliberately separate from the
current signal and explicitly labelled a point-in-time execution exercise, **not a
backtest**; the dashboard renders it under **Appendix · Execution Drill**.

## Technical appendix

This work sample answers one practical desk question:

> Given today's WTI and Henry Hub volatility surfaces, which familiar option structures
> are worth reviewing first, what current features support them, and does the evidence
> clear the risk and validation hurdles?

The workflow observes the current surface, adds a compact set of realized, curve,
cross-energy and calendar features, maps the result to predefined option packages, and
ranks the complete trade universe with two deliberately separate scores. It never submits
an order.

This README is the **single reviewer-facing narrative**. Exact candidate rows are kept in
the sortable [CSV](outputs/classic_trade_ideas.csv); the nested
[JSON](outputs/classic_trade_ideas.json) preserves the audit structure without duplicating
individual results in prose.

### Current verdict

| As of | Markets | Classic families | Primary candidates | Human-review candidates | Result |
|---|---:|---:|---:|---:|---|
| 14 July 2026 | 2 | 5 | 26 | 0 | **26 `NO_TRADE`** |

`NO_TRADE` is the intended fail-closed result. The ranking still organizes the research
queue, but it cannot override missing predictive evidence. No individual LOFO feature is
currently promoted, no contextual feature set robustly beats its surface-only comparator,
and all Feature Importance badges remain `ATTRIBUTION_ONLY`.

The practical product is one decision path:

```text
current listed smiles + contextual features
                    ↓
      predefined classic trade templates
                    ↓
 Feature Importance + outcome-only Risk/Reward
                    ↓
       ranked review queue → evidence gates
                    ↓
        REVIEW_CANDIDATE or NO_TRADE
```

### 1. Surface fit

#### What is fitted

The current surface and its fit diagnostic use the same daily BBO option snapshot and the
same `as_of` date. No second or newer data source is introduced. For every listed expiry,
the monitor:

1. retains plausible implied volatilities and log-moneyness observations;
2. uses the out-of-the-money put and call wings;
3. weights observations by quote coverage, displayed size and inverse relative spread;
4. fits a Huber-robust quadratic in log-moneyness:

```text
IV(x) = a + b x + c x²,  where x = log(K / F)
```

![Observed versus fitted current volatility smiles](docs/figures/volatility_surface_fit.png)

#### How good is the current fit?

| Scope | Listed smiles / observations | Fit RMSE | Approx. LOO RMSE | Fit inside bid/ask IV band | Listed-quote shape violations |
|---|---:|---:|---:|---:|---:|
| All smiles | 7 / 201 | **0.86 vol pts** weighted | **1.17 vol pts** weighted | **57%** | 1 |
| WTI | 3 / 98 | 1.07–1.17 vol pts | 1.42–1.58 vol pts | 18–25% | 0 |
| Henry Hub | 4 / 103 | 0.16–0.46 vol pts | 0.18–0.99 vol pts | 79–100% | 1 |

The result is deliberately not presented as uniformly good. Henry Hub is generally close
to the observed bins, while the WTI wings fit less tightly. That matters directly for risk
reversals and 10D/25D put-wing structures, so the weakness remains visible rather than
being hidden behind a high composite data-quality score.

RMSE is an in-sample calibration error. Approximate leave-one-out RMSE is a local
sensitivity diagnostic. Neither is forecast performance. The quadratic is a compact,
transparent monitor fit, not a fully arbitrage-free SVI or SABR parameterization.

The public figure contains rounded moneyness-bin aggregates only. Symbols, strikes,
individual quotes, sizes and market timestamps remain local.

### 2. Classic trades and today's surface

The generator does not invent structures. It evaluates five standard option packages.
The table shows the canonical **long** expression; a negative model forecast selects the
opposite side. Current values are derived surface prices in implied-volatility points, not
raw option premiums.

| Classic family | Canonical long package | Quoted surface quantity | WTI current | Henry Hub current |
|---|---|---|---:|---:|
| ATM straddle | Buy ATM call + ATM put | ATM IV | 30/60/90D: **57.87 / 52.45 / 48.10** | **43.90 / 44.37 / 44.55** |
| 25D downside risk reversal | Buy 25D put, sell 25D call | put25 IV − call25 IV | **−19.07 / −17.13 / −14.30** | **−1.50 / −0.54 / −0.09** |
| 25D butterfly | Buy 25D wings, sell ATM body | 0.5 × (put25 IV + call25 IV) − ATM IV | **3.93 / 4.31 / 3.87** | **0.84 / 0.79 / 0.81** |
| 10D/25D put wing | Buy 10D put, sell 25D put | put10 IV − put25 IV | **−3.84 / −2.46 / −1.64** | **1.41 / 1.98 / 2.42** |
| 30x90 ATM calendar | Buy 90D straddle, sell 30D straddle | 90D ATM IV − 30D ATM IV | **−9.77** | **+0.65** |

All three-value rows are 30D / 60D / 90D. The calendar is defined once per market.

#### Plain trading read of the snapshot

- **WTI ATM volatility slopes downward:** front volatility is materially richer than 90D.
- **WTI has pronounced upside skew under the stated put-minus-call convention:** the
  negative risk-reversal values mean calls are richer than puts at matched 25D roles.
- **WTI curvature is rich:** its 25D butterflies are around 3.9–4.3 vol points and sit near
  the upper end of their recent distributions.
- **The WTI far-put wing sits below the 25D put:** the negative 10D-minus-25D values are an
  input to the put-wing model, not a standalone cheapness signal.
- **Henry Hub is flatter:** ATM term structure, skew and curvature are much closer to
  neutral than WTI in this snapshot.

These observations describe what is priced. They do not decide what to trade. Historical
percentiles and robust z-scores remain context only; the current surface, contextual
features, forecast sign, package economics and validation gates must agree in one record.

Exact listed expiries, strikes, premiums, Greeks, vega ratios and executable quantities
require fresh desk quotes and human review. The public CSV therefore uses role-only legs.

### 3. Feature Importance

#### The question it answers

Feature Importance is used here to answer a practical question, not to decorate a model:

> Which historically weighted inputs are pushing today's fitted forecast toward or away
> from the already-defined trade side?

It combines two separate layers:

- **Global Development relevance:** refit the model without feature `j` in purged
  out-of-sample folds and measure whether forecast error worsens (LOFO).
- **Current local effect:** multiply today's standardized feature state by its fitted Ridge
  coefficient and the proposed trade-side sign.

For feature `j`, the calculation is:

```text
delta_MAE_j = MAE(model without j) − MAE(full model)
relevance_j = max(delta_MAE_j, 0) × coefficient_sign_stability_j
weight_j = relevance_j / sum(relevance)

current_contribution_j
    = proposed_side × beta_j × standardized_current_feature_j

current_impulse = sum(weight_j × current_contribution_j)
directional_agreement
    = max(current_impulse, 0)
      / sum(weight_j × abs(current_contribution_j))

Feature Importance Score
    = 100 × activation_percentile × directional_agreement
```

Positive contributions support the proposed side; negative contributions oppose it.
`activation_percentile` places the absolute current impulse inside its cross-fitted
Development history. Surface-versus-context and supporting-versus-opposing shares remain
visible rather than being collapsed into one unexplained number. Static market and tenor
controls stay in the forecast model but are excluded from LOFO and the Feature Importance
Score so they are not presented as alpha.

#### Cost boundary

Feature Importance itself is **not cost-adjusted**. The Ridge target, LOFO error comparison,
relevance weights and current contributions all use gross surface repricing:

```text
target = 100 × gross_vega_multiplier
             × (surface_quantity_exit − surface_quantity_entry)
```

No fee, spread, net-P&L or execution-cost column is allowed to become a model feature. A
high Feature Importance Score therefore means “the current inputs strongly explain the
model's gross Surface view”, not “the package is attractive after costs”. Costs enter only
later through the separate historical Risk/Reward Score and the current conservative
cost gate.

#### Frozen inputs by classic trade family

The model deliberately uses a small, predefined feature set instead of searching across
every available column:

| Trade family | Current surface / package state | Additional context |
|---|---|---|
| ATM straddle | `atm_iv`, `atm_iv_change_3`, `atm_theta_per_vega` | `realized_vol_5`, `iv_minus_rv_20`, `jump_proxy_20` |
| 25D risk reversal | `downside_skew`, 3-session call-minus-put RR change (`rr25_change_3`), `risk_reversal_vanna_per_gross_vega` | `futures_log_return`, `realized_skew_20`, `downside_semivariance_20` |
| 25D butterfly | `bf25`, `bf25_change_3`, `butterfly_volga_per_gross_vega` | `realized_kurtosis_20`, `jump_proxy_20` |
| 10D/25D put wing | `put_wing`, `put_wing_change_3`, `put_wing_skew_vega_per_gross_vega` | `downside_semivariance_20`, `jump_proxy_20`, `realized_skew_20` |
| 30x90 ATM calendar | `atm_iv_30`, `atm_iv_90`, `tv_slope_30_90_change_3` | `front_curve_slope`, `realized_vol_5`, `eia_day` |

The first four families additionally share `asset_is_gas`, `tenor_30` and `tenor_60`
controls. The calendar has only `asset_is_gas`, because its tenor role is fixed. In plain
language:

- `*_change_3` is the current value minus its value three observed sessions earlier.
- `downside_skew` is put25 IV minus call25 IV; `bf25` is mean 25D-wing IV minus ATM IV;
  `put_wing` is put10 IV minus put25 IV.
- `rr25_change_3` retains the upstream call-minus-put convention, so its sign is the
  opposite of a change expressed as put-minus-call downside skew.
- Theta/vega, vanna/gross-vega, volga/gross-vega and skew-vega/gross-vega describe the
  current option package's carry and Greek exposure; they are not transaction costs.
- `realized_vol_5` is the annualized standard deviation of the last five log futures
  returns. `realized_skew_20` and `realized_kurtosis_20` are trailing 20-return skew and
  Fisher excess kurtosis.
- `downside_semivariance_20` is 252 times the mean squared negative return in its trailing
  window. `jump_proxy_20` is `max(realized variance − bipower variation, 0)`.
- `iv_minus_rv_20` is a hybrid feature: current ATM IV minus trailing 20-session realized
  volatility.
- `front_curve_slope = log(second continuous future / front continuous future)`.
- `tv_slope_30_90 = atm_iv_30² − atm_iv_90²`; its feature is the three-session change.
- `eia_day` is only the regular weekday indicator—Wednesday for WTI and Thursday for gas—
  not an inventory-surprise value.

Historical robust z-scores and percentiles displayed by the Surface Monitor are not model
features and cannot select a trade. The “surface-only” comparator is also more accurately
read as **surface/package state plus market and tenor controls**; the Full model tests
whether the contextual features add value beyond that stronger baseline.

![Aggregate current Feature Importance results](docs/figures/feature_importance_summary.png)

#### What the current analysis says

The family aggregates show strong **current attribution** for butterflies and risk
reversals, while straddles, put wings and calendars have weaker or less consistent current
alignment. Most relative-value families are dominated by current surface inputs; the ATM
straddle is the main family with a material realized-volatility/context contribution.

That is only the attribution layer. The evidence layer is intentionally stricter:

| Evidence check | Current result |
|---|---:|
| Trade-specific LOFO tests | 116 |
| Individual LOFO features promoted in Development | **0** |
| Full feature sets with robust uplift over surface-only | **0 of 10** |
| Predeclared interactions supported after screen and holdout | **0 of 26** |
| Candidate badges | **26 of 26 `ATTRIBUTION_ONLY`** |

This distinction is the central claim boundary. A high Feature Importance Score explains
why today's fitted model leans one way; it does not prove that the relationship is stable,
causal or tradeable. The current output therefore demonstrates an auditable method for
finding candidate signals while honestly reporting that none is yet robust enough for
promotion.

The full local effects, weights, feature states, interaction diagnostic and evidence
statuses are available per row in the [CSV](outputs/classic_trade_ideas.csv).

### 4. Trade-idea scoring

#### Complete predefined universe

The primary review universe contains 26 three-session candidates:

- 6 ATM straddles;
- 6 25D downside risk reversals;
- 6 25D butterflies;
- 6 10D/25D put wings;
- 2 30x90 ATM calendars.

The first four families cover WTI and Henry Hub at 30D, 60D and 90D. A second five-session
horizon is retained locally as a stability diagnostic and is never mixed into the primary
ranking.

#### Two deliberately separate component scores

**Feature Importance Score — do today's relevant inputs agree?**

- 0–100;
- combines Development LOFO relevance with exact current Ridge contributions;
- rewards activation and agreement for the already-selected side;
- never replaces the feature-evidence badge.

**Risk/Reward Score — how balanced were completed package outcomes?**

- 0–100;
- uses completed historical fixed-leg, delayed-entry, delta-hedged net markouts;
- evaluates only the side fixed by the forecast before outcomes are inspected;
- uses no model prediction or feature input;
- publishes the conservative lower-decile block-bootstrap score.

“Model-independent” describes the score calculation after the side is fixed. The current
Ridge forecast first chooses `LONG` when its sign is non-negative and `SHORT` otherwise.
The Risk/Reward function then receives that side and is not allowed to compare Long versus
Short after seeing outcomes.

For each completed net markout `x_i` of the same family, market, tenor, horizon and fixed
side:

```text
Reward = mean(max(x_i, 0))
Risk   = mean(max(-x_i, 0))

Risk/Reward Point Score = 100 × Reward / (Reward + Risk)
```

Because zeros are retained in both means, this incorporates both hit rate and outcome
size. A point score of 50 means positive and negative historical amounts are balanced. The
ranking does not publish that optimistic point estimate directly: it draws 1,000 circular
moving-block bootstrap samples with ten-observation blocks and uses the 10th percentile of
their scores. A sample with fewer than 30 valid observations fails closed; the current
candidates have 229–250 completed observations each.

These historical outcomes include observed execution drag:

- option buys at ask and sells at bid at entry and liquidation;
- USD 1.50 per option contract and transaction;
- futures half-spread plus USD 1.25 per contract at hedge entry, daily rebalancing and
  close;
- daily futures delta-hedge P&L, normalized per gross entry vega.

They do not include additional market impact, latency slippage, funding or margin. The
separate current cost gate uses the training-only 90th percentile of observed package
costs, preferably for the same market and tenor:

```text
current_net_edge = abs(gross_forecast) − conservative_cost_90%
```

For complete precision, the component is therefore an **outcome-only Risk/Reward Score
with the side fixed upstream by the model**.

The Overall Score is their harmonic mean:

```text
Overall = 2 × Feature × RiskReward / (Feature + RiskReward)
```

The harmonic mean penalizes an idea that looks strong on only one dimension.

![Anonymous two-score ranking and family score ranges](docs/figures/trade_idea_ranking.png)

The scatter contains all 26 ideas without Candidate IDs or exact row labels; the family
panel summarizes their Overall Score distributions. Exact ranks and values live only in
the CSV.

| Family | Feature score range | Risk/Reward range | Overall range |
|---|---:|---:|---:|
| ATM straddle | 0.0–51.2 | 13.2–34.2 | 0.0–21.0 |
| 25D risk reversal | 57.1–92.8 | 2.8–23.8 | 5.4–37.9 |
| 25D butterfly | 73.3–94.6 | 0.0–1.7 | 0.0–3.4 |
| 10D/25D put wing | 0.0–85.3 | 0.1–10.6 | 0.0–18.9 |
| 30x90 ATM calendar | 11.5–16.5 | 9.9–31.8 | 10.6–21.7 |

The score ranges explain the outcome: several families receive strong current feature
support, but their separate historical package balance is weak. Ranking remains useful
for ordering research review; it is not a probability, P&L estimate or authorization to
trade.

#### Sequential evidence gate

For signal date `t`:

1. all features are joined on `t`;
2. the forecast target starts on the next available surface date `t+1`;
3. the exit is three available sessions after entry for the primary horizon;
4. a training row is usable only when its exit predates the next test signal;
5. dates from 1 May 2026 onward form one fixed confirmation period;
6. no shuffled cross-validation is used.

The 254-day feature panel runs from 16 July 2025 through 14 July 2026. Rolling context
features are backward-looking but include the observation at `t`; for example, the latest
futures return and the current ATM IV are known at the same daily snapshot as the Surface.
Development LOFO weights and activation percentiles come only from purged historical
Development folds. The local current contribution uses the final Ridge refitted on all
completed history available at the current snapshot.

That last boundary is important. For the 14 July 2026 output, final-model signal rows stop
on 8 July, but their latest completed outcomes exit on 14 July at the same 18:05 UTC
snapshot used for the current Surface. The Risk/Reward history likewise permits
`exit_date <= as_of`. Consequently the workflow uses no information after the current
Surface, but it is not accurate to say that every input is strictly older than it.

The imported feature panel stores daily `analysis_date`, not a separate intraday
`available_at` timestamp for every feature. Intraday availability is inherited from the
upstream 14:05 New York snapshot contract rather than re-proven at the feature join. A
stricter live implementation would require `max_training_exit_date < as_of`, optionally
lag context by one session, and persist a verified `available_at` field per feature.

The model forecasts surface repricing, not strategy P&L:

```text
target = 100 × gross_vega_multiplier × (surface_quantity_exit − surface_quantity_entry)
```

Validation then checks input quality, Development performance, fixed holdout,
zero/no-change and expanding-mean references, contextual uplift over surface-only,
cost-adjusted forecast interval, freshness and role-only listed mapping. The first failure
stops the sequence; later gates become `NOT_EVALUATED`.

| Evidence funnel | Result |
|---|---:|
| Family × horizon model specifications | 10 |
| Pass purged Development prediction gates | 2 of 10 |
| Pass fixed holdout gates | 4 of 10 |
| Pass both periods and all model gates | **0 of 10** |
| Contextual feature sets with robust incremental value | **0 of 10** |
| Candidates promoted to human review | **0 of 26** |

All 26 primary rows consequently stop at `model_validation` and remain `NO_TRADE`.

### Reviewer artifacts

| Artifact | Purpose |
|---|---|
| [Candidate CSV](outputs/classic_trade_ideas.csv) | Sortable one-row-per-candidate scores, surface state, forecast, feature effects, Risk/Reward, validation and gates |
| [Candidate JSON](outputs/classic_trade_ideas.json) | Nested machine-readable public audit record |
| [Current surface JSON](outputs/current_surface_monitor.json) | Current surface nodes plus binned listed-smile fit diagnostics |
| [Validation JSON](outputs/trade_idea_validation.json) | Aggregate rebuild, chronology and evidence result |
| `dashboard/app.py` | Interactive Surface Monitor and Classic Trade Ideas views |

No other Markdown is needed for the current storyline. Superseded research narratives
are archived under `old/` and excluded from the receiver package.

### Reproduce locally

The reviewer-facing snapshot, tests and dashboard require no API key or licensed rows:

```powershell
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
python -m pytest -q -p no:cacheprovider
python -m energy_rv snapshot
streamlit run dashboard/app.py
```

Inside the materialized `clean` receiver folder, the manifest, tests and snapshot can also
be checked in one command:

```powershell
python scripts/verify_work_sample_package.py --directory .
```

The two aggregate ranking figures can be rebuilt from the shipped public outputs:

```powershell
python scripts/build_feature_importance_figure.py
python scripts/build_trade_idea_ranking_figure.py
```

The full research rebuild below is **maintainer-only**. It requires four existing local
source artifacts that are intentionally absent from the clean receiver folder:

```powershell
python -m energy_rv trade-ideas
python scripts/build_feature_importance_figure.py
python scripts/build_trade_idea_ranking_figure.py
```

That maintainer rebuild uses only:

- the existing feature panel;
- the feature manifest;
- option snapshots;
- futures context.

`data.allow_databento_requests: false` is the default. The trade-idea rebuild proves zero
Databento requests and does not download replacement data.

### Data and claim boundary

- No raw licensed market rows, contract identifiers, strikes, quotes, sizes or timestamps
  are redistributed.
- No causal feature claim is made.
- No strategy return, Sharpe ratio, probability-of-profit or backtested-P&L claim is made.
- Constant-maturity and delta surface quantities remain model-derived measurements.
- The sample covers roughly one year and two commodities; regime diversity is limited.
- A model-supported idea would still require fresh quotes, Greeks, limits, stress tests and
  human trader approval.
- `REVIEW_CANDIDATE` would mean eligible for human review, never an order.
