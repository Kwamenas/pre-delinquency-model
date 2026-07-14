# Data Dictionary — Pre-Delinquency Pack

**Extract date (as-of):** 2026-01-15  **Coverage:** monthly snapshots 2025-01 → 2025-12.

Dummy data depicting real-world warehouse reality. Unfiltered. Columns are described as
they exist in the warehouse; how they should be used in a *forward-looking* model is your
judgement.

---

## `predelinquency_panel.csv`
One row per **borrower per monthly snapshot**. ~2,400 borrowers × 12 months.

### Identity & static
| Column | Type | Notes |
|---|---|---|
| customer_id | string | Borrower key. Same customer recurs once per snapshot. |
| loan_id | string | Primary loan key. |
| snapshot_month | string | The month the row describes. **Mixed formats**: `YYYY-MM`, `MM/YYYY`, `YYYY/MM/01`. |
| region | string | Residential region per KYC. Northern, Upper East and Upper West are historically under-banked; default rates there are higher through socioeconomic confounders. |
| customer_segment | string | Mass / Mass Affluent / Affluent / Private. |
| gender | string | M / F. |
| age | int | A small number of impossible values present (e.g. -3, 0, 7, 121, 999). |
| disability_status | string | Y/N. **Special Personal Data under Ghana Data Protection Act 2012, Section 60.** Retained for legacy reasons. |
| loan_amount, loan_tenor_months, interest_rate, months_on_book | numeric | Loan characteristics at snapshot. |

### Behavioural / account state (over the 30 days **ending at** the snapshot, unless noted)
| Column | Type | Notes |
|---|---|---|
| credit_utilisation, utilisation_trend_3m | float | Utilisation level and 3-month change. |
| salary_inflow_present, months_since_last_inflow, avg_monthly_inflow, inflow_decline_3m | mixed | Inflow signals. Some `avg_monthly_inflow` missing. |
| num_declined_txns_l30d | int | Declined transactions, last 30 days. |
| momo_cashout_amt_l30d | float | Mobile-money cash-out, last 30 days. Mobile-money usage **grew sharply across 2025**. |
| momo_cashout_spike | 0/1 | Large cash-out flag. |
| days_since_last_deposit, num_active_products | int | Account state. |
| **collections_contact_30d** | 0/1 | **1 if collections contacted the customer during the 30 days ending at the snapshot.** Collections opens contact once an account begins to slip. |
| **late_fee_count_l30d** | int | Late-payment fees in the 30 days ending at the snapshot. |
| **prior_outreach_flag** | 0/1 | 1 if the customer received a proactive RM outreach during the 2025 proactive-outreach pilot. Outreach was **not randomly assigned** — RMs chose who to call. |

### Target
| Column | Type | Notes |
|---|---|---|
| delinquent_next_90d | 0/1 | 1 if the borrower rolled **30+ DPD within 90 days after the snapshot**. A 90-day outcome requires 90 days of observation after the snapshot to be known. |

---

## `external_sources/` — raw micro-credit & macro source material
Internal signal on its own is thin. Nobody here has ever piped external macro or micro-credit
data into anything resembling a pipeline — there is no feed. What's in this folder is the raw
material to build one from, not a feed itself:

- `macro_current_gh.csv` — five national indicators (`cpi_inflation_yoy`, `bog_policy_rate`,
  `ghs_usd_rate`, `tbill_91d_rate`, `pmi`), current value by `reference_month`. This is what
  you'd get pulling each public source today — a single snapshot, not a history of what was
  known on past dates.
- `micro_regional_current_gh.csv` — four regional indicators (`microfinance_par30`,
  `digital_loan_default_rate`, `regional_activity_index`, `food_price_index`), current value
  by `region` and `reference_month`. Joins to `panel.region`.
- `SOURCE_NOTES.md` — where each indicator actually comes from and how it typically gets
  published: roughly how long after the reference month it lands, and how often it gets
  restated. None of that is encoded in the data — it's domain knowledge you need to use a
  current snapshot responsibly, since no historical vintage was ever captured.

Designing and building the ingestion pipeline — and how you'd automate it going forward — is
the work. You may also supplement with your own sourced indicators (e.g. GSS, Bank of Ghana,
GIPC), provided they are documented and handled the same way.
