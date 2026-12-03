# NYC Shelters EDA summary

## Overview

```json
{
  "input": "s3a://dsan6000-final/nyc-shelters/intake_log.csv",
  "sample_fraction": 0.01,
  "missing_expected_columns": [],
  "unexpected_columns": [],
  "rows": 1126,
  "distinct_intake_id": 1126,
  "text_and_photo_size": {
    "photo_chars": 38955672,
    "note_chars": 2194833,
    "avg_photo_chars": 34596.51154529307,
    "avg_note_chars": 1949.2300177619893
  },
  "categorical_cardinality": {
    "household_type": 3,
    "program_type": 1,
    "contact_type": 1,
    "presenting_reason": 10,
    "prior_living_situation_reported": 6,
    "employment_status_reported": 4,
    "income_status_reported": 4,
    "primary_barrier": 10,
    "potential_referral": 10,
    "referral_status": 1,
    "client_goal": 4,
    "housing_eligibility_verified": 1,
    "staff_role": 1,
    "synthetic_data": 1
  },
  "date_range": {
    "min_date": "2026-02-14",
    "max_date": "2026-11-11",
    "unparsed_intake_date": "0"
  },
  "sample_raw_intake_dates": [
    "2026-10-05",
    "2026-07-12",
    "2026-05-16",
    "2026-06-03",
    "2026-11-05"
  ],
  "avg_needs_per_intake": 4.0,
  "data_quality": {
    "age_out_of_range": 0,
    "age_under_18": 0,
    "negative_children": 0,
    "family_with_zero_children": 0,
    "single_adult_with_children": 0,
    "negative_instability_days": 0,
    "followup_before_intake": 0,
    "followup_days_mismatch": 0,
    "note_word_count_mismatch": 0,
    "synthetic_flag_not_true": 0,
    "corrupt_csv_rows": 0,
    "duplicate_intake_id_contact_type": 0,
    "followups": 0,
    "followups_matching_an_initial_intake_id": 0
  },
  "note_word_count_p05_p50_p95": [
    259.0,
    264.0,
    273.0
  ],
  "runtime_seconds": 111.1,
  "spark": {
    "version": "3.5.3",
    "default_parallelism": 2,
    "executors": "n/a"
  }
}
```

## Missingness

| column | n_missing | pct_missing |
|---|---|---|
| intake_id | 0 | 0.00 |
| synthetic_data | 0 | 0.00 |
| client_display_name | 0 | 0.00 |
| age | 0 | 0.00 |
| household_type | 0 | 0.00 |
| children_count | 0 | 0.00 |
| program_type | 0 | 0.00 |
| contact_type | 0 | 0.00 |
| intake_date | 0 | 0.00 |
| presenting_reason | 0 | 0.00 |
| prior_living_situation_reported | 0 | 0.00 |
| reported_housing_instability_days | 0 | 0.00 |
| employment_status_reported | 0 | 0.00 |
| income_status_reported | 0 | 0.00 |
| primary_barrier | 0 | 0.00 |
| immediate_needs | 0 | 0.00 |
| potential_referral | 0 | 0.00 |
| referral_status | 0 | 0.00 |
| client_goal | 0 | 0.00 |
| follow_up_days | 0 | 0.00 |
| follow_up_target_date | 0 | 0.00 |
| housing_eligibility_verified | 0 | 0.00 |
| staff_role | 0 | 0.00 |
| note_word_count | 0 | 0.00 |
| intake_note | 0 | 0.00 |
| intake_date_raw | 0 | 0.00 |
| follow_up_target_date_raw | 0 | 0.00 |

## Numeric columns

| column | n | mean | sd | min | max | p25 | median | p75 | p99 |
|---|---|---|---|---|---|---|---|---|---|
| age | 1,126 | 42.19 | 14.45 | 18.00 | 70.00 | 30.00 | 41.00 | 53.00 | 70.00 |
| children_count | 1,126 | 0.37 | 0.82 | 0.00 | 3.00 | 0.00 | 0.00 | 0.00 | 3.00 |
| reported_housing_instability_days | 1,126 | 87.94 | 49.26 | 2.00 | 170.00 | 45.00 | 89.00 | 131.00 | 170.00 |
| follow_up_days | 1,126 | 4.35 | 1.94 | 2.00 | 7.00 | 3.00 | 5.00 | 7.00 | 7.00 |
| note_word_count | 1,126 | 266.67 | 20.50 | 256.00 | 484.00 | 262.00 | 264.00 | 268.00 | 275.00 |

## Completion rate by household type

| household_type | n | pct_completed |
|---|---|---|
| Single adult | 791 | 0.00 |
| Family with children | 228 | 0.00 |
| Young adult | 107 | 0.00 |

## Immediate needs

| need | count |
|---|---|
| transportation assistance | 586 |
| identification replacement | 583 |
| hygiene supplies | 575 |
| benefits screening | 566 |
| clothing | 557 |
| phone access | 552 |
| laundry access | 548 |
| meals | 537 |

## Day of week

| dow | count |
|---|---|
| Tue | 183 |
| Wed | 167 |
| Sat | 165 |
| Mon | 160 |
| Sun | 153 |
| Thu | 152 |
| Fri | 146 |

## Sample notes (first 300 chars)

> Client Reese J., age 58, presented for an initial emergency shelter intake on 2026-10-05. Client reported housing instability related to domestic violence safety concern and described the most recent living arrangement as leaving unsafe residence. Client estimated that the current period without sta

> Client Skyler M., age 18, presented for an initial emergency shelter intake on 2026-07-12. Client reported housing instability related to lease nonrenewal and described the most recent living arrangement as staying with friends. Client estimated that the current period without stable housing began a

> Client Kendall J., age 39, presented for an initial emergency shelter intake on 2026-05-16. Client reported housing instability related to long-term housing instability and described the most recent living arrangement as emergency shelter. Client estimated that the current period without stable hous

## household_type

| household_type | count | pct |
|---|---|---|
| Single adult | 791 | 70.25 |
| Family with children | 228 | 20.25 |
| Young adult | 107 | 9.50 |

## program_type

| program_type | count | pct |
|---|---|---|
| Emergency Shelter | 1,126 | 100.00 |

## contact_type

| contact_type | count | pct |
|---|---|---|
| Initial Intake | 1,126 | 100.00 |

## presenting_reason

| presenting_reason | count | pct |
|---|---|---|
| Relationship breakdown | 130 | 11.55 |
| Reduced work hours | 123 | 10.92 |
| Lease nonrenewal | 119 | 10.57 |
| Domestic violence safety concern | 112 | 9.95 |
| Recent relocation | 111 | 9.86 |
| Long-term housing instability | 111 | 9.86 |
| Medical-related income interruption | 108 | 9.59 |
| Family conflict | 107 | 9.50 |
| Family housing loss | 105 | 9.33 |
| Job loss | 100 | 8.88 |

## prior_living_situation_reported

| prior_living_situation_reported | count | pct |
|---|---|---|
| Staying with family | 358 | 31.79 |
| Staying with friends | 226 | 20.07 |
| Unsheltered | 208 | 18.47 |
| Leaving unsafe residence | 112 | 9.95 |
| Temporary motel | 111 | 9.86 |
| Emergency shelter | 111 | 9.86 |

## employment_status_reported

| employment_status_reported | count | pct |
|---|---|---|
| Not currently working | 283 | 25.13 |
| Unemployed | 283 | 25.13 |
| Temporary employment | 281 | 24.96 |
| Part-time employment | 279 | 24.78 |

## income_status_reported

| income_status_reported | count | pct |
|---|---|---|
| Irregular income | 292 | 25.93 |
| Public benefits reported | 282 | 25.04 |
| No income reported | 281 | 24.96 |
| Limited earned income | 271 | 24.07 |

## primary_barrier

| primary_barrier | count | pct |
|---|---|---|
| No stable housing option | 130 | 11.55 |
| Insufficient income and childcare | 123 | 10.92 |
| Housing availability | 119 | 10.57 |
| Safety and financial access | 112 | 9.95 |
| Limited local support | 111 | 9.86 |
| Low fixed income | 111 | 9.86 |
| Income and healthcare access | 108 | 9.59 |
| Limited rental history | 107 | 9.50 |
| Childcare and rent affordability | 105 | 9.33 |
| Employment and income | 100 | 8.88 |

## potential_referral

| potential_referral | count | pct |
|---|---|---|
| housing navigation | 130 | 11.55 |
| benefits and childcare referral | 123 | 10.92 |
| housing search support | 119 | 10.57 |
| confidential advocacy referral | 112 | 9.95 |
| coordinated entry assessment | 111 | 9.86 |
| benefits screening | 111 | 9.86 |
| community healthcare navigation | 108 | 9.59 |
| youth workforce program | 107 | 9.50 |
| family housing navigation | 105 | 9.33 |
| employment services | 100 | 8.88 |

## referral_status

| referral_status | count | pct |
|---|---|---|
| Discussed, not confirmed | 1,126 | 100.00 |

## client_goal

| client_goal | count | pct |
|---|---|---|
| obtain sustainable income and housing | 293 | 26.02 |
| secure stable housing | 286 | 25.40 |
| identify a safe and affordable housing option | 277 | 24.60 |
| complete housing eligibility screening | 270 | 23.98 |

## housing_eligibility_verified

| housing_eligibility_verified | count | pct |
|---|---|---|
| False | 1,126 | 100.00 |

## staff_role

| staff_role | count | pct |
|---|---|---|
| Intake Specialist | 1,126 | 100.00 |

## synthetic_data

| synthetic_data | count | pct |
|---|---|---|
| True | 1,126 | 100.00 |
