# Spark cluster run: summary

- Started 2026-11-29T00:51:22+00:00, finished 2026-11-29T00:56:34+00:00 (UTC)
- Spark 4.3.0, master `spark://172.31.39.131:7077`, app `app-20261129005117-0001`
- Executors incl. driver: 3 on 3 hosts ['172.31.47.156', '172.31.47.238', 'ip-172-31-39-131.ec2.internal']; total cores (default parallelism): 4
- Raw CSV: 3.78 GiB; Parquet (no photos): 22.6 MiB in 10 files
- Rows: multiLine read = skipped (- partition), splittable read = 111000 (31 partitions), parse failures = 0

## Timings

| Step | Seconds | Note |
|---|---|---|
| size of raw CSV | 3.01 |  |
| 2. count rows, splittable read | 39.54 | 31 partitions |
| 2b. rows that failed to parse (null intake_note / bad id) | 70.44 |  |
| 5a. clean + cache (photo column dropped) | 75.52 |  |
| 3. full-file outcome counts | 6.86 |  |
| 4. does presenting_reason determine other fields? | 3.84 |  |
| 5b. data-quality checks | 5.67 |  |
| 5c. write Parquet (partitioned by year/month) | 10.89 |  |
| 6a. aggregation query on raw CSV (splittable read) | 70.95 |  |
| 6b. same query on Parquet | 1.11 |  |
| 6c. one month only on Parquet (partition pruning) | 0.33 |  |
| 7. build + write star schema | 18.87 |  |

## Full-file counts

- **contact_type**: Initial Intake = 111,000
- **referral_status**: Discussed, not confirmed = 111,000
- **housing_eligibility_verified**: False = 111,000
- **program_type**: Emergency Shelter = 111,000
- **household_type**: Single adult = 77,700; Family with children = 22,200; Young adult = 11,100
- **presenting_reason**: Lease nonrenewal = 11,100; Relationship breakdown = 11,100; Reduced work hours = 11,100; Family housing loss = 11,100; Domestic violence safety concern = 11,100; Job loss = 11,100; Recent relocation = 11,100; Long-term housing instability = 11,100; Medical-related income interruption = 11,100; Family conflict = 11,100

## Does presenting_reason determine the other fields?
(max number of distinct values per reason; 1 = fully determined)

- primary_barrier: 1
- potential_referral: 1
- prior_living_situation_reported: 1
- household_type: 1

## Data-quality checks

- rows: 111,000
- distinct_ids: 111,000
- bad_intake_date: 0
- age_out_of_range: 0
- followup_days_mismatch: 0
- word_count_mismatch: 0
- not_synthetic: 0

## Star schema row counts

- dim_reason: 10
- dim_date: 271
- fact_intake: 111,000
- bridge_need: 444,000
- intake_notes: 111,000

Parquet read partitions: 4
