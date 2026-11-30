# Results Report (Spark Cluster Usage): NYC Shelter Intake Log

**Team:** Dun Xie (dx64) · **Code:** [github.com/dx64-maker/6000-Final-Project](https://github.com/dx64-maker/6000-Final-Project) (`code/spark_cluster_etl.py`, `code/run_cluster.sh`, `code/worker_setup.sh`) · **Data:** `s3a://dsan6000-final/nyc-shelters/intake_log.csv` (3.78 GiB)

**Summary.** We ran the full ETL for all 111,000 intakes on a Spark 4.3.0 standalone cluster on EC2. Converting the raw CSV to Parquet (without the photo column) shrank the data from 3.78 GiB to 22.6 MiB, about 171 times smaller. The same aggregation query then ran in 1.1 s instead of 71 s, about 64 times faster. The full-file run also confirmed the two main findings from the EDA sample: the log contains no outcomes yet, and `presenting_reason` fully determines four other fields.

## 1. Cluster setup

| | Run 1 | Run 2 (final) |
|---|---|---|
| Spark | 4.3.0 standalone, `hadoop-aws` 3.5.0 | same |
| Master + driver | main EC2 instance (2 vCPU, 7.6 GiB) | same |
| Workers | 3: the main instance + 2 × `t3.large` (Ubuntu 24.04) | 2 × `t3.large` only |
| Cores / worker memory | 6 cores, 19.9 GiB | 4 cores, 13.2 GiB |
| Executor memory | 3 GiB | 3 GiB |
| Result | steps 1–5b completed, then failed (Section 4) | completed in **5 min 12 s** |

All machines shared one security group and an IAM role with S3 access. Workers were started with `code/worker_setup.sh`, and the job was submitted with `code/run_cluster.sh`. Output went to `s3://dsan6000-dx64-final/nyc-shelters/`.

## 2. What the job does

1. Reads the raw CSV two ways and compares them (Finding 1).
2. Counts outcome fields over the full file and tests whether `presenting_reason` determines other fields.
3. Cleans the data (drops the Base64 photo column, casts types), runs 7 data-quality checks, and writes Parquet partitioned by year and month.
4. Runs the same aggregation query on the raw CSV and on the Parquet.
5. Builds the star schema and writes it to S3.

Every step is timed. Only built-in DataFrame functions are used, so the workers need no Python packages.

## 3. Results

| Step | Time | Note |
|---|---|---|
| Count rows, multiLine CSV read (run 1) | 46.6 s | 1 task; only 1 of 6 cores busy |
| Count rows, splittable read (run 1, 6 cores) | 23.6 s | 31 partitions |
| Count rows, splittable read (run 2, 4 cores) | 39.5 s | 31 partitions |
| Full parse + clean + cache (photo dropped) | 75.5 s | 4 cores |
| Outcome counts / dependency check / data-quality checks | 6.9 / 3.8 / 5.7 s | on cached data |
| Write Parquet (year/month partitions) | 10.9 s | 10 files, 22.6 MiB |
| **Aggregation query on raw CSV** | **71.0 s** | re-parses 3.78 GiB |
| **Same query on Parquet** | **1.1 s** | about 64× faster |
| One month only on Parquet | 0.33 s | partition pruning |
| Build + write star schema | 18.9 s | 5 tables |

**Finding 1: the raw CSV can't be split, so we made it splittable.** The intake notes contain paragraph breaks, so Spark must read the CSV with `multiLine` on. A multiLine CSV can't be split, so the whole 3.78 GiB file is read by **one task on one core**; the Executors tab showed 1 active task out of 6 cores (Figure 2). Every record starts on a new line with an ID beginning `SYN-`, so we split the file on that pattern and parse each record with `from_csv`. That cut the file into **31 partitions**, and both readers returned identical rows on a test file. On the cluster, the splittable read returned all 111,000 rows with 0 parse failures. The speed-up was **2.0× on 6 cores** (46.6 s → 23.6 s), not 6×. Each partition still has to be downloaded from S3 and parsed, so S3 throughput and parsing, not cores, are now the limit.

**Finding 2: Parquet makes everything after the first pass cheap.** Without the photo column, all 111,000 intakes take **22.6 MiB** of Parquet, **171× smaller** than the raw CSV. The repetitive, templated notes compress very well. Any query on the raw CSV pays for a full parse every time (71 s), but the same query on Parquet takes 1.1 s, and reading a single month takes 0.33 s because Spark skips the other partitions. From now on, every step reads the Parquet.

**Finding 3: the full file confirms the EDA sample.**

- **No outcomes:** all **111,000** rows are Initial Intakes with `referral_status = "Discussed, not confirmed"`, `housing_eligibility_verified = False` and `program_type = "Emergency Shelter"`.
- **Even design:** each of the 10 presenting reasons has exactly **11,100** intakes. Household types split exactly 77,700 / 22,200 / 11,100 (70 / 20 / 10%).
- **`presenting_reason` determines four fields:** for each reason, `primary_barrier`, `potential_referral`, prior living situation and household type each take exactly **one** value.
- **Clean data:** all data-quality checks found 0 problems across 111,000 rows: unique IDs, valid dates, follow-up dates consistent, note word counts correct, all rows marked synthetic.
- **Needs:** every intake lists exactly 4 needs (444,000 rows in the needs bridge table).

**Star schema written to S3:**

| Table | Rows |
|---|---|
| `fact_intake` | 111,000 |
| `dim_reason` (reason → barrier, referral, prior living situation) | 10 |
| `dim_date` | 271 |
| `bridge_need` | 444,000 |
| `intake_notes` (for NLP) | 111,000 |

## 4. What went wrong, and the fix

Run 1 failed while writing Parquet. The error said Hadoop could find no local directory with free space, even though the main instance's disk had 82 GB free. The real problem was memory. The main instance (7.6 GiB, no swap) was running VS Code, the Spark master, a worker, the driver (2 GiB) and an executor (3 GiB) at the same time. Before uploading to S3, Hadoop checks free disk space by running the `df` command, and starting that command failed for lack of memory. Hadoop read the result as "0 bytes free". The terminal also froze. **Fix:** in Run 2 the main instance ran only the master and the driver, and both executors ran on the workers. The job then completed with memory to spare.

**Cost:** about $0.25 for the two `t3.large` workers (about 1.5 hours each at roughly $0.08/hour). They were terminated after the run.

## 5. What this means for the rest of the project

- **Q4 has to change.** With zero follow-ups or completed referrals in the full file, "predict completed referrals" can't be trained. Unless the course staff confirm that follow-up records will be added, Q4 will use one of the fallbacks from the EDA report: predict the presenting reason from masked notes, or cluster intakes by note embeddings. Runs will be tracked in MLflow.
- **NLP works from the `intake_notes` table.** All 111,000 notes are in a small Parquet table, ready for Spark NLP and embeddings. Embedding notes is the next workload heavy enough to need the cluster.
- **Modeling uses `dim_reason`.** Barrier, referral and prior living situation add no information beyond the reason, so models will use the 10-row reason dimension instead of four separate one-hot fields.

## Figures

*Add the two screenshots here before exporting.*

**Figure 1.** Spark master UI: 3 workers alive, 6 cores, 19.9 GiB (Run 1).

**Figure 2.** Executors tab during the multiLine read: 1 active task out of 6 available cores.
