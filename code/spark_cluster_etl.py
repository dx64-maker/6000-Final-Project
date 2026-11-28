"""
DSAN 6000 Final Project -- Results (Spark Cluster Usage)
NYC Shelter Intake Log: full-file ETL on a multi-node Spark cluster, with timings.

What it does (every step is timed):
  1. Reads the raw CSV the "obvious" way (multiLine=True). This can't be split, so it runs as ONE task.
  2. Reads it again in a splittable way: each record starts on a new line with the intake_id prefix
     ("SYN-"), so we split the file on "\\nSYN-" and parse each record with from_csv. This spreads
     the read across every core in the cluster. Both row counts must match.
  3. Full-file counts of contact_type / referral_status / eligibility / program_type
     (checks EDA finding 3: are there any Followups or Completed referrals at all?).
  4. Functional-dependency check: does presenting_reason determine primary_barrier,
     potential_referral, prior living situation and household type? (EDA finding 4)
  5. Cleans the data (drops the Base64 photo column, casts types), runs data-quality assertions,
     and writes Parquet partitioned by year/month to S3.
  6. Benchmarks the same aggregation query on the raw CSV vs the Parquet.
  7. Builds the star schema (fact_intake, dim_reason, dim_date, bridge_need, intake_notes) in S3.
  8. Writes outputs/cluster_out/cluster_report.md + metrics.json on the driver.

Only built-in DataFrame functions are used (no Python UDFs), so the workers don't need any
Python packages installed.

Example (on the master EC2 instance; see code/run_cluster.sh):
  $SPARK_HOME/bin/spark-submit --master spark://<master-private-ip>:7077 \
      --packages org.apache.hadoop:hadoop-aws:<hadoop version> \
      code/spark_cluster_etl.py --out-s3 s3a://<your-bucket>/nyc-shelters
"""
import argparse
import json
import os
import time
from datetime import datetime, timezone

from pyspark.sql import SparkSession, functions as F

COLUMNS = [
    "intake_id", "synthetic_data", "client_display_name", "age", "household_type",
    "children_count", "program_type", "contact_type", "intake_date", "presenting_reason",
    "prior_living_situation_reported", "reported_housing_instability_days",
    "employment_status_reported", "income_status_reported", "primary_barrier",
    "immediate_needs", "potential_referral", "referral_status", "client_goal",
    "follow_up_days", "follow_up_target_date", "housing_eligibility_verified", "staff_role",
    "note_word_count", "intake_note", "intake_photo_b64",
]
CSV_OPTS = {"quote": '"', "escape": '"'}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="s3a://dsan6000-final/nyc-shelters/intake_log.csv")
    p.add_argument("--out-s3", required=True,
                   help="where to write Parquet + star schema, e.g. s3a://my-bucket/nyc-shelters")
    p.add_argument("--report-dir", default="outputs/cluster_out")
    p.add_argument("--record-prefix", default="SYN-",
                   help="every intake_id starts with this; used to split records")
    p.add_argument("--skip-multiline", action="store_true",
                   help="skip the slow single-task multiLine read (step 1)")
    return p.parse_args()


class Timer:
    def __init__(self):
        self.rows = []

    def run(self, name, fn, note=""):
        t0 = time.time()
        out = fn()
        secs = round(time.time() - t0, 2)
        self.rows.append({"step": name, "seconds": secs, "note": note})
        print(f"[timer] {name}: {secs}s {note}", flush=True)
        return out


def path_size_bytes(spark, path):
    jvm = spark._jvm
    hpath = jvm.org.apache.hadoop.fs.Path(path)
    fs = hpath.getFileSystem(spark._jsc.hadoopConfiguration())
    return int(fs.getContentSummary(hpath).getLength())


def count_files(spark, path, suffix=".parquet"):
    jvm = spark._jvm
    hpath = jvm.org.apache.hadoop.fs.Path(path)
    fs = hpath.getFileSystem(spark._jsc.hadoopConfiguration())
    it = fs.listFiles(hpath, True)
    n = 0
    while it.hasNext():
        if it.next().getPath().getName().endswith(suffix):
            n += 1
    return n


def cluster_info(spark):
    sc = spark.sparkContext
    infos = sc._jsc.sc().statusTracker().getExecutorInfos()   # includes the driver
    hosts = sorted({str(i.host()) for i in infos})
    return {
        "executors_incl_driver": len(infos),
        "spark_version": spark.version,
        "master": sc.master,
        "app_id": sc.applicationId,
        "default_parallelism": sc.defaultParallelism,
        "distinct_hosts": len(hosts),
        "hosts": hosts,
        "executor_memory": sc.getConf().get("spark.executor.memory", "default (1g)"),
    }


def read_splittable(spark, path, prefix):
    """Split the file on '\\n<prefix>' so Hadoop can cut it into ~128 MB pieces."""
    raw = spark.read.option("lineSep", "\n" + prefix).text(path)
    recs = (raw.where(~F.col("value").startswith("intake_id,"))      # header chunk
               .withColumn("value", F.regexp_replace(F.concat(F.lit(prefix), F.col("value")),
                                                    r"\r?\n$", "")))
    ddl = ", ".join(f"`{c}` STRING" for c in COLUMNS)
    parsed = recs.select(F.from_csv("value", ddl, CSV_OPTS).alias("r")).select("r.*")
    return raw, parsed


def read_multiline(spark, path):
    return (spark.read.option("header", True).option("multiLine", True)
            .options(**CSV_OPTS).csv(path))


def clean(df):
    to_bool = lambda c: F.lower(F.col(c)) == F.lit("true")
    out = (df.drop("intake_photo_b64")
             .withColumn("synthetic_data", to_bool("synthetic_data"))
             .withColumn("housing_eligibility_verified", to_bool("housing_eligibility_verified"))
             .withColumn("intake_date", F.to_date("intake_date", "yyyy-MM-dd"))
             .withColumn("follow_up_target_date", F.to_date("follow_up_target_date", "yyyy-MM-dd")))
    for c in ["age", "children_count", "reported_housing_instability_days",
              "follow_up_days", "note_word_count"]:
        out = out.withColumn(c, F.col(c).cast("int"))
    return (out.withColumn("year", F.year("intake_date"))
               .withColumn("month", F.month("intake_date")))


def value_counts(df, col):
    return [(r[0], r[1]) for r in df.groupBy(col).count().orderBy(F.desc("count")).collect()]


def bench_query(df):
    """The same aggregation run against CSV and Parquet."""
    return (df.groupBy("presenting_reason", "household_type")
              .agg(F.count("*").alias("n"),
                   F.avg(F.col("reported_housing_instability_days").cast("double")).alias("avg_days"))
              .collect())


def main():
    a = parse_args()
    os.makedirs(a.report_dir, exist_ok=True)
    spark = SparkSession.builder.appName("nyc-shelters-cluster-etl").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    T = Timer()
    m = {"started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         "input": a.input, "out_s3": a.out_s3}
    m["raw_csv_bytes"] = T.run("size of raw CSV", lambda: path_size_bytes(spark, a.input))

    # ---- 1. multiLine read (one task) ----
    if not a.skip_multiline:
        ml = read_multiline(spark, a.input)
        m["multiline_partitions"] = ml.rdd.getNumPartitions()
        m["multiline_rows"] = T.run("1. count rows, multiLine CSV read",
                                    lambda: ml.count(), f"{m['multiline_partitions']} partition(s)")

    # ---- 2. splittable read ----
    raw_txt, sp = read_splittable(spark, a.input, a.record_prefix)
    m["split_partitions"] = raw_txt.rdd.getNumPartitions()
    m["split_rows"] = T.run("2. count rows, splittable read",
                            lambda: sp.count(), f"{m['split_partitions']} partitions")
    m["split_rows_bad_parse"] = T.run(
        "2b. rows that failed to parse (null intake_note / bad id)",
        lambda: sp.where(F.col("intake_note").isNull() |
                         ~F.col("intake_id").startswith(a.record_prefix)).count())
    if "multiline_rows" in m:
        m["row_counts_match"] = m["multiline_rows"] == m["split_rows"]
        if not m["row_counts_match"]:
            print("WARNING: row counts differ between the two readers; "
                  "use the multiLine result as ground truth.", flush=True)

    # ---- 5 (first). clean + cache the small version (no photos) ----
    df = clean(sp).cache()
    T.run("5a. clean + cache (photo column dropped)", lambda: df.count())

    # ---- 3. full-file outcome counts ----
    m["full_counts"] = T.run("3. full-file outcome counts", lambda: {
        c: value_counts(df, c) for c in
        ["contact_type", "referral_status", "housing_eligibility_verified", "program_type",
         "household_type", "presenting_reason"]})

    # ---- 4. functional dependency check ----
    def fd():
        res = {}
        for c in ["primary_barrier", "potential_referral", "prior_living_situation_reported",
                  "household_type"]:
            res[c] = df.groupBy("presenting_reason").agg(
                F.countDistinct(c).alias("k")).agg(F.max("k")).first()[0]
        return res
    m["fd_max_distinct_per_reason"] = T.run("4. does presenting_reason determine other fields?", fd)

    # ---- data-quality assertions ----
    words = F.size(F.split(F.trim(F.col("intake_note")), r"\s+"))
    m["dq"] = T.run("5b. data-quality checks", lambda: df.agg(
        F.count("*").alias("rows"),
        F.countDistinct("intake_id").alias("distinct_ids"),
        F.sum(F.col("intake_date").isNull().cast("int")).alias("bad_intake_date"),
        F.sum(((F.col("age") < 0) | (F.col("age") > 110)).cast("int")).alias("age_out_of_range"),
        F.sum((F.datediff("follow_up_target_date", "intake_date") != F.col("follow_up_days"))
              .cast("int")).alias("followup_days_mismatch"),
        F.sum((F.abs(words - F.col("note_word_count")) > 2).cast("int")).alias("word_count_mismatch"),
        F.sum((~F.col("synthetic_data")).cast("int")).alias("not_synthetic"),
    ).first().asDict())

    # ---- 5c. write Parquet staging layer ----
    pq_path = a.out_s3.rstrip("/") + "/parquet/intakes"
    T.run("5c. write Parquet (partitioned by year/month)", lambda: (
        df.repartition("year", "month").write.mode("overwrite")
          .partitionBy("year", "month").parquet(pq_path)))
    m["parquet_bytes"] = path_size_bytes(spark, pq_path)
    m["parquet_files"] = count_files(spark, pq_path)

    # ---- 6. benchmark: same query on CSV vs Parquet (no cache) ----
    df.unpersist()
    _, sp_fresh = read_splittable(spark, a.input, a.record_prefix)
    T.run("6a. aggregation query on raw CSV (splittable read)", lambda: bench_query(sp_fresh))
    pq = spark.read.parquet(pq_path)
    m["parquet_read_partitions"] = pq.rdd.getNumPartitions()
    T.run("6b. same query on Parquet", lambda: bench_query(pq))
    T.run("6c. one month only on Parquet (partition pruning)",
          lambda: pq.where((F.col("year") == 2026) & (F.col("month") == 6)).count())

    # ---- 7. star schema ----
    star = a.out_s3.rstrip("/") + "/star"
    reason_cols = ["presenting_reason", "primary_barrier", "potential_referral",
                   "prior_living_situation_reported"]
    keyed = pq.withColumn("reason_key", F.xxhash64(*reason_cols)) \
              .withColumn("date_key", F.date_format("intake_date", "yyyyMMdd").cast("int"))

    def build_star():
        dim_reason = keyed.select("reason_key", *reason_cols).distinct()
        dim_date = (keyed.select("date_key", "intake_date").distinct()
                    .withColumn("year", F.year("intake_date"))
                    .withColumn("month", F.month("intake_date"))
                    .withColumn("day_of_week", F.date_format("intake_date", "E")))
        fact = keyed.select(
            "intake_id", "date_key", "reason_key", "household_type", "program_type", "contact_type",
            "age", "children_count", "reported_housing_instability_days",
            "employment_status_reported", "income_status_reported", "client_goal",
            "referral_status", "follow_up_days", "follow_up_target_date",
            "housing_eligibility_verified", "note_word_count", "year", "month")
        bridge = (keyed.select("intake_id", F.explode(F.split("immediate_needs", ";")).alias("need"))
                  .withColumn("need", F.trim("need")).where(F.col("need") != ""))
        notes = keyed.select("intake_id", "intake_note", "note_word_count")
        counts = {}
        for name, d in [("dim_reason", dim_reason), ("dim_date", dim_date),
                        ("fact_intake", fact), ("bridge_need", bridge), ("intake_notes", notes)]:
            writer = d.write.mode("overwrite")
            if name == "fact_intake":
                writer = writer.partitionBy("year", "month")
            writer.parquet(f"{star}/{name}")
            counts[name] = spark.read.parquet(f"{star}/{name}").count()
        return counts
    m["star_row_counts"] = T.run("7. build + write star schema", build_star)

    # ---- 8. report ----
    m["cluster"] = cluster_info(spark)   # measured at the end, once all executors have registered
    m["timings"] = T.rows
    m["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with open(os.path.join(a.report_dir, "metrics.json"), "w") as f:
        json.dump(m, f, indent=2, default=str)

    gb = lambda b: f"{b / 1024**3:.2f} GiB" if b >= 1024**3 else f"{b / 1024**2:.1f} MiB"
    L = ["# Spark cluster run: summary\n",
         f"- Started {m['started_utc']}, finished {m['finished_utc']} (UTC)",
         f"- Spark {m['cluster']['spark_version']}, master `{m['cluster']['master']}`, "
         f"app `{m['cluster']['app_id']}`",
         f"- Executors incl. driver: {m['cluster']['executors_incl_driver']} on "
         f"{m['cluster']['distinct_hosts']} hosts {m['cluster']['hosts']}; total cores (default parallelism): "
         f"{m['cluster']['default_parallelism']}",
         f"- Raw CSV: {gb(m['raw_csv_bytes'])}; Parquet (no photos): {gb(m['parquet_bytes'])} "
         f"in {m['parquet_files']} files",
         f"- Rows: multiLine read = {m.get('multiline_rows', 'skipped')} "
         f"({m.get('multiline_partitions', '-')} partition), splittable read = {m['split_rows']} "
         f"({m['split_partitions']} partitions), parse failures = {m['split_rows_bad_parse']}",
         "", "## Timings", "", "| Step | Seconds | Note |", "|---|---|---|"]
    L += [f"| {r['step']} | {r['seconds']} | {r['note']} |" for r in T.rows]
    L += ["", "## Full-file counts", ""]
    for c, vals in m["full_counts"].items():
        L.append(f"- **{c}**: " + "; ".join(f"{v} = {n:,}" for v, n in vals))
    L += ["", "## Does presenting_reason determine the other fields?",
          "(max number of distinct values per reason; 1 = fully determined)", ""]
    L += [f"- {c}: {k}" for c, k in m["fd_max_distinct_per_reason"].items()]
    L += ["", "## Data-quality checks", ""] + [f"- {k}: {v:,}" for k, v in m["dq"].items()]
    L += ["", "## Star schema row counts", ""] + [f"- {k}: {v:,}" for k, v in m["star_row_counts"].items()]
    L += ["", f"Parquet read partitions: {m['parquet_read_partitions']}"]
    text = "\n".join(L) + "\n"
    with open(os.path.join(a.report_dir, "cluster_report.md"), "w") as f:
        f.write(text)
    print("\n" + text, flush=True)
    print(f"Done. Report in {a.report_dir}/cluster_report.md", flush=True)
    spark.stop()


if __name__ == "__main__":
    main()
