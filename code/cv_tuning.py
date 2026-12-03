"""
DSAN 6000 Final Project -- ML: hyperparameter tuning with MLlib CrossValidator (3-fold).

Tunes the two models whose result we report:
  * masked_note | LogisticRegression : regParam x elasticNetParam
  * structured_only | RandomForest   : numTrees x maxDepth
on the same 80/20 split (seed 6000) as nlp_ml_pipeline.py, then scores the best model once
on the held-out test set. Everything is logged to MLflow (experiment nyc-shelters-q3-q4).

For speed, text is tokenized with Spark ML (RegexTokenizer + StopWordsRemover); the main
pipeline used Spark NLP (19 min on 2 cores). The masking (dropdown phrases, immediate-need
phrases and the client's first name) is kept identical to nlp_ml_pipeline.py.

Run on the main EC2 instance, from the repo root (data/star is already there):
  source .venv/bin/activate && python code/cv_tuning.py
"""
import argparse, json, os, time
import nlp_ml_pipeline as P   # same folder: reuse masking and the token stages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--star-dir", default="data/star")
    ap.add_argument("--out", default="outputs/nlp_ml_out")
    ap.add_argument("--mlflow-uri", default="sqlite:///mlflow.db")
    ap.add_argument("--sample-frac", type=float, default=None)
    ap.add_argument("--seed", type=int, default=6000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    import mlflow, re
    from pyspark.sql import SparkSession, functions as F
    from pyspark.ml import Pipeline
    from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, CountVectorizer, IDF, StandardScaler
    from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
    from pyspark.ml.evaluation import MulticlassClassificationEvaluator
    from pyspark.ml.tuning import CrossValidator, ParamGridBuilder

    spark = (SparkSession.builder.appName("nyc-shelters-cv").master("local[*]")
             .config("spark.driver.memory", "5g").config("spark.sql.shuffle.partitions", "16")
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    mlflow.set_tracking_uri(a.mlflow_uri)
    mlflow.set_experiment("nyc-shelters-q3-q4")

    # ---- same data prep as nlp_ml_pipeline.py
    star = a.star_dir.rstrip("/")
    fact = spark.read.parquet(f"{star}/fact_intake"); dim = spark.read.parquet(f"{star}/dim_reason")
    notes = spark.read.parquet(f"{star}/intake_notes").select("intake_id", "intake_note")
    needs = spark.read.parquet(f"{star}/bridge_need")
    need_list = sorted(r[0] for r in needs.select("need").distinct().collect())
    need_wide = needs.groupBy("intake_id").pivot("need", need_list).count().na.fill(0)
    for n in need_list:
        need_wide = need_wide.withColumnRenamed(n, "need_" + re.sub(r"\W+", "_", n))
    need_cols = [c for c in need_wide.columns if c.startswith("need_")]
    df = fact.join(dim, "reason_key").join(notes, "intake_id").join(need_wide, "intake_id", "left").na.fill(0, need_cols)
    if a.sample_frac:
        df = df.sample(fraction=a.sample_frac, seed=a.seed)
    # Must stay identical to the masking in nlp_ml_pipeline.py, or the tuned model is being
    # scored on a different feature space than the one the report compares it against.
    values = set(need_list)
    for c in P.DERIVED_TEXT_FIELDS:
        src = dim if c in dim.columns else fact
        values |= {r[0] for r in src.select(c).distinct().collect() if r[0]}
    values = sorted(values, key=len, reverse=True)
    mask_re = r"(?i)\b(" + "|".join(re.escape(v) for v in values) + r")\b"
    df = (df.withColumn("note_masked", F.regexp_replace("intake_note", mask_re, " "))
            .withColumn("client_first",
                        F.regexp_extract("intake_note", r"(?i)^\s*Client\s+([A-Za-z]+)", 1)))
    df = df.withColumn("note_masked",
                       F.when(F.length("client_first") > 1,
                              F.regexp_replace(F.col("note_masked"),
                                               F.concat(F.lit(r"(?i)\b"), F.col("client_first"), F.lit(r"\b")),
                                               F.lit(" ")))
                       .otherwise(F.col("note_masked")))
    tok = Pipeline(stages=P.token_stages("note_masked", "tok_masked", False)).fit(df)
    data = tok.transform(df).select("presenting_reason", "tok_masked", *P.NON_DERIVED_CATS,
                                    *P.NON_DERIVED_NUMS, *need_cols)
    data = StringIndexer(inputCol="presenting_reason", outputCol="label").fit(data).transform(data)
    train, test = data.randomSplit([0.8, 0.2], seed=a.seed)
    train, test = train.cache(), test.cache()
    n_train, n_test = train.count(), test.count()
    print(f"[data] train {n_train:,} / test {n_test:,}", flush=True)

    ev = MulticlassClassificationEvaluator(labelCol="label", metricName="accuracy")
    ev_f1 = MulticlassClassificationEvaluator(labelCol="label", metricName="f1")
    cat_stages = [StringIndexer(inputCol=c, outputCol=c + "_i", handleInvalid="keep") for c in P.NON_DERIVED_CATS] + \
        [OneHotEncoder(inputCols=[c + "_i" for c in P.NON_DERIVED_CATS], outputCols=[c + "_oh" for c in P.NON_DERIVED_CATS]),
         VectorAssembler(inputCols=P.NON_DERIVED_NUMS, outputCol="num_raw"),
         StandardScaler(inputCol="num_raw", outputCol="num_scaled", withMean=True, withStd=True),
         VectorAssembler(inputCols=[c + "_oh" for c in P.NON_DERIVED_CATS] + ["num_scaled"] + need_cols,
                         outputCol="struct")]

    lr = LogisticRegression(featuresCol="tfidf", labelCol="label", maxIter=50)
    rf = RandomForestClassifier(featuresCol="struct", labelCol="label", seed=a.seed)
    specs = [
        ("masked_note | LogisticRegression (CV)",
         [CountVectorizer(inputCol="tok_masked", outputCol="tf", vocabSize=5000, minDF=5),
          IDF(inputCol="tf", outputCol="tfidf")], lr,
         ParamGridBuilder().addGrid(lr.regParam, [0.001, 0.01, 0.1]).addGrid(lr.elasticNetParam, [0.0, 0.5]).build()),
        ("structured_only | RandomForest (CV)", cat_stages, rf,
         ParamGridBuilder().addGrid(rf.numTrees, [50, 100]).addGrid(rf.maxDepth, [5, 10]).build()),
    ]
    rows = []
    for name, stages, est, grid in specs:
        # feature stages are fitted once on train (no labels used), the CV tunes only the model
        feats = Pipeline(stages=stages).fit(train)
        tr, te = feats.transform(train).cache(), feats.transform(test).cache()
        cv = CrossValidator(estimator=est, estimatorParamMaps=grid, evaluator=ev, numFolds=3,
                            parallelism=2, seed=a.seed)
        with mlflow.start_run(run_name=name):
            t0 = time.time()
            cvm = cv.fit(tr)
            secs = time.time() - t0
            best_i = max(range(len(grid)), key=lambda i: cvm.avgMetrics[i])
            best = {p.name: v for p, v in grid[best_i].items()}
            pred = cvm.bestModel.transform(te)
            acc, f1 = ev.evaluate(pred), ev_f1.evaluate(pred)
            grid_res = [({p.name: v for p, v in g.items()}, round(m, 4)) for g, m in zip(grid, cvm.avgMetrics)]
            mlflow.log_params({"features": name.split(" | ")[0], "algorithm": name.split(" | ")[1],
                               "tuning": "CrossValidator 3-fold", "grid_size": len(grid),
                               "text_backend": "Spark ML (RegexTokenizer, StopWordsRemover)",
                               **{f"best_{k}": v for k, v in best.items()}})
            mlflow.log_metrics({"accuracy": acc, "f1_weighted": f1, "cv_best_accuracy": cvm.avgMetrics[best_i],
                                "fit_seconds": secs})
            print(f"[cv] {name}: best {best} cv_acc={cvm.avgMetrics[best_i]:.4f} test_acc={acc:.4f} ({secs:.0f}s)", flush=True)
            rows.append({"model": name, "best_params": best, "cv_accuracy": round(cvm.avgMetrics[best_i], 4),
                         "test_accuracy": round(acc, 4), "test_f1": round(f1, 4), "seconds": round(secs, 1),
                         "grid": grid_res})

    json.dump(rows, open(os.path.join(a.out, "cv_results.json"), "w"), indent=2, default=str)
    L = ["# Cross-validated tuning (MLlib CrossValidator, 3-fold)\n",
         f"Train {n_train:,} / test {n_test:,}; same split as the main run (seed {a.seed}).\n",
         "| Model | Best parameters | CV accuracy | Test accuracy | Test F1 | Time (s) |", "|---|---|---|---|---|---|"]
    L += [f"| {r['model'].replace(' | ', ' · ')} | {', '.join(f'{k}={v}' for k, v in r['best_params'].items())} | {r['cv_accuracy']:.1%} | "
          f"{r['test_accuracy']:.1%} | {r['test_f1']:.3f} | {r['seconds']} |" for r in rows]
    for r in rows:
        L += ["", f"**{r['model']}**, every grid point (mean CV accuracy):", ""]
        L += [f"- {', '.join(f'{k}={v}' for k, v in g.items())}: {m:.1%}" for g, m in r["grid"]]
    text = "\n".join(L) + "\n"
    open(os.path.join(a.out, "cv_results.md"), "w").write(text)
    print("\n" + text + f"\nDone. Results in {a.out}/cv_results.md", flush=True)
    spark.stop()


if __name__ == "__main__":
    main()
