"""
DSAN 6000 Final Project -- Q3 (Spark NLP) + Q4 (MLlib + MLflow)
NYC Shelter Intake Log, reading the star schema written by spark_cluster_etl.py.

Why these questions (from the EDA + Spark reports):
  * The log has no outcomes (no Followups, no Completed referrals), so Q4 predicts the
    10-class presenting_reason instead.
  * The intake notes are templated and repeat the dropdown values word for word, so a text
    model on the raw note "cheats". The core experiment is therefore a LEAKAGE TEST:
      - structured_only : only fields NOT derived from presenting_reason
      - raw_note        : TF-IDF of the full note           (expected ~100%: leakage)
      - masked_note     : TF-IDF after masking every dropdown value in the note
      - masked_note+struct
    and, for the masked model, which words are still predictive (residual leakage).
  * Q3: LDA topics on the masked notes, and how topics line up with presenting_reason.

Text preprocessing uses Spark NLP (DocumentAssembler > Tokenizer > Normalizer >
StopWordsCleaner > Stemmer > Finisher) and falls back to Spark ML (RegexTokenizer >
StopWordsRemover) if Spark NLP can't be loaded. The backend used is recorded in the results.

Every model is logged to MLflow (params, metrics, figures). Outputs:
  outputs/nlp_ml_out/results.md, metrics.json, figures/*.png ; MLflow runs in mlflow.db

Run on the main EC2 instance (see code/run_nlp_ml.sh):
  python code/nlp_ml_pipeline.py --star-dir data/star
"""
import argparse
import json
import os
import re
import time

SPARK_NLP_PKG = "com.johnsnowlabs.nlp:spark-nlp_2.12:5.5.3"
NON_DERIVED_CATS = ["employment_status_reported", "income_status_reported", "client_goal"]
NON_DERIVED_NUMS = ["age", "reported_housing_instability_days", "follow_up_days"]
DERIVED_TEXT_FIELDS = ["presenting_reason", "primary_barrier", "potential_referral",
                       "prior_living_situation_reported", "household_type"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--star-dir", default="data/star")
    p.add_argument("--out", default="outputs/nlp_ml_out")
    p.add_argument("--mlflow-uri", default="sqlite:///mlflow.db")
    p.add_argument("--experiment", default="nyc-shelters-q3-q4")
    p.add_argument("--sample-frac", type=float, default=None, help="e.g. 0.1 for a quick test")
    p.add_argument("--no-sparknlp", action="store_true", help="force the Spark ML fallback")
    p.add_argument("--vocab", type=int, default=5000)
    p.add_argument("--lda-k", type=int, default=8)
    p.add_argument("--lda-sample", type=int, default=30000, help="notes used to fit LDA")
    p.add_argument("--driver-mem", default="5g")
    p.add_argument("--seed", type=int, default=6000)
    return p.parse_args()


def start_spark(a):
    """Start Spark with the Spark NLP jar; if it can't be downloaded, start without it."""
    from pyspark.sql import SparkSession

    def build(with_nlp):
        b = (SparkSession.builder.appName("nyc-shelters-q3-q4").master("local[*]")
             .config("spark.driver.memory", a.driver_mem)
             .config("spark.sql.shuffle.partitions", "16")
             .config("spark.ui.showConsoleProgress", "false")   # keeps the log plain text
             .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
             .config("spark.kryoserializer.buffer.max", "1000M"))
        if with_nlp:
            b = b.config("spark.jars.packages", SPARK_NLP_PKG)
        return b.getOrCreate()

    nlp_loaded = False
    if not a.no_sparknlp:
        try:
            spark = build(True)
            nlp_loaded = True
        except Exception as e:
            print(f"Could not load Spark NLP jar ({type(e).__name__}); starting without it", flush=True)
            spark = build(False)
    else:
        spark = build(False)
    spark.sparkContext.setLogLevel("ERROR")
    return spark, nlp_loaded


def token_stages(in_col, out_col, use_nlp):
    """Stages that turn a text column into an array<string> of cleaned tokens."""
    if use_nlp:
        from sparknlp.base import DocumentAssembler, Finisher
        from sparknlp.annotator import Tokenizer, Normalizer, StopWordsCleaner, Stemmer
        p = out_col + "_"
        return [
            DocumentAssembler().setInputCol(in_col).setOutputCol(p + "doc"),
            Tokenizer().setInputCols([p + "doc"]).setOutputCol(p + "tok"),
            Normalizer().setInputCols([p + "tok"]).setOutputCol(p + "norm")
                        .setLowercase(True).setCleanupPatterns(["[^a-zA-Z]"]),
            StopWordsCleaner().setInputCols([p + "norm"]).setOutputCol(p + "clean")
                              .setCaseSensitive(False),
            Stemmer().setInputCols([p + "clean"]).setOutputCol(p + "stem"),
            Finisher().setInputCols([p + "stem"]).setOutputCols([out_col])
                      .setOutputAsArray(True).setCleanAnnotations(True),
        ]
    from pyspark.ml.feature import RegexTokenizer, StopWordsRemover
    return [
        RegexTokenizer(inputCol=in_col, outputCol=out_col + "_raw", pattern="[^a-zA-Z]+",
                       toLowercase=True, minTokenLength=2),
        StopWordsRemover(inputCol=out_col + "_raw", outputCol=out_col),
    ]


class Clock:
    def __init__(self):
        self.rows = []

    def __call__(self, name, fn):
        t0 = time.time()
        out = fn()
        s = round(time.time() - t0, 1)
        self.rows.append((name, s))
        print(f"[timer] {name}: {s}s", flush=True)
        return out


def main():
    a = parse_args()
    figdir = os.path.join(a.out, "figures")
    os.makedirs(figdir, exist_ok=True)
    import mlflow
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    spark, nlp_loaded = start_spark(a)
    from pyspark.sql import functions as F
    from pyspark.ml import Pipeline
    from pyspark.ml.feature import (StringIndexer, OneHotEncoder, VectorAssembler,
                                    CountVectorizer, IDF, StandardScaler)
    from pyspark.ml.classification import LogisticRegression, NaiveBayes, RandomForestClassifier
    from pyspark.ml.evaluation import MulticlassClassificationEvaluator
    from pyspark.ml.clustering import LDA
    from pyspark.ml.functions import vector_to_array

    clock = Clock()
    R = {"spark_version": spark.version}
    mlflow.set_tracking_uri(a.mlflow_uri)
    mlflow.set_experiment(a.experiment)

    # ------------------------------------------------------------------ load
    star = a.star_dir.rstrip("/")
    fact = spark.read.parquet(f"{star}/fact_intake")
    dim = spark.read.parquet(f"{star}/dim_reason")
    notes = spark.read.parquet(f"{star}/intake_notes").select("intake_id", "intake_note")
    needs = spark.read.parquet(f"{star}/bridge_need")
    need_list = sorted(r[0] for r in needs.select("need").distinct().collect())
    need_wide = (needs.groupBy("intake_id").pivot("need", need_list).count().na.fill(0))
    for n in need_list:
        need_wide = need_wide.withColumnRenamed(n, "need_" + re.sub(r"\W+", "_", n))
    need_cols = [c for c in need_wide.columns if c.startswith("need_")]

    df = (fact.join(dim, "reason_key").join(notes, "intake_id").join(need_wide, "intake_id", "left")
              .na.fill(0, need_cols))
    if a.sample_frac:
        df = df.sample(fraction=a.sample_frac, seed=a.seed)

    # ------------------------------------------------------------------ masking
    # Mask every structured value the template copies into the note: the four fields that are
    # 1:1 with presenting_reason, plus the immediate-need phrases. The needs are a random 4-of-8
    # draw with ~50% document frequency each, so leaving them in gave LDA nothing but need
    # co-occurrence to find and put them right on the maxDF cut-off.
    values = set(need_list)
    for c in DERIVED_TEXT_FIELDS:
        src = dim if c in dim.columns else fact
        values |= {r[0] for r in src.select(c).distinct().collect() if r[0]}
    values = sorted(values, key=len, reverse=True)
    mask_re = r"(?i)\b(" + "|".join(re.escape(v) for v in values) + r")\b"
    R["masked_phrases"] = values
    # The client's first name opens every note ("Client Blake M., age 41, ..."). Names are random,
    # so any apparent predictiveness is noise -- drop them so the top-term table is readable.
    df = (df.withColumn("note_masked", F.regexp_replace("intake_note", mask_re, " "))
            .withColumn("client_first",
                        F.regexp_extract("intake_note", r"(?i)^\s*Client\s+([A-Za-z]+)", 1)))
    df = (df.withColumn("note_masked",
                        F.when(F.length("client_first") > 1,
                               F.regexp_replace(F.col("note_masked"),
                                                F.concat(F.lit(r"(?i)\b"), F.col("client_first"), F.lit(r"\b")),
                                                F.lit(" ")))
                        .otherwise(F.col("note_masked")))
            .withColumn("reason_in_note",
                        F.expr("instr(lower(intake_note), lower(presenting_reason)) > 0")))

    # tokens for both versions of the note (Spark NLP, or fallback). Spark is lazy, so a Spark NLP
    # problem may only show up when the data is processed: catch both fit and count.
    # household_type and children_count are carried for the baseline calculations only -- they are
    # derived from presenting_reason and are never put into a feature vector.
    keep = ["intake_id", "presenting_reason", "reason_in_note", "tok_raw", "tok_masked",
            "household_type", "children_count"] + NON_DERIVED_CATS + NON_DERIVED_NUMS + need_cols

    def tokenize(use_nlp):
        stages = token_stages("intake_note", "tok_raw", use_nlp) + \
                 token_stages("note_masked", "tok_masked", use_nlp)
        model = Pipeline(stages=stages).fit(df)
        out = model.transform(df).select(*keep).cache()
        return out, out.count()

    use_nlp = nlp_loaded
    try:
        data, n = clock("tokenize all notes" + (" (Spark NLP)" if use_nlp else ""), lambda: tokenize(use_nlp))
    except Exception as e:
        if not use_nlp:
            raise
        print(f"Spark NLP failed ({type(e).__name__}: {str(e)[:300]}); using Spark ML fallback", flush=True)
        use_nlp = False
        data, n = clock("tokenize all notes (fallback)", lambda: tokenize(False))
    R["text_backend"] = "Spark NLP 5.5.3 (Tokenizer, Normalizer, StopWordsCleaner, Stemmer)" if use_nlp \
        else "Spark ML fallback (RegexTokenizer, StopWordsRemover)"
    R["n_rows"] = n

    chk = data.agg(F.avg(F.col("reason_in_note").cast("double")).alias("reason_in_note"),
                   F.avg(F.size("tok_raw")).alias("tok_raw"),
                   F.avg(F.size("tok_masked")).alias("tok_masked")).first()
    R["share_notes_containing_reason"] = round(chk["reason_in_note"], 4)
    R["avg_tokens_raw"] = round(chk["tok_raw"], 1)
    R["avg_tokens_masked"] = round(chk["tok_masked"], 1)

    # ------------------------------------------------------------------ Q4 models
    label_idx = StringIndexer(inputCol="presenting_reason", outputCol="label").fit(data)
    labels = list(label_idx.labels)
    data = label_idx.transform(data)
    train, test = data.randomSplit([0.8, 0.2], seed=a.seed)
    train = train.cache(); test = test.cache()
    R["n_train"], R["n_test"] = train.count(), test.count()

    cat_idx = [StringIndexer(inputCol=c, outputCol=c + "_i", handleInvalid="keep") for c in NON_DERIVED_CATS]
    cat_ohe = OneHotEncoder(inputCols=[c + "_i" for c in NON_DERIVED_CATS],
                            outputCols=[c + "_oh" for c in NON_DERIVED_CATS])
    # age (18-70) and instability days (2-170) sit on a completely different scale from the 0/1
    # one-hot and need columns. Under one L2 penalty that alone left logistic regression behind
    # the random forest on identical features, so standardise the numeric block first.
    num_vec = VectorAssembler(inputCols=NON_DERIVED_NUMS, outputCol="num_raw")
    num_scaler = StandardScaler(inputCol="num_raw", outputCol="num_scaled", withMean=True, withStd=True)
    struct_vec = VectorAssembler(inputCols=[c + "_oh" for c in NON_DERIVED_CATS] + ["num_scaled"] + need_cols,
                                 outputCol="struct")
    struct_stages = cat_idx + [cat_ohe, num_vec, num_scaler, struct_vec]

    def tfidf(tok_col):
        return [CountVectorizer(inputCol=tok_col, outputCol=tok_col + "_tf", vocabSize=a.vocab, minDF=5),
                IDF(inputCol=tok_col + "_tf", outputCol=tok_col + "_tfidf")]

    lr = lambda f: LogisticRegression(featuresCol=f, labelCol="label", maxIter=50, regParam=0.01)
    specs = [
        ("structured_only", "LogisticRegression", struct_stages, lr("struct")),
        ("structured_only", "RandomForest", struct_stages,
         RandomForestClassifier(featuresCol="struct", labelCol="label", numTrees=50, maxDepth=8, seed=a.seed)),
        ("raw_note", "LogisticRegression", tfidf("tok_raw"), lr("tok_raw_tfidf")),
        ("raw_note", "NaiveBayes", tfidf("tok_raw"),
         NaiveBayes(featuresCol="tok_raw_tfidf", labelCol="label")),
        ("masked_note", "LogisticRegression", tfidf("tok_masked"), lr("tok_masked_tfidf")),
        ("masked_note", "NaiveBayes", tfidf("tok_masked"),
         NaiveBayes(featuresCol="tok_masked_tfidf", labelCol="label")),
        ("masked_note+structured", "LogisticRegression",
         tfidf("tok_masked") + struct_stages +
         [VectorAssembler(inputCols=["tok_masked_tfidf", "struct"], outputCol="both")], lr("both")),
    ]
    ev_acc = MulticlassClassificationEvaluator(labelCol="label", metricName="accuracy")
    ev_f1 = MulticlassClassificationEvaluator(labelCol="label", metricName="f1")
    results, fitted = [], {}
    for feats, algo, fstages, model in specs:
        name = f"{feats} | {algo}"
        with mlflow.start_run(run_name=name):
            t0 = time.time()
            pm = Pipeline(stages=fstages + [model]).fit(train)
            fit_s = time.time() - t0
            pred = pm.transform(test).cache()
            acc, f1 = ev_acc.evaluate(pred), ev_f1.evaluate(pred)
            mlflow.log_params({"features": feats, "algorithm": algo, "text_backend": R["text_backend"],
                               "vocab_size": a.vocab, "seed": a.seed, "n_train": R["n_train"],
                               "n_test": R["n_test"], "label": "presenting_reason (10 classes)"})
            mlflow.log_metrics({"accuracy": acc, "f1_weighted": f1, "fit_seconds": fit_s})
            results.append({"features": feats, "algorithm": algo, "accuracy": round(acc, 4),
                            "f1": round(f1, 4), "fit_seconds": round(fit_s, 1)})
            print(f"[model] {name}: acc={acc:.4f} f1={f1:.4f} ({fit_s:.0f}s)", flush=True)
            fitted[name] = (pm, pred)
    R["models"] = results
    R["chance_accuracy"] = round(1 / len(labels), 4)

    # ---- the baselines these accuracies should actually be read against.
    # The cluster ETL measured max 1 distinct household_type per reason, i.e. household_type is
    # 1:1 with the label, so "guess the commonest reason for this household type" is the real
    # yardstick -- not 1/10. The masked notes only reveal whether children are mentioned, which
    # separates the family pair and nothing else, giving a lower ceiling again.
    def best_rule_acc(d, col):
        tot = (d.groupBy(col, "presenting_reason").count()
                .groupBy(col).agg(F.max("count").alias("best"))
                .agg(F.sum("best")).first()[0])
        return round(tot / R["n_rows"], 4)

    data_b = data.withColumn("kids_mentioned", F.col("children_count") > 0)
    R["baseline_chance"] = R["chance_accuracy"]
    R["baseline_household_type_rule"] = best_rule_acc(data_b, "household_type")
    R["masked_text_ceiling"] = best_rule_acc(data_b, "kids_mentioned")
    R["reasons_per_household_type"] = {
        r["household_type"]: {"reasons": int(r["reasons"]), "n": int(r["n"])}
        for r in data.groupBy("household_type")
                     .agg(F.countDistinct("presenting_reason").alias("reasons"),
                          F.count(F.lit(1)).alias("n")).collect()}

    # ---- are the "non-derived" structured fields really independent of the label?
    # structured_only scored well above chance, which should be impossible if these fields were
    # drawn independently of presenting_reason. Measure it instead of assuming it.
    R["non_derived_check"] = {
        c: {"max_distinct_per_reason": int(data.groupBy("presenting_reason")
                                              .agg(F.countDistinct(c).alias("d"))
                                              .agg(F.max("d")).first()[0]),
            "best_rule_accuracy": best_rule_acc(data, c)}
        for c in NON_DERIVED_CATS}
    R["age_by_household_type"] = {
        r["household_type"]: {"min": int(r["lo"]), "max": int(r["hi"]), "mean": round(float(r["mu"]), 1)}
        for r in data.groupBy("household_type").agg(F.min("age").alias("lo"), F.max("age").alias("hi"),
                                                    F.avg("age").alias("mu")).collect()}

    # ---- which structured feature carries that signal (random forest importances)
    rf_pm = fitted["structured_only | RandomForest"][0]
    rf_model = rf_pm.stages[-1]
    try:
        attrs = rf_pm.transform(train.limit(10)).schema["struct"].metadata["ml_attr"]["attrs"]
        fnames = [f"f{i}" for i in range(rf_model.numFeatures)]
        for group in attrs.values():
            for at in group:
                fnames[at["idx"]] = at["name"]
    except Exception:
        fnames = [f"f{i}" for i in range(rf_model.numFeatures)]
    imps = rf_model.featureImportances.toArray()
    R["rf_structured_importances"] = {fnames[i]: round(float(imps[i]), 4)
                                      for i in np.argsort(-imps)[:12] if imps[i] > 0}

    # ---- residual leakage: most predictive words left after masking.
    # Reported with their coefficients: when a class has no signal left the top terms are just
    # whichever common stems happen to sort first, and the magnitudes make that visible.
    pm, pred = fitted["masked_note | LogisticRegression"]
    vocab = pm.stages[0].vocabulary
    coef = pm.stages[-1].coefficientMatrix.toArray()
    top_terms = {labels[i]: [f"{vocab[j]} ({coef[i][j]:+.2f})" for j in np.argsort(-coef[i])[:8]]
                 for i in range(len(labels))}
    R["masked_lr_top_terms"] = top_terms
    R["masked_lr_max_abs_coef"] = {labels[i]: round(float(np.abs(coef[i]).max()), 3)
                                   for i in range(len(labels))}

    # ---- confusion matrix (masked LR)
    cm = (pred.groupBy("label", "prediction").count().toPandas()
              .astype({"label": int, "prediction": int})
              .pivot_table(index="label", columns="prediction", values="count", fill_value=0)
              .reindex(index=range(len(labels)), columns=range(len(labels)), fill_value=0))
    cmn = cm.div(cm.sum(axis=1), axis=0).values
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=8); ax.set_yticklabels(labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cmn[i, j] >= 0.05:
                ax.text(j, i, f"{cmn[i, j]:.0%}", ha="center", va="center", fontsize=7,
                        color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true presenting_reason")
    ax.set_title("Masked-note logistic regression: confusion matrix (row %)")
    fig.colorbar(im, fraction=0.046); fig.tight_layout()
    cm_path = os.path.join(figdir, "fig_q4_confusion_masked.png"); fig.savefig(cm_path, dpi=150); plt.close(fig)

    # ---- model comparison chart
    rd = pd.DataFrame(results)
    rd["model"] = rd["features"] + "\n" + rd["algorithm"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    colors = {"structured_only": "#8c8c8c", "raw_note": "#d62728", "masked_note": "#1f77b4",
              "masked_note+structured": "#2ca02c"}
    ax.bar(range(len(rd)), rd["accuracy"], color=[colors[f] for f in rd["features"]])
    ax.axhline(R["chance_accuracy"], ls="--", color="black", lw=1, label="chance (10%)")
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    for i, v in enumerate(rd["accuracy"]):
        ax.text(i, v + 0.01, f"{v:.1%}", ha="center", fontsize=8)
    ax.set_xticks(range(len(rd))); ax.set_xticklabels(rd["model"], fontsize=7)
    ax.set_ylim(0, 1.08); ax.set_ylabel("test accuracy")
    ax.set_title("Predicting presenting_reason (10 classes): leakage test")
    fig.tight_layout()
    cmp_path = os.path.join(figdir, "fig_q4_model_comparison.png"); fig.savefig(cmp_path, dpi=150); plt.close(fig)

    # ------------------------------------------------------------------ Q3: LDA topics
    with mlflow.start_run(run_name=f"LDA k={a.lda_k} on masked notes"):
        cv = CountVectorizer(inputCol="tok_masked", outputCol="tf_lda", vocabSize=3000, minDF=10,
                             maxDF=0.35).fit(data)  # 0.5 sat exactly on the need phrases' ~50% DF
        lda_data = cv.transform(data).select("presenting_reason", "tf_lda")
        n_fit = min(1.0, a.lda_sample / max(R["n_rows"], 1))
        fit_df = lda_data.sample(fraction=n_fit, seed=a.seed).cache()
        lda = LDA(k=a.lda_k, maxIter=15, featuresCol="tf_lda", seed=a.seed, optimizer="online")
        lda_model = clock("fit LDA", lambda: lda.fit(fit_df))
        lp = lda_model.logPerplexity(fit_df)
        topics = lda_model.describeTopics(10).collect()
        cv_vocab = cv.vocabulary
        R["lda_topics"] = {f"T{r['topic']}": [cv_vocab[i] for i in r["termIndices"]] for r in topics}
        mlflow.log_params({"k": a.lda_k, "maxIter": 15, "vocab": 3000, "maxDF": 0.5, "fit_docs": fit_df.count(),
                           "text_backend": R["text_backend"]})
        mlflow.log_metric("log_perplexity", lp)
        R["lda_log_perplexity"] = round(lp, 4)

        td = (lda_model.transform(lda_data)
              .withColumn("t", vector_to_array("topicDistribution"))
              .groupBy("presenting_reason")
              .agg(*[F.avg(F.col("t")[i]).alias(f"T{i}") for i in range(a.lda_k)])
              .toPandas().set_index("presenting_reason").sort_index())
        R["topic_share_by_reason"] = td.round(3).to_dict(orient="index")
        fig, ax = plt.subplots(figsize=(9, 5.5))
        im = ax.imshow(td.values, cmap="viridis", aspect="auto")
        ax.set_xticks(range(a.lda_k)); ax.set_xticklabels(td.columns)
        ax.set_yticks(range(len(td))); ax.set_yticklabels(td.index, fontsize=8)
        ax.set_title("Average LDA topic share by presenting_reason (masked notes)")
        fig.colorbar(im, fraction=0.046); fig.tight_layout()
        lda_path = os.path.join(figdir, "fig_q3_topics_by_reason.png"); fig.savefig(lda_path, dpi=150); plt.close(fig)
        mlflow.log_artifact(lda_path)

    with mlflow.start_run(run_name="summary figures"):
        mlflow.log_artifact(cm_path); mlflow.log_artifact(cmp_path)

    # ------------------------------------------------------------------ write results
    R["timings"] = clock.rows
    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump(R, f, indent=2, default=str)
    L = ["# Q3 + Q4 results (NLP + MLlib + MLflow)\n",
         f"- Spark {R['spark_version']}, text preprocessing: **{R['text_backend']}**",
         f"- Intakes: {R['n_rows']:,} (train {R['n_train']:,} / test {R['n_test']:,}); "
         f"label = presenting_reason, 10 classes, chance = {R['chance_accuracy']:.0%}",
         f"- Notes that contain their own presenting_reason word for word: "
         f"{R['share_notes_containing_reason']:.1%}",
         f"- Average tokens per note: raw {R['avg_tokens_raw']}, after masking {R['avg_tokens_masked']}",
         f"- Masked phrases ({len(values)}): " + "; ".join(values),
         "", "## Q4: model comparison (test set)", "",
         "| Features | Algorithm | Accuracy | F1 (weighted) | Fit (s) |", "|---|---|---|---|---|"]
    L += [f"| {r['features']} | {r['algorithm']} | {r['accuracy']:.1%} | {r['f1']:.3f} | {r['fit_seconds']} |"
          for r in results]
    L += ["", "### Baselines to read those against", "",
          f"- Chance, 10 balanced classes: **{R['baseline_chance']:.1%}**",
          f"- Guess the commonest reason for the household type (household_type is 1:1 with the "
          f"label): **{R['baseline_household_type_rule']:.1%}**",
          f"- Ceiling for the masked notes, which only reveal whether children are mentioned: "
          f"**{R['masked_text_ceiling']:.1%}**",
          "",
          "Reasons per household type: " +
          "; ".join(f"{k} = {v['reasons']} reason(s), n={v['n']:,}"
                    for k, v in R["reasons_per_household_type"].items()),
          "", "### Are the \"non-derived\" structured fields independent of the label?", "",
          "| field | max distinct per reason | best single-field rule |", "|---|---|---|"]
    L += [f"| {c} | {v['max_distinct_per_reason']} | {v['best_rule_accuracy']:.1%} |"
          for c, v in R["non_derived_check"].items()]
    L += ["", "Age by household type (a band here would make `age` a proxy for the label): " +
          "; ".join(f"{k} {v['min']}-{v['max']} (mean {v['mean']})"
                    for k, v in R["age_by_household_type"].items()),
          "", "### Random forest feature importances (structured_only)", ""]
    L += [f"- {k}: {v}" for k, v in R["rf_structured_importances"].items()]
    L += ["", "## Words still predictive after masking (top 8 per class, masked LR)", "",
          "Coefficients are shown; near-zero values mean the class has no residual signal and the "
          "terms are only whichever stems sort first.", ""]
    L += [f"- **{k}** (max |coef| {R['masked_lr_max_abs_coef'][k]}): {', '.join(v)}"
          for k, v in top_terms.items()]
    L += ["", f"## Q3: LDA topics (k={a.lda_k}, masked notes, words in >50% of notes removed, log perplexity {R['lda_log_perplexity']})", ""]
    L += [f"- **{k}**: {', '.join(v)}" for k, v in R["lda_topics"].items()]
    L += ["", "## Topic share by presenting_reason", "",
          "| reason | " + " | ".join(td.columns) + " |", "|---|" + "---|" * a.lda_k]
    L += [f"| {idx} | " + " | ".join(f"{v:.2f}" for v in row) + " |" for idx, row in td.iterrows()]
    L += ["", "## Timings", ""] + [f"- {n}: {s}s" for n, s in clock.rows]
    text = "\n".join(L) + "\n"
    with open(os.path.join(a.out, "results.md"), "w") as f:
        f.write(text)
    print("\n" + text, flush=True)
    print(f"Done. Results in {a.out}/results.md ; MLflow runs in mlflow.db (mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000)", flush=True)
    spark.stop()


if __name__ == "__main__":
    main()
