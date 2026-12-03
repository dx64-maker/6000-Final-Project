#!/usr/bin/env bash
# Q3 + Q4: Spark NLP + MLlib + MLflow on the star schema. Runs on the MAIN EC2 instance only
# (no workers needed: the data is 22.6 MB). From the repo root:
#
#   bash code/run_nlp_ml.sh                      # uses s3://dsan6000-dx64-final/nyc-shelters
#   bash code/run_nlp_ml.sh s3://<bucket>/<prefix>
set -euo pipefail
cd "$(dirname "$0")/.."
SRC="${1:-s3://dsan6000-dx64-final/nyc-shelters}"
OUT=outputs/nlp_ml_out

if pgrep -f nlp_ml_pipeline.py > /dev/null; then
  echo "Already running (check: tail $OUT/run.log). Not starting a second copy."; exit 1
fi

# Free memory: the standalone Spark master/worker daemons from the cluster run aren't needed.
pkill -f org.apache.spark.deploy.master.Master 2>/dev/null || true
pkill -f org.apache.spark.deploy.worker.Worker 2>/dev/null || true

echo "1/3 Downloading star schema from $SRC/star/ ..."
mkdir -p data/star "$OUT"
aws s3 sync "$SRC/star/" data/star/ --only-show-errors
du -sh data/star

echo "2/3 Installing Spark NLP + MLflow into .venv ..."
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install -q "pyspark==3.5.3" "spark-nlp==5.5.3" mlflow "pandas<3" pyarrow matplotlib setuptools

echo "3/3 Starting the job in the background ..."
export MLFLOW_DISABLE_AGENT_HINT=1
nohup python code/nlp_ml_pipeline.py --star-dir data/star --out "$OUT" > "$OUT/run.log" 2>&1 &
echo "Started (PID $!). Follow progress with:  grep -E '\[timer\]|\[model\]|Spark NLP|Done' $OUT/run.log"
