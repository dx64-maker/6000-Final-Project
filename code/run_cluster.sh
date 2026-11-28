#!/usr/bin/env bash
# Run the full-file ETL on the Spark standalone cluster (same setup as HW7).
# Run this on the MASTER (your main EC2 instance), from the repo root:
#
#   bash code/run_cluster.sh s3a://<your-bucket>/nyc-shelters
#
# Optional env vars:
#   SPARK_HOME=~/spark-4.x.y-bin-hadoop3   (auto-detected from ~/spark-*)
#   EXEC_MEM=3g                            (memory per executor; workers have ~8 GB)
#   EXTRA="--skip-multiline"               (extra args for the Python job)
set -euo pipefail
cd "$(dirname "$0")/.."

OUT_S3="${1:?usage: bash code/run_cluster.sh s3a://<your-bucket>/nyc-shelters}"
SPARK_HOME="${SPARK_HOME:-$(ls -d ~/spark-*/ 2>/dev/null | grep -v '\.tgz' | head -1)}"
SPARK_HOME="${SPARK_HOME%/}"
[ -x "$SPARK_HOME/bin/spark-submit" ] || { echo "Spark not found. Set SPARK_HOME=~/spark-<version>"; exit 1; }

MASTER_IP="$(hostname -I | awk '{print $1}')"
# hadoop-aws must match the Hadoop version bundled with this Spark build
HADOOP_VER="$(ls "$SPARK_HOME"/jars/hadoop-client-api-*.jar | sed -E 's/.*hadoop-client-api-(.*)\.jar/\1/')"

echo "Spark home : $SPARK_HOME"
echo "Master     : spark://$MASTER_IP:7077"
echo "hadoop-aws : $HADOOP_VER"
echo "Output     : $OUT_S3"
echo "Master UI  : http://localhost:8080   App UI (while running): http://localhost:4040  (forward the ports in VS Code)"

mkdir -p outputs/cluster_out
export PYSPARK_PYTHON=/usr/bin/python3        # same Python on master and workers
export PYSPARK_DRIVER_PYTHON=/usr/bin/python3

nohup "$SPARK_HOME/bin/spark-submit" \
  --master "spark://$MASTER_IP:7077" \
  --packages "org.apache.hadoop:hadoop-aws:$HADOOP_VER" \
  --executor-memory "${EXEC_MEM:-3g}" \
  --driver-memory 2g \
  code/spark_cluster_etl.py --out-s3 "$OUT_S3" ${EXTRA:-} \
  > outputs/cluster_out/cluster.log 2>&1 &

echo "Started (PID $!). Follow progress with:  grep timer outputs/cluster_out/cluster.log"
