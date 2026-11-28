#!/usr/bin/env bash
# Turn a fresh Ubuntu EC2 instance into a Spark WORKER for the cluster (same steps as HW7).
# Paste into each worker's terminal (EC2 Console -> Connect), after filling in the two values:
#
#   SPARK_DIR=spark-4.x.y-bin-hadoop3   # the folder name in ~ on your MASTER (run: ls ~ | grep spark)
#   MASTER_IP=172.31.xx.xx               # the MASTER's private IP (run on master: hostname -I)
#   curl -s https://raw.githubusercontent.com/dx64-maker/6000-Final-Project/main/code/worker_setup.sh | \
#     SPARK_DIR=$SPARK_DIR MASTER_IP=$MASTER_IP bash
set -euo pipefail
: "${SPARK_DIR:?set SPARK_DIR, e.g. spark-4.0.1-bin-hadoop3}"
: "${MASTER_IP:?set MASTER_IP to the private IP of the master}"
VER="${SPARK_DIR#spark-}"; VER="${VER%%-bin-*}"

sudo apt-get update -qq
sudo apt-get install -y -qq openjdk-21-jre-headless python3 > /dev/null
cd ~
if [ ! -d "$SPARK_DIR" ]; then
  wget -q "https://archive.apache.org/dist/spark/spark-$VER/$SPARK_DIR.tgz"
  tar -xzf "$SPARK_DIR.tgz"
fi
export PYSPARK_PYTHON=/usr/bin/python3
"$HOME/$SPARK_DIR/sbin/start-worker.sh" "spark://$MASTER_IP:7077"
echo "Worker started. Check the master UI (port 8080) for it."
