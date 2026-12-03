# Cross-validated tuning (MLlib CrossValidator, 3-fold)

Train 88,813 / test 22,187; same split as the main run (seed 6000).

| Model | Best parameters | CV accuracy | Test accuracy | Test F1 | Time (s) |
|---|---|---|---|---|---|
| masked_note · LogisticRegression (CV) | regParam=0.001, elasticNetParam=0.0 | 20.1% | 20.2% | 0.178 | 461.3 |
| structured_only · RandomForest (CV) | numTrees=100, maxDepth=10 | 16.9% | 17.7% | 0.147 | 689.2 |

**masked_note | LogisticRegression (CV)**, every grid point (mean CV accuracy):

- regParam=0.001, elasticNetParam=0.0: 20.1%
- regParam=0.001, elasticNetParam=0.5: 20.0%
- regParam=0.01, elasticNetParam=0.0: 19.9%
- regParam=0.01, elasticNetParam=0.5: 19.8%
- regParam=0.1, elasticNetParam=0.0: 19.9%
- regParam=0.1, elasticNetParam=0.5: 19.7%

**structured_only | RandomForest (CV)**, every grid point (mean CV accuracy):

- numTrees=50, maxDepth=5: 15.0%
- numTrees=50, maxDepth=10: 16.7%
- numTrees=100, maxDepth=5: 15.0%
- numTrees=100, maxDepth=10: 16.9%
