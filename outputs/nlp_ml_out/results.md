# Q3 + Q4 results (NLP + MLlib + MLflow)

- Spark 3.5.3, text preprocessing: **Spark NLP 5.5.3 (Tokenizer, Normalizer, StopWordsCleaner, Stemmer)**
- Intakes: 111,000 (train 88,813 / test 22,187); label = presenting_reason, 10 classes, chance = 10%
- Notes that contain their own presenting_reason word for word: 100.0%
- Average tokens per note: raw 183.7, after masking 170.6
- Masked phrases (39): Medical-related income interruption; Insufficient income and childcare; Domestic violence safety concern; Childcare and rent affordability; community healthcare navigation; benefits and childcare referral; confidential advocacy referral; Long-term housing instability; Income and healthcare access; coordinated entry assessment; Safety and financial access; family housing navigation; No stable housing option; Leaving unsafe residence; youth workforce program; Limited rental history; housing search support; Relationship breakdown; Limited local support; Employment and income; Family with children; Staying with friends; Housing availability; Staying with family; Family housing loss; employment services; Reduced work hours; housing navigation; benefits screening; Recent relocation; Emergency shelter; Low fixed income; Lease nonrenewal; Temporary motel; Family conflict; Single adult; Unsheltered; Young adult; Job loss

## Q4: model comparison (test set)

| Features | Algorithm | Accuracy | F1 (weighted) | Fit (s) |
|---|---|---|---|---|
| structured_only | LogisticRegression | 12.3% | 0.104 | 16.2 |
| structured_only | RandomForest | 16.3% | 0.130 | 50.2 |
| raw_note | LogisticRegression | 100.0% | 1.000 | 58.4 |
| raw_note | NaiveBayes | 99.8% | 0.998 | 21.4 |
| masked_note | LogisticRegression | 20.3% | 0.202 | 56.0 |
| masked_note | NaiveBayes | 20.3% | 0.168 | 18.1 |
| masked_note+structured | LogisticRegression | 20.4% | 0.202 | 62.7 |

## Words still predictive after masking (top 8 per class, masked LR)

- **Domestic violence safety concern**: option, meal, p, cloth, b, l, r, j
- **Family conflict**: unemploi, blake, casei, p, skyler, drew, cameron, b
- **Family housing loss**: includ, children, minor, cloth, temporari, sam, averi, taylor
- **Job loss**: rather, help, outcom, stai, subsequ, time, barrier, encourag
- **Lease nonrenewal**: rather, help, outcom, stai, subsequ, time, barrier, encourag
- **Long-term housing instability**: option, help, outcom, stai, subsequ, time, barrier, encourag
- **Medical-related income interruption**: rather, help, outcom, stai, subsequ, time, barrier, encourag
- **Recent relocation**: rather, help, outcom, stai, subsequ, time, barrier, encourag
- **Reduced work hours**: includ, children, minor, option, m, unemploi, irregular, public
- **Relationship breakdown**: option, transport, sam, suppli, hygien, robin, harper, jami

## Q3: LDA topics (k=8, masked notes, words in >50% of notes removed, log perplexity 3.9648)

- **T0**: expect, procedur, sustain, obtain, transport, laundri, suppli, replac, identif, unemploi
- **T1**: secur, stabl, voluntari, identif, replac, laundri, suppli, transport, earn, limit
- **T2**: work, current, suppli, laundri, identif, replac, transport, expect, procedur, public
- **T3**: stabl, secur, parttim, replac, identif, expect, l, procedur, suppli, laundri
- **T4**: identif, replac, screen, laundri, voluntari, suppli, transport, afford, safe, children
- **T5**: inform, note, stabl, current, encount, specif, question, appropri, necess, provid
- **T6**: stabl, secur, procedur, expect, children, minor, laundri, transport, suppli, parttim
- **T7**: stabl, secur, transport, inform, identif, replac, laundri, obtain, procedur, unemploi

## Topic share by presenting_reason

| reason | T0 | T1 | T2 | T3 | T4 | T5 | T6 | T7 |
|---|---|---|---|---|---|---|---|---|
| Domestic violence safety concern | 0.26 | 0.20 | 0.19 | 0.01 | 0.26 | 0.02 | 0.06 | 0.01 |
| Family conflict | 0.27 | 0.20 | 0.18 | 0.01 | 0.26 | 0.02 | 0.06 | 0.01 |
| Family housing loss | 0.22 | 0.05 | 0.11 | 0.01 | 0.37 | 0.02 | 0.22 | 0.01 |
| Job loss | 0.26 | 0.20 | 0.18 | 0.01 | 0.25 | 0.02 | 0.06 | 0.01 |
| Lease nonrenewal | 0.27 | 0.20 | 0.18 | 0.01 | 0.25 | 0.02 | 0.06 | 0.01 |
| Long-term housing instability | 0.27 | 0.20 | 0.18 | 0.01 | 0.26 | 0.02 | 0.06 | 0.01 |
| Medical-related income interruption | 0.27 | 0.19 | 0.18 | 0.01 | 0.25 | 0.02 | 0.06 | 0.01 |
| Recent relocation | 0.27 | 0.20 | 0.18 | 0.01 | 0.26 | 0.02 | 0.06 | 0.01 |
| Reduced work hours | 0.22 | 0.05 | 0.11 | 0.01 | 0.37 | 0.02 | 0.22 | 0.01 |
| Relationship breakdown | 0.27 | 0.19 | 0.18 | 0.01 | 0.26 | 0.02 | 0.06 | 0.01 |

## Timings

- tokenize all notes (Spark NLP): 1139.3s
- fit LDA: 14.1s
