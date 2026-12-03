# Q3 + Q4 results (NLP + MLlib + MLflow)

- Spark 3.5.3, text preprocessing: **Spark NLP 5.5.3 (Tokenizer, Normalizer, StopWordsCleaner, Stemmer)**
- Intakes: 111,000 (train 88,813 / test 22,187); label = presenting_reason, 10 classes, chance = 10%
- Notes that contain their own presenting_reason word for word: 100.0%
- Average tokens per note: raw 183.7, after masking 163.6
- Masked phrases (46): Medical-related income interruption; Insufficient income and childcare; Childcare and rent affordability; Domestic violence safety concern; community healthcare navigation; benefits and childcare referral; confidential advocacy referral; Long-term housing instability; Income and healthcare access; coordinated entry assessment; Safety and financial access; identification replacement; transportation assistance; family housing navigation; No stable housing option; Leaving unsafe residence; youth workforce program; Limited rental history; housing search support; Relationship breakdown; Employment and income; Limited local support; Family with children; Housing availability; Staying with friends; Family housing loss; Staying with family; employment services; Reduced work hours; housing navigation; benefits screening; Recent relocation; Emergency shelter; Lease nonrenewal; hygiene supplies; Low fixed income; Temporary motel; Family conflict; laundry access; phone access; Single adult; Young adult; Unsheltered; clothing; Job loss; meals

## Q4: model comparison (test set)

| Features | Algorithm | Accuracy | F1 (weighted) | Fit (s) |
|---|---|---|---|---|
| structured_only | LogisticRegression | 12.3% | 0.104 | 19.1 |
| structured_only | RandomForest | 16.3% | 0.130 | 49.5 |
| raw_note | LogisticRegression | 100.0% | 1.000 | 57.9 |
| raw_note | NaiveBayes | 99.8% | 0.998 | 21.7 |
| masked_note | LogisticRegression | 20.0% | 0.194 | 54.6 |
| masked_note | NaiveBayes | 20.1% | 0.149 | 19.1 |
| masked_note+structured | LogisticRegression | 20.1% | 0.198 | 61.4 |

### Baselines to read those against

- Chance, 10 balanced classes: **10.0%**
- Guess the commonest reason for the household type (household_type is 1:1 with the label): **30.0%**
- Ceiling for the masked notes, which only reveal whether children are mentioned: **20.0%**

Reasons per household type: Single adult = 7 reason(s), n=77,700; Young adult = 1 reason(s), n=11,100; Family with children = 2 reason(s), n=22,200

### Are the "non-derived" structured fields independent of the label?

| field | max distinct per reason | best single-field rule |
|---|---|---|
| employment_status_reported | 4 | 10.3% |
| income_status_reported | 4 | 10.3% |
| client_goal | 4 | 10.3% |

Age by household type (a band here would make `age` a proxy for the label): Single adult 18-70 (mean 44.1); Young adult 18-70 (mean 44.0); Family with children 23-48 (mean 35.5)

### Random forest feature importances (structured_only)

- num_scaled_0: 0.6651
- num_scaled_1: 0.0636
- num_scaled_2: 0.0299
- need_benefits_screening: 0.016
- need_hygiene_supplies: 0.0158
- need_transportation_assistance: 0.0158
- need_identification_replacement: 0.0148
- need_clothing: 0.0148
- need_phone_access: 0.0143
- need_meals: 0.014
- need_laundry_access: 0.0139
- employment_status_reported_oh_Not currently working: 0.0113

## Words still predictive after masking (top 8 per class, masked LR)

Coefficients are shown; near-zero values mean the class has no residual signal and the terms are only whichever stems sort first.

- **Domestic violence safety concern** (max |coef| 17.099): option (+0.12), p (+0.04), b (+0.03), l (+0.03), r (+0.02), j (+0.02), m (+0.02), d (+0.02)
- **Family conflict** (max |coef| 19.08): unemploi (+0.03), p (+0.02), b (+0.01), limit (+0.01), earn (+0.01), voluntari (+0.01), k (+0.00), sustain (+0.00)
- **Family housing loss** (max |coef| 59.14): includ (+59.14), children (+1.83), minor (+1.83), temporari (+0.03), secur (+0.01), stabl (+0.01), r (+0.00), sustain (+0.00)
- **Job loss** (max |coef| 16.033): help (+0.26), outcom (+0.26), rather (+0.26), barrier (+0.26), entri (+0.26), encourag (+0.26), stai (+0.26), time (+0.26)
- **Lease nonrenewal** (max |coef| 16.602): help (+0.17), outcom (+0.17), rather (+0.17), barrier (+0.17), entri (+0.17), encourag (+0.17), stai (+0.17), time (+0.17)
- **Long-term housing instability** (max |coef| 16.043): option (+1.96), outcom (+0.18), rather (+0.18), barrier (+0.18), entri (+0.18), encourag (+0.18), stai (+0.18), time (+0.18)
- **Medical-related income interruption** (max |coef| 16.668): help (+0.13), outcom (+0.13), rather (+0.13), barrier (+0.13), entri (+0.13), encourag (+0.13), stai (+0.13), time (+0.13)
- **Recent relocation** (max |coef| 16.774): help (+0.06), outcom (+0.06), rather (+0.06), barrier (+0.06), entri (+0.06), encourag (+0.06), stai (+0.06), time (+0.06)
- **Reduced work hours** (max |coef| 77.233): includ (+77.23), children (+1.83), minor (+1.83), option (+1.42), m (+0.02), unemploi (+0.02), public (+0.02), irregular (+0.02)
- **Relationship breakdown** (max |coef| 18.074): option (+0.81), unemploi (+0.01), p (+0.01), k (+0.01), temporari (+0.01), afford (+0.00), safe (+0.00), secur (+0.00)

## Q3: LDA topics (k=8, masked notes, words in >50% of notes removed, log perplexity 3.6506)

- **T0**: safe, afford, meal, hygien, current, work, voluntari, irregular, screen, public
- **T1**: minor, children, parttim, voluntari, procedur, access, expect, public, irregular, obtain
- **T2**: temporari, meal, hygien, screen, voluntari, public, irregular, children, minor, unemploi
- **T3**: secur, stabl, voluntari, irregular, unemploi, parttim, public, hygien, meal, temporari
- **T4**: inform, note, stabl, current, necess, provid, specif, clarifi, appropri, question
- **T5**: obtain, sustain, earn, limit, hygien, meal, voluntari, unemploi, current, work
- **T6**: stabl, voluntari, parttim, inform, secur, earn, limit, obtain, note, sustain
- **T7**: expect, procedur, access, screen, limit, earn, safe, afford, work, current

## Topic share by presenting_reason

| reason | T0 | T1 | T2 | T3 | T4 | T5 | T6 | T7 |
|---|---|---|---|---|---|---|---|---|
| Domestic violence safety concern | 0.21 | 0.03 | 0.13 | 0.15 | 0.02 | 0.20 | 0.01 | 0.24 |
| Family conflict | 0.21 | 0.03 | 0.13 | 0.15 | 0.02 | 0.20 | 0.01 | 0.24 |
| Family housing loss | 0.13 | 0.34 | 0.14 | 0.09 | 0.02 | 0.14 | 0.01 | 0.13 |
| Job loss | 0.21 | 0.03 | 0.13 | 0.15 | 0.02 | 0.20 | 0.01 | 0.24 |
| Lease nonrenewal | 0.20 | 0.03 | 0.13 | 0.15 | 0.02 | 0.20 | 0.01 | 0.25 |
| Long-term housing instability | 0.21 | 0.03 | 0.13 | 0.15 | 0.02 | 0.20 | 0.01 | 0.25 |
| Medical-related income interruption | 0.20 | 0.03 | 0.13 | 0.15 | 0.02 | 0.20 | 0.01 | 0.25 |
| Recent relocation | 0.21 | 0.03 | 0.13 | 0.15 | 0.02 | 0.20 | 0.01 | 0.25 |
| Reduced work hours | 0.13 | 0.34 | 0.14 | 0.09 | 0.02 | 0.14 | 0.01 | 0.13 |
| Relationship breakdown | 0.21 | 0.03 | 0.13 | 0.15 | 0.02 | 0.20 | 0.01 | 0.24 |

## Timings

- tokenize all notes (Spark NLP): 1109.6s
- fit LDA: 14.0s
