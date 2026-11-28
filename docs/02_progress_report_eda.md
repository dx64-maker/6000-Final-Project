# Progress Report (EDA): NYC Shelter Intake Log

**Team:** Dun Xie (dx64) · **Code:** [github.com/dx64-maker/6000-Final-Project](https://github.com/dx64-maker/6000-Final-Project) (`code/nyc_shelters_eda.py`) · **Data:** `s3a://dsan6000-final/nyc-shelters/intake_log.csv`

> All results below come from a **1% random sample (1,126 intakes, seed 6000)**, processed with PySpark 3.5.3 on one EC2 instance (2 vCPU, 7.6 GiB RAM). The full-file run on a multi-node cluster is part of the Spark report due Nov 29.

## 1. What we did

- Read the raw 3.8 GiB CSV directly from S3 with Spark. The intake notes contain paragraph breaks, so the file must be read with `multiLine` on. All 26 codebook columns were present and no rows were malformed.
- Profiled the sample: missing values, numeric summaries, value counts for every categorical field, time coverage, cross-tabs for our research questions, and 11 automated data-quality checks. The script saves every table to CSV and draws six figures.
- End-to-end runtime was **77.4 s**. Spark still has to scan the whole file to draw a 1% sample, so most of that time is the single read.

## 2. The data at a glance

| Measure | Value |
|---|---|
| Rows in sample | 1,126 (≈ 110,000 in the full file, estimated from row size) |
| Distinct `intake_id` | 1,126, so one row per intake |
| Contact type | 100% Initial Intake (0 Followups) |
| Intake dates | Feb 14 – Nov 11, 2026 (about 9 months) |
| What the file is made of | Photo column ≈ **94%** (34,600 characters per row); intake note ≈ 5% (1,950 characters, about 267 words); all other 24 columns < 1% |
| Missing values | 0 in every column |
| Runtime | 77.4 s, Spark 3.5.3 in local mode, 2 cores |

## 3. Key findings

**1. The file is almost entirely photos.** The Base64 photo column is about 94% of the bytes. Dropping it during ETL shrinks the working data roughly 16-fold, from 3.8 GiB to about 250 MB of text and fields, which fits easily in memory. The expensive step is the one read of the raw CSV. A `multiLine` CSV can't be split across cores, so we will convert it to Parquet once and read the Parquet from then on.

**2. The data is very clean.** No column has missing values, and all 11 data-quality checks found zero problems. Ages are all between 18 and 70. Every follow-up target date equals the intake date plus `follow_up_days`. `note_word_count` matches the note's actual word count. There are no duplicate IDs, and every row is marked synthetic. The cleaning step we planned becomes a validation step: the checks stay in the pipeline as assertions.

**3. The sample has no outcomes yet.** Every sampled row is an Initial Intake with `referral_status = "Discussed, not confirmed"`, `housing_eligibility_verified = False` and `program_type = "Emergency Shelter"`. With 0 Followups in 1,126 rows, Followups make up at most about 0.3% of the full file (95% upper bound). The model we proposed for Q4, predicting completed referrals, therefore has no positive cases to learn from (see Section 4).

**4. Most dropdown fields follow from `presenting_reason`.** The 10 presenting reasons are close to evenly spread, from 8.9% to 11.6% (Figure 2). `primary_barrier` and `potential_referral` have exactly the same ten counts (130, 123, 119, … 100), so each reason seems to map to one barrier and one referral. For example, Job loss → Employment and income → employment services. Prior living situation and household type are sums of the same counts:

- Staying with family (358) = 130 + 123 + 105
- Staying with friends (226) = 119 + 107
- Unsheltered (208) = 108 + 100
- Family with children (228) = Reduced work hours (123) + Family housing loss (105)

We will confirm this mapping with the cross-tab (`presenting_reason_by_household.csv`, Figure 5). By contrast, employment status, income status and client goal each split about 25/25/25/25 and look independent of the reason. For modeling, one-hot encoding all categoricals would produce heavily redundant features.

**5. Numeric fields look uniformly distributed, not skewed.** Age ranges from 18 to 70 (mean 42.2, SD 14.5; a uniform 18–70 distribution has SD 15.0). Housing-instability days range from 2 to 170 (mean 87.9, SD 49.3, against 48.5 for a uniform). Children range from 0 to 3, with mean 0.37. The log transform we planned is not needed (Figures 3 and 6).

**6. Needs are evenly spread.** There are 8 distinct immediate needs. Each appears in 48–52% of intakes, and the average intake lists 4.0 needs (Figure 4). The most common, transportation assistance, is in only 52%. A co-occurrence analysis will probably show little structure, but we will test it.

**7. The intake notes are templated.** Note length is very consistent: 259–273 words from the 5th to 95th percentile, median 264, but the maximum is 484. Every sampled note opens with the same template and repeats the dropdown values in prose. A classifier that predicts the presenting reason from the note would be trivially accurate, because the reason appears word for word.

**8. Time pattern.** Intakes run from February to November 2026 (Figure 1). Counts by weekday are flat, between 146 and 183 intakes per day of the week.

## 4. What this changes in our plan

| Question | Change |
|---|---|
| Q1: ETL | Keep. Drop the photo column first and convert to Parquet once. Turn the data-quality checks into automated assertions. Compare CSV and Parquet on size and scan time for the Spark report. |
| Q2: EDA | Keep, but focus on confirming how the fields relate (the cross-tabs) rather than skew or trends. |
| Q3: Spark NLP | Mask the dropdown phrases in each note, then test whether the remaining text still predicts the reason. Study the notes that depart from the template (such as the 484-word one). Embed the notes in a vector database for semantic search over intakes (Week 11 material). |
| Q4: MLlib + MLflow | The target "Completed" doesn't vary in the sample. Depending on the full-file check and staff's answer, we will either keep it or switch to a fallback: predicting the reason from the masked note and the independent fields, or clustering intakes by note embeddings. Either way, runs are tracked in MLflow. |

## 5. Questions for course staff

1. The log seems to contain only Initial Intakes with `referral_status = "Discussed, not confirmed"`. Will Followup records be appended later? The codebook describes both Followups and completed referrals.
2. Are `primary_barrier`, `potential_referral`, prior living situation and household type derived from `presenting_reason` in the data generator, as the counts suggest?

## 6. Next steps (Spark report, Nov 29)

1. Count `contact_type` and `referral_status` over the full file, to confirm finding 3.
2. Run the ETL to Parquet on a multi-node cluster. Record the cluster configuration, runtime, Parquet size and cost.
3. Prototype the masked-note NLP pipeline on the sample, and set up MLflow tracking.

## Figures

**Figure 1.** Contacts per month.
![Figure 1](../outputs/eda_out/figures/fig1_monthly_contacts.png)

**Figure 2.** Presenting reasons.
![Figure 2](../outputs/eda_out/figures/fig2_presenting_reasons.png)

**Figure 3.** Age of primary client.
![Figure 3](../outputs/eda_out/figures/fig3_age_hist.png)

**Figure 4.** Immediate needs.
![Figure 4](../outputs/eda_out/figures/fig4_immediate_needs.png)

**Figure 5.** Presenting reason by household type.
![Figure 5](../outputs/eda_out/figures/fig5_reason_by_household.png)

**Figure 6.** Days of housing instability before intake.
![Figure 6](../outputs/eda_out/figures/fig6_instability_days.png)
