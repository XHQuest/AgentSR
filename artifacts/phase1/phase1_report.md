# Phase 1 baselines

## faiss

- **count**  250000
- **model**  /workspace/models/Qwen3-Embedding-0.6B
- **sha256**  423626dc4133d1a396343071c25ae05f7f0d858435085d413dedc43ab32a91ec
- **backend**  IndexFlatIP

## track_b

- **users**  10000
- **cold_users**  5546
### Popularity

- **HR@10**  0.0057
- **NDCG@10**  0.00138437
- **Recall@20**  0.00421708
- **Tail Coverage**  0
- **Cold-Start Recall@20**  0.00416226

### ItemCF

- **HR@10**  0.0039
- **NDCG@10**  0.00144109
- **Recall@20**  0.00313685
- **Tail Coverage**  0.37495
- **Cold-Start Recall@20**  0.00370269

### LightGCN

- **HR@10**  0.0021
- **NDCG@10**  0.000573833
- **Recall@20**  0.00133439
- **Tail Coverage**  0.024815
- **Cold-Start Recall@20**  0.0020198
- **loss**  0.691934
- **losses**  [0.692160964012146, 0.6920541524887085, 0.6919342875480652]

### SASRec

- **HR@10**  0.0128
- **NDCG@10**  0.00434683
- **Recall@20**  0.0119664
- **Tail Coverage**  0.002275
- **Cold-Start Recall@20**  0.00897868
- **loss**  1.25828
- **losses**  [1.5542525501026159, 1.3427911807160826, 1.2582799861916476]


## track_a

### US

#### train

- **rows**  1393063
- **queries**  74888
- **used_rows**  279078
- **used_queries**  15000

#### test

- **rows**  425762
- **queries**  22458
- **used_rows**  94823
- **used_queries**  5000


### BM25S

- **NDCG@10**  0.848825
- **MRR@10**  0.881338
- **Exact@1**  0.8158
- **Exact@5**  0.76268
- **Recall@50**  0.999335

### /workspace/models/Qwen3-Embedding-0.6B

- **NDCG@10**  0.870363
- **MRR@10**  0.909448
- **Exact@1**  0.8606
- **Exact@5**  0.78844
- **Recall@50**  0.999499

### Hybrid RRF

- **NDCG@10**  0.869975
- **MRR@10**  0.910744
- **Exact@1**  0.8616
- **Exact@5**  0.7864
- **Recall@50**  0.999489

### LightGBM

- **NDCG@10**  0.879766
- **MRR@10**  0.91636
- **Exact@1**  0.8706
- **Exact@5**  0.7984
- **Recall@50**  0.999504

### /workspace/models/Qwen3-Reranker-0.6B

- **NDCG@10**  0.88687
- **MRR@10**  0.924156
- **Exact@1**  0.8818
- **Exact@5**  0.80188
- **Recall@50**  0.999512


## track_c

### overall

- **count**  1000
- **verified_success_rate**  0.625
- **raw_violation_rate**  0.704
- **post_verifier_violation_rate**  0
#### latency_ms

- **p50**  592.375
- **p95**  784.228
- **p99**  867.885


### by_level

#### L1

- **count**  206
- **verified_success_rate**  0.980583
- **raw_violation_rate**  0.393204
- **post_verifier_violation_rate**  0
##### latency_ms

- **p50**  544.769
- **p95**  624.798
- **p99**  657.633


#### L2

- **count**  198
- **verified_success_rate**  1
- **raw_violation_rate**  0.176768
- **post_verifier_violation_rate**  0
##### latency_ms

- **p50**  553.573
- **p95**  620.378
- **p99**  657.303


#### L3

- **count**  224
- **verified_success_rate**  0.361607
- **raw_violation_rate**  0.986607
- **post_verifier_violation_rate**  0
##### latency_ms

- **p50**  634.555
- **p95**  725.445
- **p99**  743.519


#### L4

- **count**  234
- **verified_success_rate**  0.025641
- **raw_violation_rate**  0.978632
- **post_verifier_violation_rate**  0
##### latency_ms

- **p50**  726.031
- **p95**  852.308
- **p99**  896.714


#### L5

- **count**  138
- **verified_success_rate**  1
- **raw_violation_rate**  1
- **post_verifier_violation_rate**  0
##### latency_ms

- **p50**  562.659
- **p95**  608.204
- **p99**  615.252




