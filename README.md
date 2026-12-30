# amazon_recsys

Cross-domain Amazon review data with aspect-based sentiment, checked by a decision model, for
graph-based recommendation. See `CLAUDE.md` for the full specification.

Two parts:

1. **Preprocessing** (`recsys prep ...`, `src/amazon_recsys/preprocessing/`): builds two
   cross-domain review datasets from Amazon Reviews 2023 (McAuley Lab, UC San Diego), one per
   domain pair, with only users active in both domains. Each review carries an ABSA result from
   Qwen and a quality check of that result from Kev.
2. **Models** (`recsys train ...`): graph recommenders (GAT, KG-GAT) against LightGCN and
   BPR-MF. They still read the single-domain parquet tables under `data/<domain>/`; wiring them
   to the pair tables is a later step.

## Setup

```bash
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -e ".[ml,dev]"        # preprocessing alone needs only: uv pip install -e .
cp .env.example .env                  # then fill in the model addresses (never commit .env)
```

| Variable | Used for |
|---|---|
| `QWEN_BASE_URL`, `QWEN_MODEL` (`QWEN_API_KEY` optional) | stage 4, ABSA (OpenAI-compatible endpoint) |
| `KEV_BASE_URL`, `KEV_MODEL` (`KEV_API_KEY` optional) | stage 5, `POST /v1/systemone` |

Everything else (paths, URLs, thresholds, batch sizes) is in `configs/preprocessing.yaml`.

## Preprocessing

| Pair | Domains | Table |
|---|---|---|
| A | All_Beauty + Beauty_and_Personal_Care | `pair_a_intersection` |
| B | All_Beauty + Clothing_Shoes_and_Jewelry | `pair_b_intersection` |

```bash
recsys prep download --plan --all      # sizes and free space; downloads nothing
recsys prep download                   # All_Beauty first (~134 MB): check it works
recsys prep download --all             # then the large categories (~15 GB in total)
recsys prep filter                     # both pairs: common users -> >= 5 words -> >= 3 per domain
recsys prep items                      # metadata of the items in the final tables
recsys prep absa --limit 100           # test run: prints the estimated total run time
recsys prep absa-sample --n 10         # look at the results before the full run
recsys prep absa --all
recsys prep kev --limit 300
recsys prep kev-export                 # reports/kev_calibration_sample.csv: label 200 reviews
recsys prep kev-score reports/kev_calibration_sample.csv   # precision/recall per threshold
# set kev.threshold in configs/preprocessing.yaml, then:
recsys prep flag                       # recompute absa_high_quality without calling Kev
recsys prep kev --all
recsys prep check                      # final checks + reports/report.md
```

Every stage runs on its own, resumes where it stopped and is safe to re-run: `filter` skips a
pair whose inputs and rules are unchanged (`--force` rebuilds it, keeping model results), and
`absa`/`kev` only process reviews without a status. All output goes to
`data/amazon_reviews.sqlite`: the two pair tables, `items`, `report_stats` and `stage_runs`
(configuration, model versions and git commit of every run). Logs are in `data/logs/`.

### Docker (on the server)

```bash
cp .env.example .env && $EDITOR .env    # QWEN_BASE_URL, KEV_BASE_URL, UID/GID
make docker-build
docker compose run --rm preprocessing download
docker compose run --rm preprocessing filter
```

`data/` and `reports/` are mounted volumes, so the downloads, the database and the reports
survive a rebuild. The compose file never builds, starts or changes the Qwen and Kev containers.

## Models

```bash
make split                    # interactions -> leave-one-out splits (data/<domain>/)
recsys kg-embed --exp kg_gat  # knowledge graph + cached PyKEEN embeddings
for exp in mf lightgcn gat_plain gat_rating gat_enriched gat_enriched_judged kg_gat kg_gat_unjudged; do
  for seed in 0 1 2; do make train EXP=$exp SEED=$seed; done
done
make report-runs              # reports/results.md, results.csv, ndcg_at_10.png
```

## Development

```bash
make test        # fast suite (not slow, not integration)
make test-all    # includes the slow model smoke test
make lint
```
