# movielens-recommender

A recommender system on the **real MovieLens dataset** (100,836 ratings, 9,742
movies, 610 users), with three models compared under one honest protocol, a
FastAPI service, Docker, and a static demo you can open in a browser.

- **Live demo:** https://cleversami9-bit.github.io/movielens-recommender/ —
  pick a user, see their real recent ratings and the model's real top 10, plus
  the offline metrics table.
- **Data:** `ml-latest-small` from GroupLens, downloaded by `fetch_data.py`.
  The two CSVs are committed (3 MB) so the repo, the tests and the Docker image
  work without network access.
- **API:** `GET /recommend/{user_id}`, `GET /similar/{movie_id}`, `GET /health`.

## Results (one command)

```bash
pip install -r requirements.txt
python -m recsys build        # evaluates, trains, exports docs/demo.json
```

Protocol: **leave-last-10-out per user.** For every user with at least 20
ratings (all 610 users qualify), the 10 most recent ratings by timestamp are
held out and the model trains on the rest. Each model ranks every movie the
user has not already rated; the held-out items are the only relevant ones.
Random candidates are not sampled — the full catalogue is ranked.

| Model | Recall@10 | NDCG@10 | MAP@10 | catalogue coverage |
| --- | --- | --- | --- | --- |
| popularity (baseline) | 0.043 | 0.047 | 0.019 | 1.2% |
| item-item cosine CF | 0.056 | 0.057 | 0.023 | 4.9% |
| **SVD, 32 factors** | **0.061** | **0.066** | **0.028** | 6.9% |

How to read this: a 0.061 Recall@10 means roughly 6 of every 100 held-out
ratings land in a 10-item list. That is the normal range for this dataset with
a simple model — the value here is that the baseline, the CF model and the
latent-factor model are measured the same way, so the 40% lift over popularity
is real and reproducible, not a vibe.

Notes on the numbers:
- Item-item CF keeps only items with at least 5 ratings (otherwise an item has
  no co-raters, no neighbours, and can never be scored) and 100 neighbours per
  item; that filter is why its catalogue coverage is lower than SVD's.
- Popularity has 1.2% coverage: it recommends the same dozen films to everyone.
  High recall for a baseline, useless as a product.
- SVD ships. It wins on every ranking metric, and its coverage is the highest of
  the three, so it is not just re-ranking the popular items.

## What is real, what is not

- Real dataset, real training, real evaluation. Every number above comes from
  `python -m recsys build` on the committed CSVs, and CI re-runs the evaluation.
- The demo page reads `docs/demo.json`, which the build writes: 40 real users,
  their real recent ratings, real model output, real movie titles from
  `movies.csv`. Nothing on the page is invented in JavaScript.
- **Not** included: no implicit-feedback ALS, no neural model, no session-based
  recommendation, no cold-start handling (a user with no ratings gets nothing),
  no online A/B testing. The held-out protocol measures ranking quality only;
  it says nothing about whether recommendations change behaviour.
- The API fits its model at startup (about two seconds on this dataset) rather
  than loading a serialised artefact, which keeps the image small and the repo
  free of binary blobs.

## Run the service

```bash
uvicorn app:app --reload

curl -s 'localhost:8000/recommend/1?k=5'
curl -s 'localhost:8000/similar/1?k=5'
curl -s localhost:8000/health
```

Docker:

```bash
docker build -t recsys . && docker run -p 8000:8000 recsys
```

## Layout

```
fetch_data.py        download ml-latest-small (certifi CA bundle, no key)
recsys/data.py       loaders, leave-last-10-out split, dataset summary
recsys/models.py     popularity, item-item cosine CF, SVD
recsys/metrics.py    recall@k, precision@k, NDCG@k, MAP@k
recsys/evaluate.py   the shared protocol
recsys/build.py      evaluate, fit the shipping model, export demo + report
app.py               FastAPI service
docs/                static demo page + demo.json
tests/               12 tests
```

## Tests

```bash
python -m pytest -q     # 12 tests
```

They check the dataset shape, that the holdout is the most recent 10 and never
leaks into training, the metric arithmetic by hand, popularity ranking, the
item-item neighbour cap and non-negative scores, SVD shapes, the evaluation
report, the CLI, the demo payload's internal consistency (no already-seen movie
recommended, no duplicate ids), and the API including its 404s.

## License

MIT (code). MovieLens data is provided by GroupLens for research use; see their
terms before any commercial use.
