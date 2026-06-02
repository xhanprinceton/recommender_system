# Product Recommendation REST API

This package exposes a trained two-stage product recommender over HTTP.

Model architecture:

1. **Retrieval:** implicit ALS matrix factorization retrieves candidate products.
2. **Reranking:** XGBoost ranker reranks ALS candidates using product, brand, category, price, user-affinity, and recent-view features.

The API is inference-only. It loads the pre-trained artifact file from:

```text
artifacts/model_artifacts.pkl
```

## Project structure

```text
.
├── README.md
├── Dockerfile
├── requirements.txt
├── artifacts/
│   └── model_artifacts.pkl
└── src/
    └── app.py
```

## Build the Docker image

From the project root:

```bash
docker build -t product-recommender .
```

## Run the API

```bash
docker run -p 8000:8000 product-recommender
```

The API will be available at:

```text
http://localhost:8000
```

## Health check

```bash
curl http://localhost:8000/health
```

Expected response includes status, number of users/items, default candidate size, and saved model metrics.

## Get recommendations for one user

```bash
curl -X POST "http://localhost:8000/recommend" \
  -H "Content-Type: application/json" \
  -d '{"user_uuid": "REPLACE_WITH_USER_UUID", "n": 10}'
```

Example response:

```json
{
  "user_uuid": "REPLACE_WITH_USER_UUID",
  "known_user": true,
  "n": 10,
  "n_candidates": 500,
  "recommendations": [
    {
      "product_uuid": "...",
      "score": 1.23,
      "als_rank": 4,
      "als_score": 0.56
    }
  ]
}
```

## Optional: override candidate pool size

```bash
curl -X POST "http://localhost:8000/recommend" \
  -H "Content-Type: application/json" \
  -d '{"user_uuid": "REPLACE_WITH_USER_UUID", "n": 10, "n_candidates": 200}'
```

## Batch recommendations

```bash
curl -X POST "http://localhost:8000/recommend_batch" \
  -H "Content-Type: application/json" \
  -d '{"user_uuids": ["USER_1", "USER_2"], "n": 10}'
```

Batch size is capped at 100 users to keep inference lightweight.

## Notes

- Unknown users receive a popularity-based fallback recommendation list.
- The app does not retrain the model.
- The sparse user-item matrix is used to filter products the user already viewed during training.
- If artifact loading fails due to package-version incompatibility, rebuild the artifact or install the same `implicit` and `xgboost` versions used during training.
