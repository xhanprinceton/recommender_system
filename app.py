"""FastAPI interface for the product recommendation model.

The API loads a pre-trained two-stage recommender from artifacts/model_artifacts.pkl:
1. ALS matrix factorization retrieves candidate products.
2. XGBoost reranker reorders those candidates using engineered features.

This file is inference-only. It does not retrain the model.
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

DEFAULT_ARTIFACT_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "model_artifacts.pkl"
ARTIFACT_PATH = Path(os.getenv("MODEL_ARTIFACT_PATH", str(DEFAULT_ARTIFACT_PATH)))


# -----------------------------------------------------------------------------
# Request / response schemas
# -----------------------------------------------------------------------------

class RecommendationRequest(BaseModel):
    """Request body for one user's recommendations."""

    user_uuid: str = Field(..., description="User UUID used during model training")
    n: int = Field(10, ge=1, le=100, description="Number of recommendations to return")
    n_candidates: Optional[int] = Field(
        None,
        ge=1,
        le=2000,
        description="Optional ALS candidate pool size before reranking",
    )


class BatchRecommendationRequest(BaseModel):
    """Request body for batch recommendations."""

    user_uuids: List[str] = Field(..., description="List of user UUIDs")
    n: int = Field(10, ge=1, le=100, description="Number of recommendations per user")
    n_candidates: Optional[int] = Field(None, ge=1, le=2000)


# -----------------------------------------------------------------------------
# Artifact loading
# -----------------------------------------------------------------------------

def _load_artifacts(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Model artifact file not found: {path}")
    with open(path, "rb") as f:
        return pickle.load(f)


artifacts = _load_artifacts(ARTIFACT_PATH)

als_model = artifacts["als_model"]
final_ranker = artifacts["final_ranker"]
user_item = artifacts["user_item"]
user_to_idx = artifacts["user_to_idx"]
idx_to_product = artifacts["idx_to_product"]
feature_cols = artifacts["feature_cols"]
config = artifacts.get("config", {})
metrics = artifacts.get("metrics", {})

# Feature tables used to reproduce the reranker inputs at inference time.
product_meta = artifacts["product_meta"]
brand_pop = artifacts["brand_pop"]
cat1_pop = artifacts["cat1_pop"]
cat2_pop = artifacts["cat2_pop"]
user_features = artifacts["user_features"]
user_brand = artifacts["user_brand"]
user_cat1 = artifacts["user_cat1"]
user_cat2 = artifacts["user_cat2"]
last_view = artifacts["last_view"]

DEFAULT_N_CANDIDATES = int(config.get("n_candidates", 500))


# -----------------------------------------------------------------------------
# FastAPI app
# -----------------------------------------------------------------------------

app = FastAPI(
    title="Product Recommendation API",
    description="ALS retrieval + XGBoost reranking product recommendation service.",
    version="1.0.0",
)


@app.get("/")
def root() -> Dict[str, str]:
    """Simple root endpoint."""
    return {"status": "ok", "service": "product-recommender"}


@app.get("/health")
def health() -> Dict[str, Any]:
    """Health check endpoint with basic artifact information."""
    return {
        "status": "ok",
        "artifact_path": str(ARTIFACT_PATH),
        "n_users": len(user_to_idx),
        "n_items": len(idx_to_product),
        "default_n_candidates": DEFAULT_N_CANDIDATES,
        "metrics": metrics,
    }


# -----------------------------------------------------------------------------
# Recommendation helper functions
# -----------------------------------------------------------------------------

def _generate_candidates(user_uuid: str, n_candidates: int) -> pd.DataFrame:
    """Generate ALS candidate products for one known user."""
    if user_uuid not in user_to_idx:
        raise KeyError(user_uuid)

    user_idx = int(user_to_idx[user_uuid])

    item_ids, scores = als_model.recommend(
        userid=user_idx,
        user_items=user_item[user_idx],
        N=n_candidates,
        filter_already_liked_items=True,
    )

    rows = []
    for rank, (item_idx, score) in enumerate(zip(item_ids, scores), start=1):
        rows.append(
            {
                "user_uuid": user_uuid,
                "user_idx": user_idx,
                "product_uuid": idx_to_product[int(item_idx)],
                "product_idx": int(item_idx),
                "als_rank": rank,
                "als_score": float(score),
            }
        )

    return pd.DataFrame(rows)


def _construct_rank_features(rank_df: pd.DataFrame) -> pd.DataFrame:
    """Construct the same XGBoost reranker features used during training."""
    out = rank_df.copy()

    # Product metadata and global popularity features.
    out = out.merge(product_meta, on="product_uuid", how="left")
    out = out.merge(brand_pop, on="brand_uuid", how="left")
    out = out.merge(cat1_pop, on="category1_id", how="left")
    out = out.merge(cat2_pop, on="category2_id", how="left")

    # User-level and user-candidate affinity features.
    out = out.merge(user_features, on="user_uuid", how="left")
    out = out.merge(user_brand, on=["user_uuid", "brand_uuid"], how="left")
    out = out.merge(user_cat1, on=["user_uuid", "category1_id"], how="left")
    out = out.merge(user_cat2, on=["user_uuid", "category2_id"], how="left")

    # Last-view features capture short-term user intent.
    out = out.merge(last_view, on="user_uuid", how="left")

    for col in ["user_brand_view_count", "user_cat1_view_count", "user_cat2_view_count"]:
        out[col] = out[col].fillna(0)

    out["log_user_brand_view_count"] = np.log1p(out["user_brand_view_count"])
    out["log_user_cat1_view_count"] = np.log1p(out["user_cat1_view_count"])
    out["log_user_cat2_view_count"] = np.log1p(out["user_cat2_view_count"])

    # Fractional affinity features normalize by each user's activity level.
    denom = np.maximum(out["user_total_views"].fillna(0), 1)
    out["user_brand_view_frac"] = out["user_brand_view_count"] / denom
    out["user_cat1_view_frac"] = out["user_cat1_view_count"] / denom
    out["user_cat2_view_frac"] = out["user_cat2_view_count"] / denom

    unique_denom = np.maximum(out["user_unique_products"].fillna(0), 1)
    out["user_brand_view_per_unique_product"] = out["user_brand_view_count"] / unique_denom
    out["user_cat1_view_per_unique_product"] = out["user_cat1_view_count"] / unique_denom
    out["user_cat2_view_per_unique_product"] = out["user_cat2_view_count"] / unique_denom

    # Price preference features.
    out["price_diff_from_user_avg"] = (out["normalized_price"] - out["user_avg_price"]).abs()
    out["price_diff_from_user_median"] = (out["normalized_price"] - out["user_median_price"]).abs()
    out["price_diff_from_last"] = (out["normalized_price"] - out["last_price"]).abs()

    # Last-view match features.
    out["same_brand_as_last"] = (out["brand_uuid"] == out["last_brand_uuid"]).astype(np.int8)
    out["same_cat1_as_last"] = (out["category1_id"] == out["last_category1_id"]).astype(np.int8)
    out["same_cat2_as_last"] = (out["category2_id"] == out["last_category2_id"]).astype(np.int8)

    out[feature_cols] = out[feature_cols].fillna(0).astype(np.float32)
    return out


def _recommend_known_user(user_uuid: str, n: int, n_candidates: int) -> List[Dict[str, Any]]:
    """Generate and rerank recommendations for one known user."""
    candidate_df = _generate_candidates(user_uuid, n_candidates=n_candidates)
    if candidate_df.empty:
        return []

    rank_df = _construct_rank_features(candidate_df)
    rank_df["rerank_score"] = final_ranker.predict(rank_df[feature_cols]).astype(float)

    top_df = rank_df.sort_values("rerank_score", ascending=False).head(n)

    recommendations: List[Dict[str, Any]] = []
    for row in top_df.itertuples(index=False):
        recommendations.append(
            {
                "product_uuid": row.product_uuid,
                "score": float(row.rerank_score),
                "als_rank": int(row.als_rank),
                "als_score": float(row.als_score),
            }
        )

    return recommendations


def _popular_fallback(n: int) -> List[Dict[str, Any]]:
    """Fallback for unknown users: return globally popular products from training."""
    fallback_df = product_meta.sort_values("product_view_count", ascending=False).head(n)
    return [
        {
            "product_uuid": row.product_uuid,
            "score": float(row.product_view_count),
            "reason": "popular_fallback_unknown_user",
        }
        for row in fallback_df.itertuples(index=False)
    ]


# -----------------------------------------------------------------------------
# API endpoints
# -----------------------------------------------------------------------------

@app.post("/recommend")
def recommend(req: RecommendationRequest) -> Dict[str, Any]:
    """Return top-N recommendations for one user."""
    n_candidates = int(req.n_candidates or DEFAULT_N_CANDIDATES)
    n_candidates = max(n_candidates, req.n)

    if req.user_uuid not in user_to_idx:
        return {
            "user_uuid": req.user_uuid,
            "known_user": False,
            "n": req.n,
            "n_candidates": n_candidates,
            "recommendations": _popular_fallback(req.n),
        }

    try:
        recs = _recommend_known_user(req.user_uuid, req.n, n_candidates)
    except Exception as exc:  # Keep error message visible for evaluator/debugging.
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "user_uuid": req.user_uuid,
        "known_user": True,
        "n": req.n,
        "n_candidates": n_candidates,
        "recommendations": recs,
    }


@app.post("/recommend_batch")
def recommend_batch(req: BatchRecommendationRequest) -> Dict[str, Any]:
    """Return recommendations for a list of users."""
    if len(req.user_uuids) > 100:
        raise HTTPException(status_code=400, detail="Batch size is limited to 100 users.")

    results = []
    for user_uuid in req.user_uuids:
        single_req = RecommendationRequest(
            user_uuid=user_uuid,
            n=req.n,
            n_candidates=req.n_candidates,
        )
        results.append(recommend(single_req))

    return {"results": results}
