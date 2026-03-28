"""
API v1 router — aggregates all endpoint routers.
"""

from fastapi import APIRouter

from app.api.v1.endpoints import auth, benchmark, conflicts, embeddings, experiments, health, policies, summaries

router = APIRouter()

router.include_router(health.router, prefix="/health", tags=["Health"])
router.include_router(auth.router, prefix="/auth", tags=["Authentication"])
router.include_router(policies.router, prefix="/policies", tags=["Policies"])
router.include_router(embeddings.router, prefix="/embeddings", tags=["Embeddings"])
router.include_router(conflicts.router, prefix="/conflicts", tags=["Conflicts"])
router.include_router(experiments.router, prefix="/experiments", tags=["Experiments"])
router.include_router(summaries.router, prefix="/summaries", tags=["Summaries"])
router.include_router(benchmark.router, prefix="/benchmark", tags=["Benchmark"])
