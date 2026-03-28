"""
Celery application factory.
Autodiscovers tasks from all registered app modules.
"""

from celery import Celery

from app.core.config import get_settings

settings = get_settings()

celery_app = Celery(
    "policy_platform",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
    include=[
        "app.services.embedding_tasks",
        "app.services.analysis_tasks",
    ],
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_routes={
        "app.services.embedding_tasks.*": {"queue": "embeddings"},
        "app.services.analysis_tasks.*": {"queue": "analysis"},
        "*": {"queue": "default"},
    },
)
