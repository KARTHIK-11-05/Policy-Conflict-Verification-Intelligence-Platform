"""
Pydantic schemas for Policy upload and management.
"""

from pydantic import BaseModel, Field


class PolicyCreateResponse(BaseModel):
    id: str
    title: str
    original_filename: str
    status: str
    version_id: str
    message: str

    model_config = {"from_attributes": True}


class PolicyListItem(BaseModel):
    id: str
    title: str
    organisation: str | None
    status: str
    is_public: bool
    created_at: str
    latest_version_id: str | None = None

    model_config = {"from_attributes": True}


class PolicyDetailResponse(BaseModel):
    id: str
    title: str
    description: str | None
    organisation: str | None
    original_filename: str
    status: str
    is_public: bool
    version_count: int

    model_config = {"from_attributes": True}


class ClauseResponse(BaseModel):
    id: str
    version_id: str
    order_index: int
    text: str
    segmentation_method: str | None
    word_count: int | None
    char_count: int | None

    model_config = {"from_attributes": True}


class SegmentationRequest(BaseModel):
    method: str = Field(
        default="rule_based",
        description="Segmentation strategy: 'rule_based' or 'semantic'",
    )
    re_segment: bool = Field(
        default=False,
        description="If True, delete existing clauses and re-run segmentation",
    )
