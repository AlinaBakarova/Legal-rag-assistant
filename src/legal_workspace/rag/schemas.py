from pydantic import BaseModel, ConfigDict, Field


class CitationDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_id: str = Field(pattern=r"^S\d+$")
    quote: str = Field(min_length=8, max_length=350)


class ClaimDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=600)
    citations: list[CitationDraft] = Field(min_length=1, max_length=2)


class AnswerDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sufficient: bool
    claims: list[ClaimDraft] = Field(max_length=8)
    limitations: list[str] = Field(max_length=4)


class EnumerationClaimDraft(ClaimDraft):
    citations: list[CitationDraft] = Field(min_length=1, max_length=4)


class EnumerationDraft(AnswerDraft):
    claims: list[EnumerationClaimDraft] = Field(max_length=8)


class EnumerationClaimReview(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    ordinal: int = Field(ge=0, lt=8)
    responsive: bool
    linked: bool
    offence: int | None = Field(ge=0, lt=4)
    conditions: int | None = Field(ge=0, lt=4)
    subject: int | None = Field(ge=0, lt=4)
    amount: int | None = Field(ge=0, lt=4)


class EnumerationReview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reviews: list[EnumerationClaimReview] = Field(max_length=8)


class SupportReview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    supported: bool
    unsupported_claims: list[int] = Field(max_length=8)


class GeneralAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=2500)
