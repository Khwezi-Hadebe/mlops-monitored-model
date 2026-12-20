"""Request and response models. Field names match the cleaned dataset columns."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

EXAMPLE_CUSTOMER: dict[str, Any] = {
    "job": "technician",
    "marital": "married",
    "education": "university.degree",
    "default": "no",
    "housing": "yes",
    "loan": "no",
    "contact": "cellular",
    "month": "may",
    "day_of_week": "thu",
    "poutcome": "nonexistent",
    "age": 41,
    "campaign": 2,
    "pdays": 999,
    "previous": 0,
    "emp_var_rate": -1.8,
    "cons_price_idx": 92.9,
    "cons_conf_idx": -46.2,
    "euribor3m": 1.3,
    "nr_employed": 5099.1,
}


class Customer(BaseModel):
    """One client to score: profile, contact history and the macro context at call time."""

    model_config = ConfigDict(json_schema_extra={"example": EXAMPLE_CUSTOMER})

    job: str = Field(min_length=1)
    marital: str = Field(min_length=1)
    education: str = Field(min_length=1)
    default: str = Field(min_length=1, description="Has credit in default: yes, no, unknown")
    housing: str = Field(min_length=1)
    loan: str = Field(min_length=1)
    contact: str = Field(min_length=1, description="cellular or telephone")
    month: str = Field(min_length=3, max_length=3)
    day_of_week: str = Field(min_length=3, max_length=3)
    poutcome: str = Field(min_length=1, description="Outcome of the previous campaign")
    age: int = Field(ge=16, le=110)
    campaign: int = Field(ge=1, description="Contacts during this campaign, including this one")
    pdays: int = Field(ge=0, description="Days since last contact; 999 means never contacted")
    previous: int = Field(ge=0)
    emp_var_rate: float
    cons_price_idx: float
    cons_conf_idx: float
    euribor3m: float = Field(ge=-1, le=25)
    nr_employed: float = Field(gt=0)


class Prediction(BaseModel):
    prediction_id: str | None = Field(description="None if the prediction could not be logged")
    probability: float
    will_subscribe: bool
    model_version: str


class BatchRequest(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=5000)


class BatchResponse(BaseModel):
    predictions: list[Prediction]


class Outcome(BaseModel):
    prediction_id: str
    subscribed: bool


class FeedbackRequest(BaseModel):
    outcomes: list[Outcome] = Field(min_length=1, max_length=5000)


class FeedbackResponse(BaseModel):
    received: int
    matched: int


class ModelInfo(BaseModel):
    name: str
    version: str
    alias: str
    tags: dict[str, str]
    holdout_metrics: dict[str, float | None]


class MonitoringSummary(BaseModel):
    traffic: dict[str, Any]
    checks: list[dict[str, Any]]
    report_available: bool
    thresholds: dict[str, float]
