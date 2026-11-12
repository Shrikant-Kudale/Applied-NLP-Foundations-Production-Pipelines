"""Strict Pydantic v2 schemas for structured extraction from unstructured text."""
from datetime import date
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class LineItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    description: str
    quantity: float = Field(gt=0)
    unit_price: float = Field(ge=0)


class InvoiceRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    invoice_number: str = Field(pattern=r"^[A-Z]{2,5}-\d{4}-\d{3,6}$")
    vendor: str
    issue_date: Optional[date] = None
    due_date: Optional[date] = None
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    total_amount: float = Field(ge=0)
    line_items: List[LineItem] = []

    @field_validator("vendor")
    @classmethod
    def strip_vendor(cls, v: str) -> str:
        return v.strip(" .,")


class EmailRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sender_name: Optional[str] = None
    sender_email: Optional[str] = None
    intent: str
    order_ids: List[str] = []
    mentioned_amounts: List[float] = []
    deadline: Optional[date] = None
    urgency: str = Field(default="normal", pattern=r"^(low|normal|high)$")
