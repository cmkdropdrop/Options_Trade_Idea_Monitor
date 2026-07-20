from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Literal

OptionKind = Literal["C", "P"]


@dataclass(frozen=True)
class Greeks:
    price: float
    delta: float
    gamma: float
    vega: float
    theta: float
    vanna: float
    volga: float


@dataclass(frozen=True)
class OptionLeg:
    product: str
    symbol: str
    underlying: str
    kind: OptionKind
    strike: float
    expiration: datetime
    side: int
    quantity: int
    bid: float
    ask: float
    implied_vol: float
    contract_size: float
    greeks: Greeks

    def to_dict(self) -> dict:
        value = asdict(self)
        value["expiration"] = self.expiration.isoformat()
        return value
