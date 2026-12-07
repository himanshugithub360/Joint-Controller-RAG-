# =========================================================================================
# Stage 5: Cost model, price table and budgets
# Source: src/budgetrag/cost/prices.py (reference copy; the code that runs is the original)
# Role in this stage: Loads a price table.
# =========================================================================================

"""Price tables (plan Stage 5, step 1).

A price file (configs/prices/*.yaml) gives, per model name (not tier label, so a tier swap
never re-prices anything by accident), USD per million input and output tokens, plus a
per-query retrieval price:

    name: measured_t4
    date: 2026-11-29
    source: ...
    retrieval_usd: 2.47e-05
    models:
      Qwen/Qwen2.5-3B-Instruct: {in: 0.0182, out: 0.349}

Every cost in the thesis is computed from one of these files and the logged token counts,
so changing the file changes costs and nothing else.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class PriceTable:
    name: str
    retrieval_usd: float
    models: dict[str, tuple[float, float]]          # model -> (USD per 1M input, USD per 1M output)
    date: str = ""
    source: str = ""
    notes: dict = field(default_factory=dict)

    def rate(self, model: str) -> tuple[float, float]:
        try:
            return self.models[model]
        except KeyError:
            raise KeyError(f"price table {self.name!r} has no price for {model!r}") from None


def load_prices(path: str | Path) -> PriceTable:
    d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    models = {m: (float(v["in"]), float(v["out"])) for m, v in d["models"].items()}
    return PriceTable(name=d["name"], retrieval_usd=float(d["retrieval_usd"]), models=models,
                      date=str(d.get("date", "")), source=str(d.get("source", "")), notes=d.get("notes", {}) or {})


def save_prices(path: str | Path, table: PriceTable, header: str = "") -> None:
    d = {"name": table.name, "date": table.date, "source": table.source, "retrieval_usd": table.retrieval_usd,
         "models": {m: {"in": float(f"{i:.6g}"), "out": float(f"{o:.6g}")} for m, (i, o) in table.models.items()}}
    if table.notes:
        d["notes"] = table.notes
    text = yaml.safe_dump(d, sort_keys=False, allow_unicode=True, width=100)
    Path(path).write_text((header.rstrip() + "\n" if header else "") + text, encoding="utf-8")
