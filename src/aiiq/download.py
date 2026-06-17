"""Download evaluation data embedded in artificialanalysis.ai pages."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from aiiq.evaluations import INTELLIGENCE_EVALUATIONS

AA_HOMEPAGE_URL = "https://artificialanalysis.ai/"
USER_AGENT = "AIIQ/0.1 (research; +https://artificialanalysis.ai)"


@dataclass
class ModelRecord:
    short_name: str
    name: str
    slug: str
    creator: str
    reasoning_model: bool
    intelligence_index: float | None
    gdpval_normalized: float | None
    gdpval: float | None
    terminalbench_v2_1: float | None
    tau_banking: float | None
    lcr: float | None
    omniscience_accuracy: float | None
    omniscience_non_hallucination_rate: float | None
    hle: float | None
    gpqa: float | None
    scicode: float | None
    ifbench: float | None
    critpt: float | None
    apex_agents: float | None
    it_bench_sre: float | None
    mmmu_pro: float | None


def _parse_float(chunk: str, field: str) -> float | None:
    match = re.search(rf'\\"{field}\\":([0-9.]+|null)', chunk)
    if not match:
        return None
    value = match.group(1)
    return None if value == "null" else float(value)


def _parse_omniscience(chunk: str, subfield: str) -> float | None:
    match = re.search(
        rf'\\"omniscience_breakdown\\":\{{.*\\"total\\":\{{.*\\"{subfield}\\":([0-9.]+)',
        chunk,
        re.DOTALL,
    )
    return float(match.group(1)) if match else None


def parse_models_from_html(html: str) -> list[ModelRecord]:
    records: list[ModelRecord] = []
    seen_slugs: set[str] = set()

    for match in re.finditer(r'\\"short_name\\":\\"([^\\]+)\\"', html):
        chunk = html[match.start() : match.start() + 12000]
        url_match = re.search(r'\\"model_url\\":\\"(/models/[^\\]+)\\"', chunk)
        if not url_match:
            continue

        slug = url_match.group(1).split("/")[-1]
        if slug in seen_slugs:
            continue
        seen_slugs.add(slug)

        name_match = re.search(r'\\"name\\":\\"([^\\]+)\\"', chunk)
        creator_match = re.search(
            r'\\"model_creators\\":\{[^}]*\\"name\\":\\"([^\\]+)\\"',
            chunk,
        )
        reasoning_match = re.search(r'\\"reasoning_model\\":(true|false)', chunk)

        records.append(
            ModelRecord(
                short_name=match.group(1),
                name=name_match.group(1) if name_match else match.group(1),
                slug=slug,
                creator=creator_match.group(1) if creator_match else "",
                reasoning_model=reasoning_match.group(1) == "true" if reasoning_match else False,
                intelligence_index=_parse_float(chunk, "intelligence_index"),
                gdpval_normalized=_parse_float(chunk, "gdpval_normalized"),
                gdpval=_parse_float(chunk, "gdpval"),
                terminalbench_v2_1=_parse_float(chunk, "terminalbench_v2_1"),
                tau_banking=_parse_float(chunk, "tau_banking"),
                lcr=_parse_float(chunk, "lcr"),
                omniscience_accuracy=_parse_omniscience(chunk, "accuracy"),
                omniscience_non_hallucination_rate=_parse_omniscience(
                    chunk, "non_hallucination_rate"
                ),
                hle=_parse_float(chunk, "hle"),
                gpqa=_parse_float(chunk, "gpqa"),
                scicode=_parse_float(chunk, "scicode"),
                ifbench=_parse_float(chunk, "ifbench"),
                critpt=_parse_float(chunk, "critpt"),
                apex_agents=_parse_float(chunk, "apex_agents"),
                it_bench_sre=_parse_float(chunk, "it_bench_sre"),
                mmmu_pro=_parse_float(chunk, "mmmu_pro"),
            )
        )

    records.sort(key=lambda model: model.intelligence_index or -1, reverse=True)
    return records


def fetch_homepage_html(url: str = AA_HOMEPAGE_URL, timeout: int = 60) -> str:
    response = requests.get(
        url,
        headers={"User-Agent": USER_AGENT},
        timeout=timeout,
    )
    response.raise_for_status()
    return response.text


def download_intelligence_data(output_path: Path | str | None = None) -> dict[str, Any]:
    html = fetch_homepage_html()
    models = parse_models_from_html(html)

    payload = {
        "source": {
            "name": "Artificial Analysis",
            "url": AA_HOMEPAGE_URL,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "method": "homepage_embedded_payload",
            "attribution": "Data from https://artificialanalysis.ai",
        },
        "evaluations": [
            {
                "name": evaluation.name,
                "field": evaluation.field,
                "description": evaluation.description,
                "url": f"https://artificialanalysis.ai{evaluation.url_path}",
            }
            for evaluation in INTELLIGENCE_EVALUATIONS
        ],
        "models": [asdict(model) for model in models],
    }

    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload