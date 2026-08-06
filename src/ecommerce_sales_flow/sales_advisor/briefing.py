"""Loader for the store's sales_briefing.txt.

The file has two sections so the two numeric knobs that control the
conversation loop stay deterministic (parsed by Python) instead of being
inferred by the LLM from prose, while everything else stays free-form text
handed straight to the agent:

    [settings]
    max_turns_per_round: 4
    candidate_cap: 8

    [briefing]
    Free-form guidance for how the advisor should run the conversation...
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DEFAULT_MAX_TURNS_PER_ROUND = 4
DEFAULT_CANDIDATE_CAP = 8


@dataclass
class Briefing:
    max_turns_per_round: int
    candidate_cap: int
    guidance_text: str


def load_briefing(path: str | Path) -> Briefing:
    text = Path(path).read_text(encoding="utf-8")

    settings_block = ""
    guidance_block = text
    if "[settings]" in text and "[briefing]" in text:
        _, rest = text.split("[settings]", 1)
        settings_block, guidance_block = rest.split("[briefing]", 1)

    settings: dict[str, str] = {}
    for line in settings_block.strip().splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        key, _, value = line.partition(":")
        settings[key.strip()] = value.strip()

    def _int_setting(key: str, default: int) -> int:
        raw = settings.get(key)
        if raw is None:
            return default
        try:
            return int(raw)
        except ValueError:
            return default

    return Briefing(
        max_turns_per_round=_int_setting("max_turns_per_round", DEFAULT_MAX_TURNS_PER_ROUND),
        candidate_cap=_int_setting("candidate_cap", DEFAULT_CANDIDATE_CAP),
        guidance_text=guidance_block.strip(),
    )
