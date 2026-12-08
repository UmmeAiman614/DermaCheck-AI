"""Approved, locally stored fact sheets for the seven categories.

The fact sheets are the *only* medical content the LLM may use.  They are
written from the named sources listed at the bottom of each Markdown file and
are version-controlled in ``fact_sheets/``.

No web search happens at prediction time.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from config import config

FACT_PATTERN = re.compile(r"^-\s+\*\*(F\d+)\*\*\s+(.+?)\s*$")
HEADER_PATTERN = re.compile(r"^#\s+([A-Z]+)\s+[—-]\s+(.+?)\s*$")


@dataclass(frozen=True)
class Fact:
    fact_id: str
    text: str


@dataclass(frozen=True)
class FactSheet:
    code: str
    name: str
    overview: str
    facts: Tuple[Fact, ...]
    characteristics: Tuple[str, ...]
    reminder: str
    references: Tuple[str, ...]
    source_path: Path = field(default=Path())

    def fact(self, fact_id: str) -> Optional[Fact]:
        return next((fact for fact in self.facts if fact.fact_id == fact_id), None)

    def fact_texts(self) -> List[str]:
        return [fact.text for fact in self.facts]

    def grounding_text(self) -> str:
        """All approved text used for numeric/claim checks."""

        parts = [self.overview, *self.fact_texts(), *self.characteristics]
        return "\n".join(parts)

    def prompt_text(self) -> str:
        """Compact fact sheet representation passed to the LLM."""

        lines = [
            f"Category code: {self.code}",
            f"Category name: {self.name}",
            f"Overview: {self.overview}",
            "Approved facts (quote the fact text exactly when using it):",
        ]
        lines.extend(f"{fact.fact_id}: {fact.text}" for fact in self.facts)
        return "\n".join(lines)

    def to_public_dict(self) -> Dict[str, object]:
        return {
            "code": self.code,
            "name": self.name,
            "overview": self.overview,
            "facts": [{"fact_id": f.fact_id, "text": f.text} for f in self.facts],
            "characteristics": list(self.characteristics),
            "reminder": self.reminder,
            "references": list(self.references),
        }


def parse_fact_sheet(path: Path) -> FactSheet:
    """Parse one Markdown fact sheet, raising ValueError on structural errors."""

    path = Path(path)
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    header_code = None
    header_name = None
    overview_lines: List[str] = []
    facts: List[Fact] = []
    characteristics: List[str] = []
    reminder_lines: List[str] = []
    references: List[str] = []

    section = "header"
    for line in lines:
        header_match = HEADER_PATTERN.match(line)
        if header_match and header_code is None:
            header_code = header_match.group(1).strip().upper()
            header_name = header_match.group(2).strip()
            continue
        if line.startswith("## "):
            section = line[3:].strip().lower()
            continue
        stripped = line.strip()
        if not stripped:
            continue
        if section == "overview":
            overview_lines.append(stripped)
        elif section.startswith("approved educational facts"):
            match = FACT_PATTERN.match(stripped)
            if match:
                facts.append(Fact(match.group(1), match.group(2).strip()))
        elif section.startswith("characteristics"):
            if stripped.startswith("- "):
                characteristics.append(stripped[2:].strip())
        elif section.startswith("professional assessment"):
            reminder_lines.append(stripped)
        elif section.startswith("references"):
            references.append(stripped)

    if not header_code or header_code not in config.LABEL_ORDER:
        raise ValueError(f"Fact sheet {path.name} has an invalid category header")
    if header_code != path.stem:
        raise ValueError(
            f"Fact sheet filename {path.name} does not match header {header_code}"
        )
    if len(facts) < 3:
        raise ValueError(f"Fact sheet {path.name} needs at least three numbered facts")
    if not overview_lines or not references:
        raise ValueError(f"Fact sheet {path.name} is missing overview or references")

    return FactSheet(
        code=header_code,
        name=header_name or config.LABEL_INFO[header_code]["name"],
        overview=" ".join(overview_lines),
        facts=tuple(facts),
        characteristics=tuple(characteristics),
        reminder=" ".join(reminder_lines),
        references=tuple(references),
        source_path=path,
    )


@lru_cache(maxsize=1)
def load_all_fact_sheets(
    directory: Path = config.FACT_SHEET_DIR,
) -> Dict[str, FactSheet]:
    """Load and validate all seven fact sheets exactly once per process."""

    directory = Path(directory)
    sheets: Dict[str, FactSheet] = {}
    for code in config.LABEL_ORDER:
        path = directory / f"{code}.md"
        if not path.exists():
            raise FileNotFoundError(
                f"Approved fact sheet missing: {path}. All seven categories are "
                "required."
            )
        sheets[code] = parse_fact_sheet(path)
    return sheets


def get_fact_sheet(code: str, directory: Path = config.FACT_SHEET_DIR) -> FactSheet:
    code = str(code).upper().strip()
    sheets = load_all_fact_sheets(directory)
    if code not in sheets:
        raise KeyError(f"Unknown category code: {code}")
    return sheets[code]


def fact_sheet_version(directory: Path = config.FACT_SHEET_DIR) -> str:
    """Stable version string derived from the fact-sheet contents."""

    import hashlib

    digest = hashlib.sha256()
    for code in config.LABEL_ORDER:
        path = Path(directory) / f"{code}.md"
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def build_static_explanation(sheet: FactSheet) -> Dict[str, object]:
    """Static, approved fallback that satisfies the same output schema."""

    return {
        "summary": (
            f"{sheet.name} ({sheet.code}). {sheet.overview} "
            "The information below comes from the approved educational fact "
            "sheet for this category."
        ),
        "key_facts": [
            {"fact_id": fact.fact_id, "text": fact.text}
            for fact in sheet.facts[:4]
        ],
        "limits": (
            "This is general educational information, not a diagnosis. The "
            "model score is not a calibrated probability and cannot tell you "
            "whether a skin condition is present. Only a qualified healthcare "
            "professional can assess a skin lesion."
        ),
        "see_a_professional": (
            "Please consult a qualified healthcare professional, such as a "
            "dermatologist or doctor, about any skin concern. Do not use this "
            "application for medical decisions."
        ),
    }
