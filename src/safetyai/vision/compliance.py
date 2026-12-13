"""PPE compliance logic on top of raw object detections.

The detector finds boxes for people, PPE items (helmet, vest, ...), explicit violations
(no_helmet, no_vest, ...) and forklifts. This module assigns items to people and applies a
zone policy, so the same model can serve sites with different PPE rules.
Kept free of deep-learning imports so it is fast to unit-test.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from safetyai.config import CONFIGS_DIR

PPE_ITEMS = ["helmet", "gloves", "vest", "boots", "goggles"]
VIOLATION_TO_ITEM = {
    "no_helmet": "helmet", "no_gloves": "gloves", "no_vest": "vest",
    "no_boots": "boots", "no_goggle": "goggles", "no_goggles": "goggles",
}
PERSON = "person"
FORKLIFT = "forklift"

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


@dataclass
class Detection:
    label: str
    confidence: float
    box: Box

    def __post_init__(self) -> None:
        self.label = self.label.lower()


@dataclass
class PersonStatus:
    person_id: int
    box: Box
    wearing: list[str]
    missing: list[str]            # explicitly detected as not worn (no_* class)
    not_detected: list[str]       # required, but neither worn nor missing was seen
    near_forklift: bool

    @property
    def compliant(self) -> bool:
        return not self.missing and not self.not_detected and not self.near_forklift


@dataclass
class ComplianceReport:
    zone: str
    required_ppe: list[str]
    people: list[PersonStatus] = field(default_factory=list)
    forklifts: int = 0

    @property
    def violations(self) -> list[str]:
        out = []
        for p in self.people:
            out += [f"Person {p.person_id}: missing {item}" for item in p.missing]
            out += [f"Person {p.person_id}: {item} not visible" for item in p.not_detected]
            if p.near_forklift:
                out.append(f"Person {p.person_id}: too close to forklift")
        return out

    @property
    def compliance_rate(self) -> float:
        if not self.people:
            return 1.0
        return sum(p.compliant for p in self.people) / len(self.people)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["violations"] = self.violations
        d["compliance_rate"] = round(self.compliance_rate, 3)
        for p, raw in zip(self.people, d["people"]):
            raw["compliant"] = p.compliant
        return d


@dataclass
class ZonePolicy:
    zones: dict[str, list[str]]
    default_zone: str
    forklift_distance: float = 1.0
    min_confidence: float = 0.35

    @classmethod
    def load(cls, path: Path = CONFIGS_DIR / "zone_policy.yaml") -> ZonePolicy:
        cfg = yaml.safe_load(Path(path).read_text())
        return cls(
            zones={k: v["required_ppe"] for k, v in cfg["zones"].items()},
            default_zone=cfg["default_zone"],
            forklift_distance=cfg.get("forklift_proximity_person_heights", 1.0),
            min_confidence=cfg.get("min_confidence", 0.35),
        )

    def required(self, zone: str | None) -> list[str]:
        zone = zone or self.default_zone
        if zone not in self.zones:
            raise KeyError(f"Unknown zone {zone!r}; known: {sorted(self.zones)}")
        return self.zones[zone]


def _overlap_fraction(inner: Box, outer: Box) -> float:
    """Fraction of ``inner``'s area that lies inside ``outer``."""
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = max(1e-9, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / area


def _box_gap(a: Box, b: Box) -> float:
    """Shortest distance between two boxes (0 if they overlap)."""
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return (dx**2 + dy**2) ** 0.5


def _dedupe_people(people: list[Detection], max_inside: float = 0.8) -> list[Detection]:
    """Drop a person box that lies mostly inside a larger one (duplicate / partial box)."""
    people = sorted(people, key=lambda d: (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]),
                    reverse=True)
    kept: list[Detection] = []
    for p in people:
        if all(_overlap_fraction(p.box, k.box) < max_inside for k in kept):
            kept.append(p)
    return sorted(kept, key=lambda d: d.box[0])  # stable left-to-right numbering


def evaluate(detections: list[Detection], policy: ZonePolicy, zone: str | None = None,
             min_overlap: float = 0.5) -> ComplianceReport:
    zone = zone or policy.default_zone
    required = policy.required(zone)
    dets = [d for d in detections if d.confidence >= policy.min_confidence]
    people = _dedupe_people([d for d in dets if d.label == PERSON])
    forklifts = [d for d in dets if d.label == FORKLIFT]
    items = [d for d in dets if d.label in PPE_ITEMS or d.label in VIOLATION_TO_ITEM]

    # Assign each item/violation box to the single person that contains most of it.
    assigned: dict[int, list[Detection]] = {i: [] for i in range(len(people))}
    for item in items:
        scores = [_overlap_fraction(item.box, p.box) for p in people]
        if scores and max(scores) >= min_overlap:
            assigned[scores.index(max(scores))].append(item)

    report = ComplianceReport(zone=zone, required_ppe=list(required), forklifts=len(forklifts))
    for i, person in enumerate(people):
        labels = {d.label for d in assigned[i]}
        wearing = sorted(lbl for lbl in labels if lbl in PPE_ITEMS)
        missing = sorted({VIOLATION_TO_ITEM[lbl] for lbl in labels if lbl in VIOLATION_TO_ITEM}
                         - set(wearing))
        not_detected = sorted(set(required) - set(wearing) - set(missing))
        height = person.box[3] - person.box[1]
        near = any(_box_gap(person.box, f.box) <= policy.forklift_distance * height
                   for f in forklifts)
        # Only items this zone requires count as violations (no goggles is fine on a
        # construction site, not in a welding bay).
        report.people.append(PersonStatus(i + 1, person.box, wearing,
                                          [m for m in missing if m in required],
                                          not_detected, near))
    return report
