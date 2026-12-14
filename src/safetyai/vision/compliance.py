# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 ashminp02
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
Polygon = list[tuple[float, float]]      # (x, y) vertices, normalised to 0..1 of the frame


@dataclass
class Detection:
    label: str
    confidence: float
    box: Box
    track_id: int | None = None  # set when a tracker (ByteTrack) follows the object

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
    restricted_areas: list[str] = field(default_factory=list)

    @property
    def issues(self) -> list[str]:
        """Machine-readable violation codes, used for alert de-duplication and storage."""
        out = [f"missing:{i}" for i in self.missing]
        out += [f"unseen:{i}" for i in self.not_detected]
        if self.near_forklift:
            out.append("near_forklift")
        out += [f"restricted:{a}" for a in self.restricted_areas]
        return out

    @property
    def compliant(self) -> bool:
        return not self.issues


ISSUE_TEXT = {
    "missing": "missing {}",
    "unseen": "{} not visible",
    "restricted": "inside restricted area '{}'",
}


def describe_issue(code: str) -> str:
    if code == "near_forklift":
        return "too close to forklift"
    kind, _, arg = code.partition(":")
    return ISSUE_TEXT[kind].format(arg)


@dataclass
class ComplianceReport:
    zone: str
    required_ppe: list[str]
    people: list[PersonStatus] = field(default_factory=list)
    forklifts: int = 0

    @property
    def violations(self) -> list[str]:
        return [f"Person {p.person_id}: {describe_issue(c)}" for p in self.people
                for c in p.issues]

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
            raw["issues"] = p.issues
        return d


@dataclass
class ZonePolicy:
    zones: dict[str, list[str]]
    default_zone: str
    forklift_distance: float = 1.0
    min_confidence: float = 0.45
    # Required items that raise an alert when simply not seen (not only when "no_<item>" is
    # detected). Helmets are large and at head height, so almost always visible; boots and
    # gloves are often hidden, so by default they alert only on explicit "no_" detections.
    strict_ppe: list[str] = field(default_factory=lambda: ["helmet"])
    # People smaller than this (pixels) are not judged on unseen items. 0 = judge everyone
    # (best on the Construction-PPE validation set; raise it for very wide-angle cameras).
    min_person_height_px: float = 0.0
    restricted_areas: dict[str, Polygon] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path = CONFIGS_DIR / "zone_policy.yaml") -> ZonePolicy:
        cfg = yaml.safe_load(Path(path).read_text())
        return cls(
            zones={k: v["required_ppe"] for k, v in cfg["zones"].items()},
            default_zone=cfg["default_zone"],
            forklift_distance=cfg.get("forklift_proximity_person_heights", 1.0),
            min_confidence=cfg.get("min_confidence", 0.45),
            strict_ppe=list(cfg.get("strict_ppe", ["helmet"])),
            min_person_height_px=cfg.get("min_person_height_px", 0.0),
            restricted_areas={k: [tuple(pt) for pt in v]
                              for k, v in (cfg.get("restricted_areas") or {}).items()},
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


def near_forklift(person: Box, forklift: Box, distance: float) -> bool:
    """Ground-plane proximity check for a fixed CCTV camera.

    In a 2D image a far-away worker can overlap a nearby forklift. Objects on the same floor
    at a similar distance from the camera have their ground contact (box bottom) at a similar
    image height, so both the horizontal gap and the ground-line difference must be within
    ``distance`` person-heights. The forklift's own driver (box mostly inside the forklift)
    is not a pedestrian and is ignored.
    """
    height = max(1e-9, person[3] - person[1])
    if _overlap_fraction(person, forklift) >= 0.5:
        return False
    horizontal_gap = max(0.0, max(person[0], forklift[0]) - min(person[2], forklift[2]))
    ground_gap = abs(person[3] - forklift[3])
    return horizontal_gap <= distance * height and ground_gap <= distance * height


def point_in_polygon(x: float, y: float, poly: Polygon) -> bool:
    """Ray casting test; ``poly`` and the point use the same coordinate system."""
    inside = False
    n = len(poly)
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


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
             min_overlap: float = 0.5, image_size: tuple[int, int] | None = None
             ) -> ComplianceReport:
    """Apply ``policy`` to one frame's detections.

    ``image_size`` (width, height) is needed to check restricted-area polygons.
    """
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
        big_enough = person.box[3] - person.box[1] >= policy.min_person_height_px
        not_detected = (sorted((set(required) & set(policy.strict_ppe))
                               - set(wearing) - set(missing))
                        if big_enough else [])
        near = any(near_forklift(person.box, f.box, policy.forklift_distance)
                   for f in forklifts)
        areas = []
        if image_size and policy.restricted_areas:
            # A person is "in" an area where their feet are: bottom-centre of the box.
            fx = (person.box[0] + person.box[2]) / 2 / image_size[0]
            fy = person.box[3] / image_size[1]
            areas = [name for name, poly in policy.restricted_areas.items()
                     if point_in_polygon(fx, fy, poly)]
        pid = person.track_id if person.track_id is not None else i + 1
        # Only items this zone requires count as violations (no goggles is fine on a
        # construction site, not in a welding bay).
        report.people.append(PersonStatus(pid, person.box, wearing,
                                          [m for m in missing if m in required],
                                          not_detected, near, areas))
    return report
