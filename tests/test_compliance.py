# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 ashminp02
import pytest

from safetyai.vision.compliance import Detection, ZonePolicy, evaluate


@pytest.fixture
def policy():
    return ZonePolicy.load()


def person(x1, y1=0, w=100, h=300, conf=0.9):
    return Detection("Person", conf, (x1, y1, x1 + w, y1 + h))


def item(label, x1, y1, w=40, h=40, conf=0.8):
    return Detection(label, conf, (x1, y1, x1 + w, y1 + h))


def test_compliant_worker(policy):
    dets = [person(0), item("helmet", 30, 0), item("vest", 20, 80, 60, 80),
            item("boots", 20, 260)]
    r = evaluate(dets, policy, "construction")
    assert r.people[0].compliant
    assert r.compliance_rate == 1.0
    assert r.violations == []


def test_explicit_missing_helmet(policy):
    dets = [person(0), item("no_helmet", 30, 0), item("vest", 20, 80, 60, 80),
            item("boots", 20, 260)]
    r = evaluate(dets, policy, "construction")
    assert r.people[0].missing == ["helmet"]
    assert "Person 1: missing helmet" in r.violations


def test_items_assigned_to_correct_person(policy):
    dets = [person(0), person(500),
            item("helmet", 30, 0), item("vest", 20, 80, 60, 80), item("boots", 20, 260),
            item("no_helmet", 530, 0), item("vest", 520, 80, 60, 80), item("boots", 520, 260)]
    r = evaluate(dets, policy, "construction")
    assert r.people[0].compliant
    assert r.people[1].missing == ["helmet"]
    assert r.compliance_rate == 0.5


def test_zone_specific_rules(policy):
    # Missing goggles is fine on construction site, a violation in the welding bay.
    dets = [person(0), item("helmet", 30, 0), item("vest", 20, 80, 60, 80),
            item("boots", 20, 260), item("no_goggle", 35, 20, 30, 15), item("gloves", 0, 150)]
    assert evaluate(dets, policy, "construction").people[0].compliant
    weld = evaluate(dets, policy, "welding_bay").people[0]
    assert weld.missing == ["goggles"]


def test_unseen_required_item_is_flagged_in_strict_mode(policy):
    policy.strict_ppe = ["helmet", "vest", "boots", "gloves", "goggles"]
    r = evaluate([person(0), item("helmet", 30, 0)], policy, "construction")
    assert r.people[0].not_detected == ["boots", "vest"]


def test_forklift_proximity(policy):
    full_ppe = [item("helmet", 30, 0), item("vest", 20, 80, 60, 80), item("boots", 20, 260)]
    near = evaluate([person(0), *full_ppe, Detection("forklift", 0.9, (150, 0, 400, 300))],
                    policy)
    far = evaluate([person(0), *full_ppe, Detection("forklift", 0.9, (2000, 0, 2300, 300))],
                   policy)
    assert near.people[0].near_forklift and not near.people[0].compliant
    assert not far.people[0].near_forklift


def test_low_confidence_ignored(policy):
    r = evaluate([person(0, conf=0.1)], policy)
    assert r.people == []


def test_unknown_zone(policy):
    with pytest.raises(KeyError):
        evaluate([], policy, "moon_base")


def test_duplicate_person_boxes_merged(policy):
    dets = [person(0), Detection("Person", 0.8, (10, 10, 90, 150))]  # partial box inside
    assert len(evaluate(dets, policy).people) == 1


def test_default_only_missing_helmet_flagged_when_unseen(policy):
    # Boots/vest not seen (maybe hidden): no alert. Helmet not seen: alert.
    r = evaluate([person(0)], policy, "construction")
    assert r.people[0].not_detected == ["helmet"]
    r = evaluate([person(0), item("helmet", 30, 0)], policy, "construction")
    assert r.people[0].compliant


def test_tiny_far_away_person_not_judged_on_unseen_items(policy):
    policy.min_person_height_px = 80
    tiny = person(0, w=20, h=50)
    assert evaluate([tiny], policy, "construction").people[0].compliant
    # ...but an explicitly detected violation still counts
    r = evaluate([tiny, item("no_helmet", 2, 0, 15, 10)], policy, "construction")
    assert r.people[0].missing == ["helmet"]


def test_far_worker_behind_forklift_is_not_near(policy):
    # Small, distant worker whose box touches the forklift in the image but stands
    # much further back (ground line 150 px above the forklift's).
    far = person(200, y1=100, w=20, h=50)  # bottom at y=150
    forklift = Detection("forklift", 0.9, (100, 140, 230, 300))
    assert not evaluate([far, forklift], policy).people[0].near_forklift


def test_forklift_driver_is_not_flagged(policy):
    driver = person(120, y1=160, w=40, h=100)
    forklift = Detection("forklift", 0.9, (100, 140, 230, 300))
    assert not evaluate([driver, forklift], policy).people[0].near_forklift
