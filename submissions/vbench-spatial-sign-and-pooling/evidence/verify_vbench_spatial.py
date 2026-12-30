#!/usr/bin/env python3
"""
Standalone, zero-dependency (Python 3.9+ stdlib-only) verification script for
VBench `vbench/spatial_relationship.py` (Vchitect/VBench @ fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490).

Modes:
  - Default (offline): runs the exact logic reproduced verbatim from
    `vbench/spatial_relationship.py` lines 25-83 and 98-115.
  - Optional `--repo-path <dir>`: AST-loads and executes `get_position_score` and
    `check_generate` directly from `<dir>/vbench/spatial_relationship.py`, and
    audits `<dir>/vbench/VBench_full_info.json` if present.

License: MITNC-1.0 (original script code).
"""
import argparse
import ast
import json
from collections import Counter
from pathlib import Path


def embedded_get_position_score(locality, obj1, obj2, iou_threshold=0.1):
    # Reproduces Vchitect/VBench @ fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490
    # vbench/spatial_relationship.py:25-83 verbatim.
    box1 = {
        'x_min': obj1[0],
        'y_min': obj1[1],
        'x_max': obj1[2],
        'y_max': obj1[3],
        'width': obj1[2] - obj1[0],
        'height': obj1[3] - obj1[1]
    }
    box2 = {
        'x_min': obj2[0],
        'y_min': obj2[1],
        'x_max': obj2[2],
        'y_max': obj2[3],
        'width': obj2[2] - obj2[0],
        'height': obj2[3] - obj2[1]
    }
    box1_center = ((box1['x_min'] + box1['x_max']) / 2, (box1['y_min'] + box1['y_max']) / 2)
    box2_center = ((box2['x_min'] + box2['x_max']) / 2, (box2['y_min'] + box2['y_max']) / 2)
    x_distance = box2_center[0] - box1_center[0]
    y_distance = box2_center[1] - box1_center[1]

    x_overlap = max(0, min(box1['x_max'], box2['x_max']) - max(box1['x_min'], box2['x_min']))
    y_overlap = max(0, min(box1['y_max'], box2['y_max']) - max(box1['y_min'], box2['y_min']))
    intersection = x_overlap * y_overlap
    box1_area = (box1['x_max'] - box1['x_min']) * (box1['y_max'] - box1['y_min'])
    box2_area = (box2['x_max'] - box2['x_min']) * (box2['y_max'] - box2['y_min'])
    union = box1_area + box2_area - intersection
    iou = intersection / union

    score = 0
    if locality in 'on the right of' or locality in 'on the left of':
        if abs(x_distance) > abs(y_distance) and iou < iou_threshold:
            score = 1
        elif abs(x_distance) > abs(y_distance) and iou >= iou_threshold:
            score = iou_threshold / iou
        else:
            score = 0
    elif locality in 'on the bottom of' or locality in 'on the top of':
        if abs(y_distance) > abs(x_distance) and iou < iou_threshold:
            score = 1
        elif abs(y_distance) > abs(x_distance) and iou >= iou_threshold:
            score = iou_threshold / iou
        else:
            score = 0
    return score


def embedded_check_generate(key_info, predictions):
    # Reproduces Vchitect/VBench @ fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490
    # vbench/spatial_relationship.py:98-115 verbatim.
    key_a = key_info['object_a']
    key_b = key_info['object_b']
    relation = key_info['relationship']
    frame_score = []
    for frame_pred in predictions:
        frame_obj_locats = []
        cur_score = [0]
        for item in frame_pred:
            if (key_a == item[0]) or (key_b == item[0]):
                frame_obj_locats.append(item[1])
            for c_obj1 in range(len(frame_obj_locats) - 1):
                for c_obj2 in range(c_obj1 + 1, len(frame_obj_locats)):
                    score_obj1_obj2 = embedded_get_position_score(
                        relation, frame_obj_locats[c_obj1], frame_obj_locats[c_obj2]
                    )
                    cur_score.append(score_obj1_obj2)
        frame_score.append(max(cur_score))
    return frame_score


def load_vbench_functions_from_repo(py_path: Path):
    source = py_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(py_path))
    wanted = {"get_position_score", "check_generate"}
    selected = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    if {n.name for n in selected} != wanted:
        raise ValueError(f"Missing expected functions {wanted} in {py_path}")
    mod = ast.Module(body=selected, type_ignores=[])
    ns = {}
    exec(compile(mod, str(py_path), "exec"), ns)
    return ns["get_position_score"], ns["check_generate"]


def reference_position_score(locality, box_a, box_b, iou_threshold=0.1):
    """Signed, ordered (object_a relative to object_b) spatial rule (image coords: y-down)."""
    cx_a = (box_a[0] + box_a[2]) / 2.0
    cy_a = (box_a[1] + box_a[3]) / 2.0
    cx_b = (box_b[0] + box_b[2]) / 2.0
    cy_b = (box_b[1] + box_b[3]) / 2.0
    dx = cx_a - cx_b  # <0 means a is left of b; >0 means a is right of b
    dy = cy_a - cy_b  # <0 means a is above/top of b; >0 means a is below/bottom of b

    x_ov = max(0, min(box_a[2], box_b[2]) - max(box_a[0], box_b[0]))
    y_ov = max(0, min(box_a[3], box_b[3]) - max(box_a[1], box_b[1]))
    inter = x_ov * y_ov
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    iou = inter / union

    ok = False
    if locality == "on the left of":
        ok = dx < 0 and abs(dx) > abs(dy)
    elif locality == "on the right of":
        ok = dx > 0 and abs(dx) > abs(dy)
    elif locality == "on the top of":
        ok = dy < 0 and abs(dy) > abs(dx)
    elif locality == "on the bottom of":
        ok = dy > 0 and abs(dy) > abs(dx)
    if not ok:
        return 0.0
    return 1.0 if iou < iou_threshold else iou_threshold / iou


def reference_check_generate(key_info, predictions):
    key_a = key_info["object_a"]
    key_b = key_info["object_b"]
    rel = key_info["relationship"]
    scores = []
    for frame_pred in predictions:
        boxes_a = [item[1] for item in frame_pred if item[0] == key_a]
        boxes_b = [item[1] for item in frame_pred if item[0] == key_b]
        cur = [0.0]
        for ba in boxes_a:
            for bb in boxes_b:
                if ba is bb:
                    continue
                cur.append(reference_position_score(rel, ba, bb))
        scores.append(max(cur))
    return scores


def main():
    parser = argparse.ArgumentParser(description="Verify VBench spatial_relationship.py logic.")
    parser.add_argument(
        "--repo-path",
        type=Path,
        default=None,
        help="Optional path to a local checkout of Vchitect/VBench to AST-load directly.",
    )
    args = parser.parse_args()

    if args.repo_path is not None:
        sr_path = args.repo_path / "vbench" / "spatial_relationship.py"
        vb_pos_score, vb_check_gen = load_vbench_functions_from_repo(sr_path)
        mode_label = f"AST-loaded from {sr_path}"
    else:
        vb_pos_score, vb_check_gen = embedded_get_position_score, embedded_check_generate
        mode_label = "embedded verbatim mirror (offline mode)"

    cases = [
        (
            "CONTROL-1: bicycle strictly LEFT of car ('on the left of')",
            {"object_a": "bicycle", "object_b": "car", "relationship": "on the left of"},
            [[["bicycle", [0, 0, 10, 10]], ["car", [20, 0, 30, 10]]]],
        ),
        (
            "CONTROL-2: car strictly RIGHT of bicycle ('on the right of')",
            {"object_a": "car", "object_b": "bicycle", "relationship": "on the right of"},
            [[["car", [20, 0, 30, 10]], ["bicycle", [0, 0, 10, 10]]]],
        ),
        (
            "CONTROL-3: oven strictly ABOVE toaster ('on the top of', y-down)",
            {"object_a": "oven", "object_b": "toaster", "relationship": "on the top of"},
            [[["oven", [0, 0, 10, 10]], ["toaster", [0, 20, 10, 30]]]],
        ),
        (
            "CONTROL-4: toaster strictly BELOW oven ('on the bottom of', y-down)",
            {"object_a": "toaster", "object_b": "oven", "relationship": "on the bottom of"},
            [[["toaster", [0, 20, 10, 30]], ["oven", [0, 0, 10, 10]]]],
        ),
        (
            "CONTROL-5: axis mismatch (vertical pair for 'on the left of')",
            {"object_a": "bicycle", "object_b": "car", "relationship": "on the left of"},
            [[["bicycle", [0, 0, 10, 10]], ["car", [0, 20, 10, 30]]]],
        ),
        (
            "CE-1a: SIGN INVERTED - bicycle RIGHT of car ('on the left of')",
            {"object_a": "bicycle", "object_b": "car", "relationship": "on the left of"},
            [[["bicycle", [20, 0, 30, 10]], ["car", [0, 0, 10, 10]]]],
        ),
        (
            "CE-1b: SIGN INVERTED - car LEFT of bicycle ('on the right of')",
            {"object_a": "car", "object_b": "bicycle", "relationship": "on the right of"},
            [[["car", [0, 0, 10, 10]], ["bicycle", [20, 0, 30, 10]]]],
        ),
        (
            "CE-1c: SIGN INVERTED - oven BELOW toaster ('on the top of')",
            {"object_a": "oven", "object_b": "toaster", "relationship": "on the top of"},
            [[["oven", [0, 20, 10, 30]], ["toaster", [0, 0, 10, 10]]]],
        ),
        (
            "CE-1d: SIGN INVERTED - toaster ABOVE oven ('on the bottom of')",
            {"object_a": "toaster", "object_b": "oven", "relationship": "on the bottom of"},
            [[["toaster", [0, 0, 10, 10]], ["oven", [0, 20, 10, 30]]]],
        ),
        (
            "CE-2: SAME-CLASS POOLING - 2x bicycle, 0x car ('bicycle on the left of car')",
            {"object_a": "bicycle", "object_b": "car", "relationship": "on the left of"},
            [[["bicycle", [0, 0, 10, 10]], ["bicycle", [20, 0, 30, 10]]]],
        ),
        (
            "CE-3: INVERTED + IoU=1/9 - bicycle overlaps car from RIGHT ('on the left of')",
            {"object_a": "bicycle", "object_b": "car", "relationship": "on the left of"},
            [[["bicycle", [8, 0, 18, 10]], ["car", [0, 0, 10, 10]]]],
        ),
    ]

    print(f"=== Mode: {mode_label} ===")
    for name, key_info, preds in cases:
        vb_val = vb_check_gen(key_info, preds)[0]
        ref_val = reference_check_generate(key_info, preds)[0]
        tag = "MATCH" if abs(vb_val - ref_val) < 1e-12 else "DIVERGE"
        print(f"[{tag:7s}] {name}")
        print(f"          VBench={vb_val:.4f} | Reference(signed+paired)={ref_val:.4f}")

    sub_empty = vb_pos_score("", [0, 0, 10, 10], [20, 0, 30, 10])
    sub_ref = reference_position_score("", [0, 0, 10, 10], [20, 0, 30, 10])
    print(
        f"[{'MATCH' if sub_empty == sub_ref else 'DIVERGE':7s}] "
        f"BONUS: empty locality='' with horizontal pair -> VBench={sub_empty:.4f} | Reference={sub_ref:.4f}"
    )

    s_lr = vb_pos_score("on the left of", [0, 0, 10, 10], [20, 0, 30, 10])
    s_rl = vb_pos_score("on the left of", [20, 0, 30, 10], [0, 0, 10, 10])
    s_tb = vb_pos_score("on the top of", [0, 0, 10, 10], [0, 20, 10, 30])
    s_bt = vb_pos_score("on the top of", [0, 20, 10, 30], [0, 0, 10, 10])
    assert s_lr == s_rl == 1 and s_tb == s_bt == 1
    print("\nSymmetry assertion PASSED: left(A,B)==left(B,A)==1 and top(A,B)==top(B,A)==1")

    print(f"Weight in Semantic Score: 1/9 = {1/9:.4%}")
    print(f"Weight in Total Score (QUALITY_WEIGHT=4, SEMANTIC_WEIGHT=1): (1/9)*(1/5) = {1/45:.4%}")

    if args.repo_path is not None:
        full_info_path = args.repo_path / "vbench" / "VBench_full_info.json"
        if full_info_path.is_file():
            full = json.loads(full_info_path.read_text(encoding="utf-8"))
            sr = [x for x in full if "spatial_relationship" in x.get("dimension", [])]
            rels = Counter()
            same_cls = 0
            for x in sr:
                inner = x["auxiliary_info"]["spatial_relationship"]["spatial_relationship"]
                rels[inner["relationship"]] += 1
                if inner["object_a"] == inner["object_b"]:
                    same_cls += 1
            canonical = {"on the left of", "on the right of", "on the top of", "on the bottom of"}
            non_canonical = [r for r in rels if r not in canonical]
            print(f"\n=== Audit of {full_info_path.name} ===")
            print(f"Total entries: {len(full)}, spatial_relationship entries: {len(sr)}")
            print(f"Relationship counts: {dict(rels)}")
            print(f"Same-class prompts (object_a == object_b): {same_cls}/{len(sr)}")
            print(f"Non-canonical relationship strings: {non_canonical}")


if __name__ == "__main__":
    main()
