#!/usr/bin/env python3
"""Create a deterministic sparse-temporal TJSens training split.

Use a supplied frame list, or select frames whose ``source_sequence_order``
satisfies ``order % period == offset`` using a source mapping. It writes the
frame list, filtered infos, statistics, and an optional ground-truth database.
"""

import argparse
import csv
import json
import pickle
from collections import Counter
from pathlib import Path


_DENSITY_MAX = {
    "Car": (32, 342),
    "Pedestrian": (14, 109),
    "Cyclist": (18, 121),
    "Truck": (91, 821),
}


def _read_mapping(mapping_path, split, period, offset):
    selected = []
    with mapping_path.open(newline="") as f:
        for row in csv.DictReader(f):
            if row.get("split") != split:
                continue
            order = int(row["source_sequence_order"])
            if order % period != offset:
                continue
            selected.append((str(row["frame_id"]).zfill(6), row["source_sequence"]))
    return selected


def _stats(infos, selected, period, offset, total_train_frames, frame_list=None):
    classes = Counter()
    distances = Counter()
    density = Counter()
    by_sequence = Counter(seq for _, seq in selected if seq is not None)
    for info in infos:
        ann = info.get("annos", {})
        names = ann.get("name", [])
        boxes = ann.get("gt_boxes_lidar", [])
        points_per_gt = ann.get("num_points_in_gt", [])
        for i, raw_name in enumerate(names):
            name = str(raw_name)
            if name == "DontCare":
                continue
            classes[name] += 1
            if i < len(boxes):
                box = boxes[i]
                distance = float((float(box[0]) ** 2 + float(box[1]) ** 2) ** 0.5)
                distance_bucket = (
                    "0_30m" if distance < 30 else
                    "30_50m" if distance < 50 else
                    "50m_inf"
                )
                distances[f"{name}:{distance_bucket}"] += 1
            # Match the existing TJSens reporting: valid classes are bucketed
            # by their upper point-count thresholds; very sparse (<5 point)
            # objects remain in the hard bucket for summary purposes.
            point_count = int(points_per_gt[i]) if i < len(points_per_gt) else 0
            if name in _DENSITY_MAX:
                hard_max, medium_max = _DENSITY_MAX[name]
                level = (
                    "hard" if point_count <= hard_max else
                    "medium" if point_count <= medium_max else
                    "easy"
                )
            else:
                level = "unknown"
            density[f"{name}:{level}"] += 1
    return {
        "protocol": "provided frame list" if frame_list else "per-sequence frame index modulo period equals offset",
        "offset": offset,
        "period": period,
        "source_mapping": None if frame_list else "timestamp_mapping.csv",
        "source_frame_list": str(frame_list) if frame_list else None,
        "source_split": "train",
        "total_train_frames": total_train_frames,
        "selected_frames": len(infos),
        "selected_ratio": len(infos) / max(total_train_frames, 1),
        "sequence_count": len(by_sequence) if not frame_list else None,
        "frames_per_sequence": dict(sorted(by_sequence.items())),
        "class_instances": dict(sorted(classes.items())),
        "distance_instances": dict(sorted(distances.items())),
        "density_instances": dict(sorted(density.items())),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/tjsens"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--mapping", type=Path, default=None)
    source.add_argument("--frame-list", type=Path, default=None,
                        help="use an existing frame list instead of a sequence mapping")
    parser.add_argument("--info", type=Path, default=None)
    parser.add_argument("--period", type=int, default=5)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--split", default="train")
    parser.add_argument("--tag", default=None)
    parser.add_argument("--create-db", action="store_true",
                        help="also build a GT database using only the selected infos")
    args = parser.parse_args()
    if args.period <= 0 or not 0 <= args.offset < args.period:
        raise ValueError("offset must satisfy 0 <= offset < period and period > 0")

    mapping = args.mapping or (args.root / "timestamp_mapping.csv")
    info_path = args.info or (args.root / "tjsens_infos_train.pkl")
    tag = args.tag or f"temporal_{100 / args.period:g}_offset{args.offset}"
    list_path = args.root / "ImageSets" / f"tjsens_train_{tag}.txt"
    subset_info_path = args.root / f"tjsens_infos_train_{tag}.pkl"
    stats_path = args.root / f"tjsens_train_{tag}_stats.json"

    if args.frame_list:
        frame_ids = [line.strip().zfill(6) for line in args.frame_list.read_text().splitlines()
                     if line.strip() and not line.lstrip().startswith("#")]
        if len(frame_ids) != len(set(frame_ids)):
            raise ValueError("frame list contains duplicate IDs")
        selected = [(frame_id, None) for frame_id in frame_ids]
    else:
        selected = _read_mapping(mapping, args.split, args.period, args.offset)
    selected_ids = {frame_id for frame_id, _ in selected}
    with info_path.open("rb") as f:
        all_infos = pickle.load(f)
    subset = [
        info for info in all_infos
        if str(info["point_cloud"]["lidar_idx"]).zfill(6) in selected_ids
    ]
    found_ids = {str(info["point_cloud"]["lidar_idx"]).zfill(6) for info in subset}
    missing = sorted(selected_ids - found_ids)
    if missing:
        raise RuntimeError(f"mapping selected IDs missing from info pickle: {missing[:10]}")
    if not subset:
        raise RuntimeError("the selected split is empty")

    list_path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(sorted(found_ids)) + "\n"
    if args.frame_list and list_path.resolve() == args.frame_list.resolve():
        if list_path.read_text().splitlines() != content.splitlines():
            raise ValueError("refusing to overwrite the input frame list")
    else:
        list_path.write_text(content)
    with subset_info_path.open("wb") as f:
        pickle.dump(subset, f)
    stats = _stats(
        subset,
        [(frame, seq) for frame, seq in selected if frame in found_ids],
        args.period,
        args.offset,
        len(all_infos),
        frame_list=args.frame_list,
    )
    stats["files"] = {
        "frame_list": str(list_path),
        "subset_infos": str(subset_info_path),
    }
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n")
    if args.create_db:
        # The database helper only needs these dataset paths; avoiding a full
        # DatasetTemplate construction keeps this utility independent of a
        # particular model YAML.
        from pcdet.datasets.tjsens.tjsens_dataset import TjsensDataset
        dataset = TjsensDataset.__new__(TjsensDataset)
        dataset.root_path = args.root
        dataset.root_split_path = args.root / "training"
        dataset.create_groundtruth_database(
            info_path=subset_info_path,
            used_classes=["Car", "Pedestrian", "Cyclist"],
            split=f"train_{tag}",
        )
    print(json.dumps({
        "list": str(list_path),
        "info": str(subset_info_path),
        "stats": str(stats_path),
        "selected": len(subset),
        "total": len(all_infos),
    }, indent=2))


if __name__ == "__main__":
    main()
