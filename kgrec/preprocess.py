"""Prepare KGRec-music metadata and observed positives for a track simulator."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from io import TextIOWrapper
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import sklearn
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits


MUSIC_ROOT = "KGRec-dataset/KGRec-music/"


def load_music(archive_path):
    """Read observed positives and per-track tags from the Dataverse archive."""
    positives = defaultdict(set)
    tags_by_track = {}
    interaction_rows = 0
    with ZipFile(archive_path) as archive:
        with archive.open(MUSIC_ROOT + "implicit_lf_dataset.csv") as raw:
            rows = csv.reader(TextIOWrapper(raw, encoding="utf-8"), delimiter="\t")
            for user_id, track_id, label in rows:
                if label != "1":
                    raise ValueError(f"Expected a positive interaction on row {rows.line_num}")
                positives[int(user_id)].add(int(track_id))
                interaction_rows += 1

        for name in archive.namelist():
            if name.startswith(MUSIC_ROOT + "tags/") and name.endswith(".txt"):
                track_id = int(PurePosixPath(name).stem)
                tags_by_track[track_id] = set(archive.read(name).decode("utf-8").casefold().split())
    return positives, tags_by_track, interaction_rows


def make_track_features(track_ids, tags_by_track, max_tags):
    # Document frequency uses only known track metadata.
    frequency = Counter(tag for track_id in track_ids for tag in tags_by_track.get(track_id, ()))
    vocabulary = sorted(frequency, key=lambda tag: (-frequency[tag], tag))[:max_tags]
    if not vocabulary:
        raise ValueError("No tags found for the observed tracks")

    column = {tag: index for index, tag in enumerate(vocabulary)}
    features = np.zeros((len(track_ids), len(vocabulary)))
    for index, track_id in enumerate(track_ids):
        for tag in tags_by_track.get(track_id, ()):
            if tag in column:
                features[index, column[tag]] = 1
    return normalize(features), vocabulary


def split_and_profile(user_ids, positives, track_ids, track_features, holdout_fraction, seed):
    rng = np.random.default_rng(seed)
    track_row = {track_id: index for index, track_id in enumerate(track_ids)}
    usable_tracks = track_features.any(axis=1)
    user_features = np.zeros((len(user_ids), track_features.shape[1]))
    profile_pairs = []
    heldout_pairs = []

    for user_row, user_id in enumerate(user_ids):
        tracks = rng.permutation([track_row[track_id] for track_id in sorted(positives[user_id])])
        holdout_size = min(len(tracks) - 1, int(len(tracks) * holdout_fraction))
        heldout_tracks = tracks[:holdout_size]
        profile_tracks = tracks[holdout_size:]
        profile_pairs.extend((user_row, track) for track in profile_tracks)
        heldout_pairs.extend((user_row, track) for track in heldout_tracks)

        tagged = profile_tracks[usable_tracks[profile_tracks]]
        if tagged.size:
            user_features[user_row] = track_features[tagged].mean(axis=0)

    return (normalize(user_features), np.asarray(profile_pairs, dtype=np.int32).reshape(-1, 2),
            np.asarray(heldout_pairs, dtype=np.int32).reshape(-1, 2))


def preprocess(args):
    positives, tags_by_track, interaction_rows = load_music(args.archive)
    user_ids = sorted(positives)
    track_ids = sorted({track_id for tracks in positives.values() for track_id in tracks})
    track_features, vocabulary = make_track_features(track_ids, tags_by_track, args.max_tags)
    user_features, profile_pairs, heldout_pairs = split_and_profile(
        user_ids, positives, track_ids, track_features, args.holdout_fraction, args.seed
    )

    if len(np.unique(user_features, axis=0)) < args.segments:
        raise ValueError("The number of segments exceeds the number of distinct user profiles")
    with threadpool_limits(limits=1):
        clusters = KMeans(n_clusters=args.segments, random_state=args.seed, n_init=10).fit(user_features)
    segments = clusters.labels_
    if not np.isfinite(clusters.cluster_centers_).all() or not np.isfinite(clusters.inertia_):
        raise ValueError("K-means returned non-finite cluster statistics")
    if len(np.unique(segments)) != args.segments:
        raise ValueError("K-means returned fewer than the requested number of segments")
    # Deezer expects a final intercept coordinate in each user context.
    user_context = np.column_stack((user_features, np.ones(len(user_ids))))
    usable_tracks = track_features.any(axis=1)

    config = {
        "dataset": "doi:10.34810/DATA444",
        "archive_md5": hashlib.md5(args.archive.read_bytes()).hexdigest(),
        "seed": args.seed,
        "holdout_fraction": args.holdout_fraction,
        "max_tags": args.max_tags,
        "tag_dimension": len(vocabulary),
        "requested_segments": args.segments,
        "segment_sizes": np.bincount(segments, minlength=args.segments).tolist(),
        "users": len(user_ids),
        "tracks": len(track_ids),
        "interaction_rows": interaction_rows,
        "duplicate_positive_rows": interaction_rows - len(profile_pairs) - len(heldout_pairs),
        "profile_positives": len(profile_pairs),
        "heldout_positives": len(heldout_pairs),
        "missing_tag_files": sum(track_id not in tags_by_track for track_id in track_ids),
        "empty_tag_files": sum(track_id in tags_by_track and not tags_by_track[track_id] for track_id in track_ids),
        "tracks_with_retained_tags": int(usable_tracks.sum()),
        "zero_user_profiles": int((~user_features.any(axis=1)).sum()),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        args.output / "features.npz", user_ids=np.asarray(user_ids), track_ids=np.asarray(track_ids),
        user_context=user_context, track_features=track_features, usable_tracks=usable_tracks,
        user_segment=segments, vocabulary=np.asarray(vocabulary), profile_pairs=profile_pairs,
        heldout_pairs=heldout_pairs,
    )
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Wrote {len(user_ids):,} users, {len(track_ids):,} tracks, and {interaction_rows:,} interaction rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-tags", type=int, default=64)
    parser.add_argument("--segments", type=int, default=20)
    parser.add_argument("--holdout-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=453)
    args = parser.parse_args()
    if args.max_tags < 1 or args.segments < 1 or not 0 < args.holdout_fraction < 1 or not 0 <= args.seed < 2**32:
        parser.error("Use positive tag and segment counts, a holdout fraction in (0, 1), and a seed in [0, 2**32)")
    preprocess(args)
