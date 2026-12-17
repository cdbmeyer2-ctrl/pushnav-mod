import json, sys

path = sys.argv[1]
seen = {}

for line in open(path, encoding="utf-8-sig"):
    try:
        rec = json.loads(line)
    except ValueError:
        continue

    ia = (rec.get("payload") or {}).get("imu_alignment") or {}

    for e in ia.get("tracking_error_history") or []:
        key = (str(e.get("frame_id")), str(e.get("previous_anchor_frame_id")))

        if key not in seen:
            item = dict(e)
            item["_seen_utc"] = rec.get("timestamp_utc")
            seen[key] = item

items = list(seen.values())

def frame_key(e):
    try:
        return (0, int(e.get("frame_id")))
    except (TypeError, ValueError):
        return (1, str(e.get("frame_id")))

items.sort(key=frame_key)
gaps = []

for e in items:
    try:
        elapsed = float(e.get("elapsed_device_time_s") or 0)
    except (TypeError, ValueError):
        continue

    if elapsed >= 45:
        gaps.append(e)

print("\nLONG-GAP COMPARISONS (all entries >=45 seconds)")

if not gaps:
    print("  None found.")

for e in gaps:
    print(
        "  seen=%s frame=%s previous_anchor=%s continuity=%s "
        "elapsed=%.2fs error=%.2f arcmin timing=%s"
        % (
            e.get("_seen_utc"),
            e.get("frame_id"),
            e.get("previous_anchor_frame_id"),
            e.get("continuity_id"),
            float(e.get("elapsed_device_time_s") or 0),
            float(e.get("angular_error_arcmin") or 0),
            e.get("timing_basis")
        )
    )

    followers = [
        x for x in items
        if str(x.get("previous_anchor_frame_id")) == str(e.get("frame_id"))
        and str(x.get("frame_id")) != str(e.get("frame_id"))
    ]

    if followers:
        f = followers[0]

        print(
            "    FOLLOW-UP REFERENCES THIS FRAME: YES "
            "(frame=%s, elapsed=%.2fs, error=%.2f arcmin)"
            % (
                f.get("frame_id"),
                float(f.get("elapsed_device_time_s") or 0),
                float(f.get("angular_error_arcmin") or 0)
            )
        )
    else:
        print("    FOLLOW-UP REFERENCES THIS FRAME: NOT OBSERVED")

