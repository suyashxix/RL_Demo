"""Read and summarize one robot relay sample without sending any motion command."""
import argparse
import json
import math
import socket


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="::1")
    parser.add_argument("--port", type=int, default=18766)
    args = parser.parse_args()
    with socket.create_connection((args.host, args.port), timeout=3) as connection:
        with connection.makefile("rwb") as stream:
            stream.write((json.dumps({"op": "sample"}) + "\n").encode())
            stream.flush()
            raw = stream.readline(65537)
            if not raw:
                raise ConnectionError("relay closed the connection without a response")
            response = json.loads(raw)
    snapshot = response.get("snapshot", {})
    scan_data = snapshot.get("scan", {})
    ranges = scan_data.get("ranges", [])
    valid_ranges = [value for value in ranges
                    if value is not None and math.isfinite(value)
                    and scan_data.get("range_min", 0) <= value <= scan_data.get("range_max", math.inf)]
    invalid_indices = [index for index, value in enumerate(ranges)
                       if value is None or not math.isfinite(value)
                       or value < scan_data.get("range_min", 0)
                       or value > scan_data.get("range_max", math.inf)]
    invalid_set = set(invalid_indices)
    invalid_mask = [index in invalid_set for index in range(len(ranges))]
    doubled = invalid_mask + invalid_mask
    longest_gap = run = 0
    for invalid in doubled:
        run = run + 1 if invalid else 0
        longest_gap = max(longest_gap, run)
    longest_gap = min(longest_gap, len(ranges))
    print(json.dumps({
        "ok": response.get("ok"),
        "issue": response.get("issue"),
        "motion_ready": response.get("motion_ready"),
        "guard_sha256": response.get("guard_sha256"),
        "scan": {key: snapshot.get("scan", {}).get(key)
                 for key in ("frame", "age", "range_min", "range_max",
                             "angle_min", "angle_max", "increment", "stamp_ns")},
        "scan_quality": {"rays": len(ranges), "valid_rays": len(valid_ranges),
                         "invalid_rays": len(ranges) - len(valid_ranges),
                         "valid_fraction": len(valid_ranges) / len(ranges) if ranges else 0,
                         "longest_invalid_cluster": longest_gap,
                         "min_valid_range": min(valid_ranges) if valid_ranges else None,
                         "nominal_angular_span": len(ranges) * scan_data.get("increment", 0),
                         "invalid_indices": invalid_indices},
        "odom": {key: snapshot.get("odom", {}).get(key)
                 for key in ("frame", "child", "age", "xy", "q",
                             "velocity", "stamp_ns")},
    }, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
