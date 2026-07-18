#!/usr/bin/env python3
import re
import sys
from pathlib import Path


LINE_PATTERN = re.compile(r"^\s*(-?\d+)\s+(-?\d+)\s*$")


def main() -> int:
    if len(sys.argv) != 3:
        print(
            f"Usage: {Path(sys.argv[0]).name} <khcore_stdout_log> <output_metric_file>",
            file=sys.stderr,
        )
        return 1

    input_path = Path(sys.argv[1])
    output_path = Path(sys.argv[2])
    rows = []

    for raw_line in input_path.read_text().splitlines():
        match = LINE_PATTERN.match(raw_line)
        if match is None:
            continue
        rows.append((int(match.group(1)), int(match.group(2))))

    if not rows:
        print(f"Error: no metric rows found in {input_path}", file=sys.stderr)
        return 1

    rows.sort(key=lambda item: item[0])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as handle:
        for node, value in rows:
            handle.write(f"{node} {value}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
