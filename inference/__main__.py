"""Command-line entry point for the CPU mock inference harness.

Exit status: 0 when every clip succeeded, 1 when any clip returned an error.
The JSON array is printed in both cases so callers can inspect each result.
"""

from __future__ import annotations

import argparse
import json
import sys

from .service import translate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Sign2Speech inference harness.")
    parser.add_argument("clips", nargs="+", help="Pre-segmented video clips to process")
    parser.add_argument("--backend", default="mock", help="Inference backend (only 'mock' is bundled)")
    parser.add_argument("--session-id", help="Treat the clips as turns of one session, for this command only")
    parser.add_argument("--max-duration", type=float, help="Reject clips longer than this many seconds")
    args = parser.parse_args(argv)
    options = {"max_duration_seconds": args.max_duration} if args.max_duration is not None else None
    results = translate(args.clips, session_id=args.session_id, options=options, backend=args.backend)
    print(json.dumps([result.as_dict() for result in results], ensure_ascii=False, indent=2))
    return 0 if all(result.ok for result in results) else 1


if __name__ == "__main__":
    sys.exit(main())
