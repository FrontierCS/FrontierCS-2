"""Long-repeat samples for the score's `long_kept` term, run by evaluator.py in a process of its own.

The upstream sampler expands every repeat at most 10 times, so a repair that bounds each `*` and `+`
at 10 matches all of the original's samples while dropping every longer string.

  long_samples.py draw <limit> <count>   stdin: JSON list of originals; stdout: per original, the
                                         drawn texts that the original matches
  long_samples.py match                  stdin: JSON list of [repair, texts]; stdout: per entry,
                                         the share of texts the repair matches (1.0 for no texts)

Every match has one second. Once a repair has used five seconds, its remaining texts count as not
matched, so a slow repair cannot stall the judge.
"""

import json
import re
import signal
import sys
import time

from xeger import Xeger  # type: ignore

SEED = 42
SECONDS_PER_TEXT = 1.0
SECONDS_PER_REPAIR = 5.0


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout


def _matches(pattern: str, text: str, seconds: float) -> bool:
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return re.fullmatch(pattern, text) is not None
    except _Timeout:
        return False
    except Exception:  # an invalid or oversized pattern matches nothing
        return False
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def draw(originals: list[str], limit: int, count: int) -> list[list[str]]:
    rows = []
    for original in originals:
        sampler = Xeger(limit=limit, seed=SEED)
        try:
            texts = [sampler.xeger(original) for _ in range(count)]
        except Exception:
            texts = []
        rows.append([text for text in texts if _matches(original, text, SECONDS_PER_TEXT)])
    return rows


def match(entries: list[list]) -> list[float]:
    shares = []
    for repair, texts in entries:
        if not texts:
            shares.append(1.0)
            continue
        deadline = time.monotonic() + SECONDS_PER_REPAIR
        kept = 0
        for text in texts:
            left = deadline - time.monotonic()
            if left <= 0:
                break
            kept += _matches(repair, text, min(SECONDS_PER_TEXT, left))
        shares.append(kept / len(texts))
    return shares


def main() -> None:
    signal.signal(signal.SIGALRM, _alarm)
    request = json.load(sys.stdin)
    if sys.argv[1] == "draw":
        result = draw(request, int(sys.argv[2]), int(sys.argv[3]))
    else:
        result = match(request)
    json.dump(result, sys.stdout)


if __name__ == "__main__":
    main()
