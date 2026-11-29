"""Parse YouTube auto-transcript files where each line is:

    <H:MM:SS or M:SS><human-readable duplicate of the same timestamp><spoken text>

all glued together with no delimiter, e.g.:

    0:055 secondsAdditional defense fires detected ...
    1:33:441 hour, 33 minutes, 44 secondssupposed to take care ...
    0:00S top them, chief.          (the 0:00 line has NO duplicate)

Strategy: match the numeric timestamp at line start, then *construct* the
human-readable duplicate from the parsed h/m/s and strip it if present.
This avoids a greedy regex eating spoken text that happens to start with
digits or the word "seconds".
"""
import json
import re
import sys
from pathlib import Path

TS_RE = re.compile(r"^(?:(\d{1,2}):)?(\d{1,2}):(\d{2})")


def human_variants(h: int, m: int, s: int) -> list[str]:
    """All plausible YouTube renderings of the duplicated timestamp,
    longest first so we strip greedily."""
    def unit(n, word):
        return f"{n} {word}" + ("" if n == 1 else "s")

    parts_nonzero = [unit(n, w) for n, w in ((h, "hour"), (m, "minute"), (s, "second")) if n]
    variants = []
    if parts_nonzero:
        variants.append(", ".join(parts_nonzero))   # "1 hour, 33 minutes, 44 seconds"
        variants.append(" ".join(parts_nonzero))    # fallback without commas
    # zero-included fallbacks occasionally seen ("0 seconds", "1 minute, 0 seconds")
    parts_all = [unit(n, w) for n, w in ((h, "hour"), (m, "minute"), (s, "second"))
                 if n or w == "second"]
    variants.append(", ".join(parts_all))
    variants.sort(key=len, reverse=True)
    return variants


def parse_file(path: Path) -> list[dict]:
    entries = []
    warnings = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        m = TS_RE.match(line)
        if not m:
            warnings.append(f"  line {lineno}: no timestamp, skipped: {line[:60]!r}")
            continue
        h = int(m.group(1) or 0)
        mi = int(m.group(2))
        s = int(m.group(3))
        rest = line[m.end():]
        stripped_dup = False
        for cand in human_variants(h, mi, s):
            if rest.startswith(cand):
                rest = rest[len(cand):]
                stripped_dup = True
                break
        if not stripped_dup and not (h == 0 and mi == 0 and s == 0):
            warnings.append(f"  line {lineno}: duplicate timestamp not found after "
                            f"{h}:{mi:02d}:{s:02d}, kept remainder as text")
        text = rest.strip()
        if not text:
            warnings.append(f"  line {lineno}: empty text after timestamp, skipped")
            continue
        entries.append({
            "line_no": lineno,
            "start": h * 3600 + mi * 60 + s,
            "text": text,
        })

    # nominal end = next entry's start (last entry gets None -> end of audio)
    for i, e in enumerate(entries):
        e["nominal_end"] = entries[i + 1]["start"] if i + 1 < len(entries) else None
    return entries, warnings


def fmt_ts(sec):
    if sec is None:
        return "EOF"
    h, r = divmod(sec, 3600)
    m, s = divmod(r, 60)
    return f"{h}:{m:02d}:{s:02d}"


def main():
    out = {}
    for path_str in sys.argv[1:]:
        path = Path(path_str)
        entries, warnings = parse_file(path)
        out[path.name] = entries
        print(f"\n=== {path.name}: {len(entries)} entries parsed ===")
        if warnings:
            print(f"{len(warnings)} warnings:")
            print("\n".join(warnings[:20]))
        for label, chunk in (("FIRST 5", entries[:5]), ("LAST 5", entries[-5:])):
            print(f"--- {label} ---")
            for e in chunk:
                print(f"[{fmt_ts(e['start'])} -> {fmt_ts(e['nominal_end'])}] {e['text']}")
    dest = Path(__file__).parent.parent / "out" / "parsed_transcripts.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {dest}")


if __name__ == "__main__":
    main()
