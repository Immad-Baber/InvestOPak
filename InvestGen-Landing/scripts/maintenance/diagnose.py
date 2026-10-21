"""InvestGen diagnostics. READ-ONLY: changes nothing, never prints your API keys, never touches git.

Run from the project folder (the one that contains backend/ and track-record.html):

    python diagnose.py

Then paste the whole output back. It checks three things:
  1. Files damaged by an unfinished git merge/stash (leftover <<<<<<< markers)
  2. Pages that point to script/CSS files which are missing
  3. The KSE-100 live feed, step by step, from YOUR machine
"""
import importlib.util
import os
import re
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

# Load .env the same way the server does (values are never printed).
try:
    for _line in open(os.path.join(ROOT, ".env"), encoding="utf-8"):
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))
except OSError:
    pass
print("PYPSX keys found in .env:", bool(os.environ.get("PYPSX_API_KEY_ID")) and bool(os.environ.get("PYPSX_API_SECRET_KEY")))


def section(title):
    print("\n" + "=" * 8 + " " + title + " " + "=" * 8)


# ---------------------------------------------------------------- 1. conflict markers
section("1. Files with leftover git conflict markers")
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".pytest_cache", "data", "cache"}
EXTS = (".html", ".js", ".py", ".json", ".css", ".md", ".txt", ".ini", ".toml")
damaged = []
for dirpath, dirnames, filenames in os.walk(ROOT):
    dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
    for name in filenames:
        if not (name.lower().endswith(EXTS) or name == ".gitignore"):
            continue
        path = os.path.join(dirpath, name)
        try:
            if os.path.getsize(path) > 5_000_000:
                continue
            text = open(path, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        if re.search(r"^(<<<<<<< |>>>>>>> )", text, re.M):
            damaged.append(os.path.relpath(path, ROOT))
if damaged:
    print(f"FOUND {len(damaged)} damaged file(s). A page or API that reads one of these will break:")
    for p in damaged[:40]:
        print("   ", p)
    if len(damaged) > 40:
        print(f"    ... and {len(damaged) - 40} more")
else:
    print("None found.")

# ---------------------------------------------------------------- 2. missing assets
section("2. Pages that reference missing files")
missing = 0
for name in sorted(os.listdir(ROOT)):
    if not name.lower().endswith(".html"):
        continue
    try:
        html = open(os.path.join(ROOT, name), encoding="utf-8", errors="replace").read()
    except OSError:
        continue
    for ref in re.findall(r'(?:src|href)="([^"#]+)"', html):
        ref = ref.split("?")[0]
        if re.match(r"^(https?:|//|/|mailto:|tel:|data:)", ref) or ref.endswith(".html"):   # "/api/..." links are server routes, not files
            continue
        if not os.path.exists(os.path.join(ROOT, ref)):
            missing += 1
            print(f"    {name} -> {ref}  (MISSING)")
if not missing:
    print("All referenced scripts/styles exist.")

# ---------------------------------------------------------------- 3. KSE-100 feed
section("3. KSE-100 live feed")
try:
    from backend import live_market as lm
except Exception as exc:  # noqa
    print("Could not import backend.live_market:", repr(exc))
    sys.exit(0)

print("has latest code (_portal_eod_quote):", hasattr(lm, "_portal_eod_quote"))
print("index source mode:", lm._index_source_mode(), "| market open per Pakistan clock:", lm.market_is_open())
try:
    from importlib.metadata import version
    print("pypsx version:", version("pypsx"))
except Exception:
    print("pypsx: not installed in this Python")

print("\n3a. pyPSX, trying index names (a number means that name works; None means it does not):")
try:
    provider = lm._provider()
    for sym in ["KSE100", "KSE-100", "KSE100INDEX", "KSEALL", "KSE30", "KMI30", "ALLSHR"]:
        try:
            q = provider.get_quote(sym)
            price = q.get("price") if isinstance(q, dict) else getattr(q, "price", None)
            print(f"    {sym:12s} -> {price}")
        except Exception as exc:  # noqa
            print(f"    {sym:12s} -> error: {type(exc).__name__}: {str(exc)[:100]}")
except Exception as exc:  # noqa
    print("    pyPSX provider not available:", type(exc).__name__, str(exc)[:140])

print("\n3b. PSX portal servers. Some of them answer 404 to EVERY data request; the app now tries each and keeps a working one:")
try:
    cands = lm._portal_candidates()
    print("    candidate servers:", cands or "none (is the internet reachable?)")
    for ip in cands[:6]:
        for path in ("/timeseries/eod/KSE100", "/timeseries/int/KSE100"):
            try:
                status, body = lm._fetch_from_node(ip, path, 8)
                head = body[:80].decode("utf-8", "replace").replace("\n", " ")
                verdict = "WORKS" if status == 200 and body.lstrip()[:1] in (b"{", b"[") else "no data here"
                print(f"    {ip:16s} {path:24s} -> HTTP {status}  [{verdict}]  {head[:60]}")
            except Exception as exc:  # noqa
                print(f"    {ip:16s} {path:24s} -> {type(exc).__name__}: {str(exc)[:80]}")
except Exception as exc:  # noqa
    print("    probe failed:", type(exc).__name__, str(exc)[:200])

print("\n3c. What the app itself returns for KSE100:")
try:
    q = lm.get_index_quote("KSE100")
    for k in ("last", "previous_close", "change_pct", "as_of_date", "status", "is_live", "source", "live_error"):
        print(f"    {k}: {q.get(k)}")
except Exception as exc:  # noqa
    print("    get_index_quote failed:", type(exc).__name__, str(exc)[:300])

print("\nDone. Nothing was changed.")
