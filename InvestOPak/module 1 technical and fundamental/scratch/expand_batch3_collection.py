from pathlib import Path
import sys
import json

sys.path.insert(0, "PSX-prototype-/InvestOPak/module 1 technical and fundamental")
from collectors.psx_portal_collector import PSXPortalCollector
from collectors.sarmaya_collector import SarmayaCollector

batch3_symbols = [
    "KAPCO", "ISL", "MUGHAL", "ASTL", "AVN", "AIRLINK", "GADT",
    "NML", "KTML", "ILP", "SNGP", "SSGC", "APL", "THALL", "GLAXO"
]

print(f"Starting controlled batch 3 collection for {len(batch3_symbols)} companies...")
portal_collector = PSXPortalCollector(request_delay_sec=0.5)
sarmaya_collector = SarmayaCollector(request_delay_sec=0.5)

dps_results = portal_collector.collect_symbols_batch(batch3_symbols)
sarmaya_results = sarmaya_collector.collect_symbols_batch(batch3_symbols)

successful_dps = [s for s, d in dps_results.items() if d.get("status") == "success" and (d.get("annual_financials") or d.get("announcements"))]
print(f"Batch 3 collection finished. Successfully retrieved {len(successful_dps)} / {len(batch3_symbols)} companies from DPS PSX.")
for s in successful_dps:
    d = dps_results[s]
    yrs = list(d.get("annual_financials", {}).get("EPS", {}).keys())
    qtrs = list(d.get("quarterly_financials", {}).get("EPS", {}).keys())
    print(f"  {s:8s} | Annual: {yrs} | Quarterly: {qtrs} | Announcements: {len(d.get('announcements', []))}")
