from pathlib import Path
import sys
import json
import logging

sys.path.insert(0, "PSX-prototype-/InvestOPak/module 1 technical and fundamental")
from collectors.psx_portal_collector import PSXPortalCollector
from collectors.sarmaya_collector import SarmayaCollector

batch_symbols = [
    "FCCL", "MLCF", "MEBL", "BAFL", "BAHL", "NBP", "UNITY",
    "FFBL", "FATIMA", "EPCL", "LOTCHEM", "PRL", "KEL", "PAEL", "INIL"
]

print(f"Starting controlled batch collection for {len(batch_symbols)} additional companies...")
portal_collector = PSXPortalCollector(request_delay_sec=0.5)
sarmaya_collector = SarmayaCollector(request_delay_sec=0.5)

dps_results = portal_collector.collect_symbols_batch(batch_symbols)
sarmaya_results = sarmaya_collector.collect_symbols_batch(batch_symbols)

successful_dps = [s for s, d in dps_results.items() if d.get("status") == "success" and (d.get("annual_financials") or d.get("announcements"))]
print(f"Batch collection finished. Successfully retrieved {len(successful_dps)} / {len(batch_symbols)} companies from DPS PSX.")
for s in successful_dps:
    d = dps_results[s]
    yrs = list(d.get("annual_financials", {}).get("EPS", {}).keys())
    qtrs = list(d.get("quarterly_financials", {}).get("EPS", {}).keys())
    print(f"  {s:8s} | Annual: {yrs} | Quarterly: {qtrs} | Announcements: {len(d.get('announcements', []))}")
