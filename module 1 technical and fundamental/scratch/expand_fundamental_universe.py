"""Expand fundamental statements collection across top liquid PSX equities."""
import sys
from pathlib import Path
import pandas as pd
import logging

module_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(module_root))

from collectors.comprehensive_collector import ComprehensivePSXCollector

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("investopak.expand_universe")

def main():
    audit_path = module_root / "reports" / "psx_initial_audit_matrix.csv"
    df = pd.read_csv(audit_path)

    # Filter out indices and non-equities
    equities = df[
        (~df["symbol"].str.contains("INDEX|KSE|KMI|NIT|ETF|PSX")) &
        (df["pg_bar_count"] > 200)
    ].sort_values("pg_bar_count", ascending=False)

    logger.info("Total liquid active equities available: %d", len(equities))

    # Priority symbols: not yet collected
    to_collect = equities[equities["dps_has_annual"] != True]["symbol"].tolist()
    logger.info("Equities needing fundamental collection: %d", len(to_collect))

    # Run batch of 100 top equities
    batch = to_collect[:100]
    logger.info("Executing collection batch of %d high-volume equities: %s", len(batch), batch[:15])

    collector = ComprehensivePSXCollector(delay_sec=0.35)
    results = collector.collect_batch(batch, save_checkpoint_every=10)
    logger.info("Batch collection completed: %s", results)

if __name__ == "__main__":
    main()
