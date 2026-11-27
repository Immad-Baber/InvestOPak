import sys
from pathlib import Path

# Add Module 1 to sys.path
module_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(module_root))

from collectors.unified_collector import UnifiedCollector
from validation.source_reconciliation import SourceReconciler
from validation.data_quality import DataQualityAuditor

def main():
    print("--- 1. Running Unified Pilot Collection ---")
    pilot_symbols = [
        "OGDC", "PPL", "POL", "ENGRO", "FFC", "HUBC", "LUCK", "DGKC",
        "MCB", "UBL", "HBL", "SYS", "TRG", "PSO", "ATRL", "SEARL",
        "AGP", "EFERT", "CHCC", "DOL"
    ]
    collector = UnifiedCollector()
    coverage = collector.run_pilot_collection(pilot_symbols)
    print("Collection completed successfully!")

    print("--- 2. Running Source Reconciliation ---")
    reconciler = SourceReconciler()
    recon_df = reconciler.reconcile_pilot_sources(
        coverage["pypsx"],
        coverage["sarmaya"],
        coverage["dps"],
        pilot_symbols
    )
    print(f"Reconciled {len(recon_df)} stocks. Sample:")
    print(recon_df[["symbol", "consensus_price", "dps_annual_years", "status"]].head(10))

    print("--- 3. Generating Data Quality Report ---")
    auditor = DataQualityAuditor()
    rep_path = auditor.generate_comprehensive_quality_report(coverage, recon_df)
    print(f"Data quality report written to: {rep_path}")

if __name__ == "__main__":
    main()
