"""Check how URL-Phish's pre-computed columns line up with phishguard.features.

Usage:  python audit_features.py
"""
from phishguard.audit import write_audit

if __name__ == "__main__":
    res = write_audit()
    print(f"Audited {res['sampled_urls']} sampled URLs\n")
    print(f"{'dataset column':<18}{'PhishGuard feature':<28}{'exact match':>12}  note")
    for r in res["columns"]:
        rate = "-" if r["exact_match_rate"] is None else f"{r['exact_match_rate']:.1%}"
        print(f"{r['dataset_column']:<18}{str(r['phishguard_feature'] or '-'):<28}{rate:>12}  {r['note']}")
    print("\n" + res["decision"])
    print("Saved to models/feature_audit.json")
