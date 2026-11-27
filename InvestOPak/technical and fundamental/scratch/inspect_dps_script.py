"""Analyze script.js on DPS PSX."""
import urllib.request
import re

url = "https://dps.psx.com.pk/static/script.js?v=1.81"
req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
try:
    with urllib.request.urlopen(req) as resp:
        content = resp.read().decode("utf-8", errors="ignore")
    print(f"script.js length: {len(content)} characters")
    
    # Look for ajax endpoints
    matches = re.findall(r'["\'](/[a-zA-Z0-9_\-\/]+)["\']', content)
    unique_matches = sorted(list(set(m for m in matches if not any(m.endswith(ext) for ext in ['.js', '.css', '.png', '.jpg', '.svg', '.gif']))))
    print("\nEndpoints found in script.js:")
    for m in unique_matches:
        print(" ", m)
        
    # Search for timeseries or historical patterns
    print("\nMatches for 'timeseries' or 'hist' or 'financial' or 'company':")
    for line in content.split(";"):
        if any(k in line.lower() for k in ["timeseries", "historical", "financial", "company/", "announcement"]):
            print("  -->", line.strip()[:140])
except Exception as e:
    print("Error:", e)
