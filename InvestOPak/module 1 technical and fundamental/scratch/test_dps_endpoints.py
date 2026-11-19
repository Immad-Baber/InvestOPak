"""Test DPS PSX internal endpoints."""
import urllib.request
import urllib.parse
import json

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "X-Requested-With": "XMLHttpRequest",
    "Accept": "*/*"
}

# 1. Test /company/reports/OGDC
try:
    url = "https://dps.psx.com.pk/company/reports/OGDC"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=5) as resp:
        content = resp.read().decode("utf-8")
        print(f"SUCCESS /company/reports/OGDC: length={len(content)}")
        print("Sample:", content[:300])
except Exception as e:
    print(f"FAIL /company/reports/OGDC: {e}")

# 2. Test /company/payouts for OGDC
try:
    url = "https://dps.psx.com.pk/company/payouts"
    data = urllib.parse.urlencode({"symbol": "OGDC"}).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=5) as resp:
        content = resp.read().decode("utf-8")
        print(f"\nSUCCESS /company/payouts for OGDC: length={len(content)}")
        print("Sample:", content[:300])
except Exception as e:
    print(f"FAIL /company/payouts: {e}")

# 3. Test timeseries: how helper url is structured
for prefix in ["https://dps.psx.com.pk/timeseries/eod/OGDC", "https://dps.psx.com.pk/timeseries/int/OGDC", "https://dps.psx.com.pk/timeseries/OGDC"]:
    try:
        req = urllib.request.Request(prefix, headers=headers)
        with urllib.request.urlopen(req, timeout=5) as resp:
            print(f"SUCCESS {prefix}: {resp.status}")
    except Exception as e:
        print(f"FAIL {prefix}: {e}")
