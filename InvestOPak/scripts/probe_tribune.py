import requests
import xml.etree.ElementTree as ET

headers = {'User-Agent': 'Mozilla/5.0'}

# Probe Tribune sitemaps
for idx in [33, 30, 25, 20, 10, 1]:
    url = f"https://tribune.com.pk/sitemap/posts-{idx}.xml"
    try:
        r = requests.get(url, headers=headers, timeout=12)
        if r.status_code == 200 and len(r.text) > 100:
            root = ET.fromstring(r.text)
            urls = root.findall("{http://www.sitemaps.org/schemas/sitemap/0.9}url")
            if urls:
                first_date = urls[0].find("{http://www.sitemaps.org/schemas/sitemap/0.9}lastmod")
                last_date = urls[-1].find("{http://www.sitemaps.org/schemas/sitemap/0.9}lastmod")
                print(f"Tribune posts-{idx}: {len(urls)} URLs. Range: {last_date.text if last_date is not None else 'N/A'} to {first_date.text if first_date is not None else 'N/A'}")
        else:
            print(f"Tribune posts-{idx}: status {r.status_code}")
    except Exception as e:
        print(f"Tribune posts-{idx} error: {e}")
