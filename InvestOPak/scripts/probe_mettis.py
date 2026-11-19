import requests
import xml.etree.ElementTree as ET

headers = {'User-Agent': 'Mozilla/5.0'}

r = requests.get('https://mettisglobal.news/sitemap_index.xml', headers=headers, timeout=10)
root = ET.fromstring(r.text)
sitemaps = root.findall('{http://www.sitemaps.org/schemas/sitemap/0.9}sitemap')
print(f"Total Mettis sitemaps in index: {len(sitemaps)}")

post_sitemaps = [sm.find('{http://www.sitemaps.org/schemas/sitemap/0.9}loc').text for sm in sitemaps if 'post-sitemap' in sm.find('{http://www.sitemaps.org/schemas/sitemap/0.9}loc').text]
print(f"Total post sitemaps: {len(post_sitemaps)}")

for sm_url in post_sitemaps[:5] + post_sitemaps[-3:]:
    try:
        resp = requests.get(sm_url, headers=headers, timeout=10)
        sm_root = ET.fromstring(resp.text)
        urls = sm_root.findall('{http://www.sitemaps.org/schemas/sitemap/0.9}url')
        if urls:
            f_loc = urls[0].find('{http://www.sitemaps.org/schemas/sitemap/0.9}loc').text
            f_mod = urls[0].find('{http://www.sitemaps.org/schemas/sitemap/0.9}lastmod')
            l_loc = urls[-1].find('{http://www.sitemaps.org/schemas/sitemap/0.9}loc').text
            l_mod = urls[-1].find('{http://www.sitemaps.org/schemas/sitemap/0.9}lastmod')
            print(f"  {sm_url.split('/')[-1]}: {len(urls)} items | {f_mod.text if f_mod is not None else ''} to {l_mod.text if l_mod is not None else ''}")
    except Exception as e:
        print(f"  {sm_url.split('/')[-1]}: error {e}")
