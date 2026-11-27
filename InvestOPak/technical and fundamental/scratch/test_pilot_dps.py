import urllib.request
from bs4 import BeautifulSoup
import re
import json

headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'}

pilot_symbols = ['OGDC', 'PPL', 'POL', 'ENGRO', 'FFC', 'HUBC', 'LUCK', 'DGKC', 'MCB', 'UBL', 'HBL', 'SYS', 'TRG', 'PSO', 'ATRL', 'SEARL', 'AGP', 'EFERT', 'CHCC', 'DOL']

results = {}

for sym in pilot_symbols:
    url = f'https://dps.psx.com.pk/company/{sym}'
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=8) as resp:
            html = resp.read().decode('utf-8')
        soup = BeautifulSoup(html, 'html.parser')
        tables = soup.find_all('table')
        
        # Check annual financials (usually table 4)
        has_annual = False
        annual_data = {}
        for t in tables:
            th = [h.get_text(strip=True) for h in t.find_all('th')]
            if any('202' in h for h in th):
                rows = t.find_all('tr')
                for r in rows:
                    tds = [td.get_text(strip=True) for td in r.find_all(['td', 'th'])]
                    if tds and any(k in tds[0].lower() for k in ['sales', 'revenue', 'profit', 'eps']):
                        annual_data[tds[0]] = dict(zip(th[1:], tds[1:]))
                has_annual = bool(annual_data)
                break
        
        # Check announcements (usually table 1)
        ann_count = 0
        if len(tables) > 1:
            ann_rows = tables[1].find_all('tr')
            ann_count = max(0, len(ann_rows) - 1)
            
        results[sym] = {
            'status': 'success',
            'tables_count': len(tables),
            'announcements_count': ann_count,
            'has_annual_financials': has_annual,
            'annual_metrics': list(annual_data.keys()),
            'sample_eps': annual_data.get('EPS', {})
        }
        print(f"[{sym}] Tables: {len(tables)}, Announcements: {ann_count}, Annual Fin: {has_annual}, EPS: {annual_data.get('EPS', {})}")
    except Exception as e:
        results[sym] = {'status': 'error', 'error': str(e)}
        print(f"[{sym}] Error: {e}")

with open('PSX-prototype-/InvestOPak/module 1 technical and fundamental/scratch/pilot_dps_check.json', 'w') as f:
    json.dump(results, f, indent=2)
