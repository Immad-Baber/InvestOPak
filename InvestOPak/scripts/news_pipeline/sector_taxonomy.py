"""
PSX Sector Taxonomy & Entity Recognition Engine
Defines comprehensive keywords, symbols, company names, and commodities
for all PSX sectors and macroeconomic categories.
"""

import re
from typing import Dict, List, Set, Tuple

SECTOR_TAXONOMY: Dict[str, Dict] = {
    "Commercial Banks & Finance": {
        "tickers": ["HBL", "UBL", "MCB", "MEBL", "BAFL", "BAHL", "NBP", "FABL", "BOP", "AKBL", "SNBL", "JSBL", "BIPL", "SILK", "HMB", "PSX"],
        "companies": [
            "Habib Bank", "United Bank", "MCB Bank", "Meezan Bank", "Bank Alfalah", 
            "Bank AL Habib", "National Bank of Pakistan", "Faysal Bank", "Bank of Punjab", 
            "Askari Bank", "Soneri Bank", "JS Bank", "BankIslami", "Habib Metropolitan",
            "Pakistan Stock Exchange", "Central Depository Company"
        ],
        "keywords": [
            "commercial bank", "banking sector", "banking spread", "policy rate", "sbp rate",
            "state bank of pakistan", "kibor", "interest rate hike", "interest rate cut",
            "monetary policy committee", "mpc", "npl", "non-performing loans", "advance to deposit",
            "adr", "deposit growth", "car", "capital adequacy", "treasury bills", "t-bills",
            "pibs", "pakistan investment bonds", "discount rate", "sukuk"
        ]
    },
    "Oil & Gas Exploration & Marketing": {
        "tickers": ["OGDC", "PPL", "POL", "MARI", "PSO", "SHEL", "APL", "HASCOL", "SNGP", "SSGC", "ATRL", "PRL", "NRL", "CNERGY"],
        "companies": [
            "Oil and Gas Development Company", "Pakistan Petroleum", "Pakistan Oilfields", "Mari Petroleum", 
            "Pakistan State Oil", "Shell Pakistan", "Attock Petroleum", "Hascol Petroleum",
            "Sui Northern Gas Pipelines", "Sui Southern Gas Company", "Attock Refinery", 
            "Pakistan Refinery", "National Refinery", "Cnergyico", "Byco"
        ],
        "keywords": [
            "oil and gas", "petroleum", "crude oil", "brent crude", "wti", "circular debt",
            "gas tariff", "gas prices", "petrol price", "diesel price", "fuel price",
            "exploration and production", "e&p", "omc", "oil marketing companies", "refinery policy",
            "furnace oil", "lng", "rlng", "wellhead gas", "hydrocarbon discovery", "drilling",
            "petroleum levy", "dealer margin", "de-regulation of petroleum"
        ]
    },
    "Pharmaceuticals": {
        "tickers": ["GLAXO", "SEARL", "ABOT", "FEROZ", "AGP", "CPHL", "HPL", "IBFL", "SAPL", "OTSU"],
        "companies": [
            "GlaxoSmithKline", "The Searle Company", "Abbott Laboratories", "Ferozsons Laboratories",
            "AGP Limited", "Citi Pharma", "Highnoon Laboratories", "IBL Healthcare", "Sanofi-Aventis",
            "Otsuka Pakistan"
        ],
        "keywords": [
            "pharmaceutical", "pharma sector", "drug regulatory authority", "drap", "medicine prices",
            "drug pricing policy", "deregulation of medicine", "active pharmaceutical ingredient", "api",
            "raw material import", "hardship cases", "healthcare", "generic medicines", "drug export"
        ]
    },
    "Automobile & Tyres": {
        "tickers": ["INDU", "PSMC", "HCAR", "MTL", "AGTL", "SAZEW", "GHNI", "GHNL", "HINO", "GTYR", "PTL", "SRVI"],
        "companies": [
            "Indus Motor Company", "Pak Suzuki Motor", "Honda Atlas Cars", "Millat Tractors",
            "Al-Ghazi Tractors", "Sazgar Engineering", "Ghandhara Industries", "Ghandhara Nissan",
            "Hinopak Motors", "General Tyre and Rubber", "Panther Tyres", "Service Industries"
        ],
        "keywords": [
            "automobile", "auto sector", "car sales", "pama", "auto assemblers", "auto parts",
            "completely knocked down", "ckd", "cbk", "toyota corolla", "suzuki", "honda civic",
            "tractor sales", "tractor subsidy", "tyre", "tyres", "general tyre", "smuggled tyres",
            "auto financing", "car loans", "ev policy", "electric vehicles"
        ]
    },
    "Cement & Construction": {
        "tickers": ["LUCK", "DGKC", "MLCF", "CHCC", "FCCL", "BWCL", "PIOC", "KOHC", "ACPL", "FLYNG", "THCCL"],
        "companies": [
            "Lucky Cement", "D.G. Khan Cement", "Maple Leaf Cement", "Cherat Cement", 
            "Fauji Cement", "Bestway Cement", "Pioneer Cement", "Kohat Cement", 
            "Attock Cement", "Flying Cement", "Thatta Cement"
        ],
        "keywords": [
            "cement", "cement sector", "cement dispatches", "apcma", "clinker", "local dispatches",
            "cement export", "coal price", "richards bay coal", "afghan coal", "construction sector",
            "psdp", "infrastructure spending", "cements", "cement plant", "capacity expansion"
        ]
    },
    "Fertilizer & Agriculture": {
        "tickers": ["ENGRO", "FFC", "FFBL", "EFERT", "FATIMA"],
        "companies": [
            "Engro Corporation", "Fauji Fertilizer Company", "Fauji Fertilizer Bin Qasim",
            "Engro Fertilizers", "Fatima Fertilizer"
        ],
        "keywords": [
            "fertilizer", "fertiliser", "urea", "dap", "di-ammonium phosphate", "feed gas",
            "fuel gas", "fertilizer subsidy", "urea off-take", "gas concession", "gas allocation",
            "kharif crop", "rabi crop", "wheat crop", "cotton crop", "agricultural output",
            "kisan package", "fertilizer pricing"
        ]
    },
    "Technology & Telecommunications": {
        "tickers": ["SYS", "TRG", "NETSOL", "AVN", "OCTOPUS", "PTC", "WTL", "TELE", "HUMNL"],
        "companies": [
            "Systems Limited", "TRG Pakistan", "Netsol Technologies", "Avanceon Limited",
            "Octopus Digital", "Pakistan Telecommunication Company", "PTCL", "WorldCall Telecom",
            "Telecard", "Hum Network"
        ],
        "keywords": [
            "technology sector", "it exports", "software exports", "freelance earnings", "it services",
            "it industry", "pseb", "telecom", "telecommunication", "5g auction", "spectrum auction",
            "ptcl", "telecom sector", "broadband", "digital pakistan", "tech startup"
        ]
    },
    "Textile & Apparel": {
        "tickers": ["NML", "ILP", "KTML", "GATM", "NCL", "CRTM", "FML", "SML"],
        "companies": [
            "Nishat Mills", "Interloop Limited", "Kohinoor Textile", "Gul Ahmed Textile",
            "Nishat Chunian", "Crescent Textile", "Feroze1888 Mills", "Suraj Cotton Mills"
        ],
        "keywords": [
            "textile", "textile sector", "aptma", "raw cotton", "cotton production", "yarn",
            "garments", "textile exports", "dlto", "duty drawback", "rcet", "regionally competitive energy tariff",
            "spinning", "weaving", "value added textile", "hosiery"
        ]
    },
    "Power Generation & Distribution": {
        "tickers": ["HUBC", "KAPCO", "KEL", "NCPL", "NPL", "LPL", "PKGP", "ALTN"],
        "companies": [
            "Hub Power Company", "Kot Addu Power Company", "K-Electric", "Nishat Chunian Power",
            "Nishat Power", "Lalpir Power", "Pakgen Power", "Altern Energy"
        ],
        "keywords": [
            "power sector", "ipp", "independent power producers", "power generation", "nepra",
            "electricity tariff", "circular debt", "capacity payments", "hydel", "solar power",
            "wind power", "fuel charges adjustment", "fca", "quarterly tariff adjustment", "qta",
            "discos", "power distribution", "coal power"
        ]
    },
    "Gold, Commodities & Foreign Exchange": {
        "tickers": ["PMEX"],
        "companies": ["Pakistan Mercantile Exchange", "All Sindh Saraf Jewellers Association"],
        "keywords": [
            "gold rate", "gold price", "bullion", "per tola", "24-karat gold", "silver price",
            "rupee", "pkr", "usd", "us dollar", "exchange rate", "forex", "interbank", "open market",
            "forex reserves", "foreign exchange reserves", "remittances", "devaluation", "depreciation",
            "smuggling of dollars", "hawala", "hundi", "currency exchange"
        ]
    },
    "Macroeconomic & Fiscal Policy": {
        "tickers": ["KSE100", "KSE30", "KMI30", "ALLSHR"],
        "companies": ["International Monetary Fund", "World Bank", "Asian Development Bank", "Ministry of Finance", "Federal Board of Revenue"],
        "keywords": [
            "imf", "imf programme", "sba", "eff", "tranche", "tax collection", "fbr", "budget",
            "fiscal deficit", "current account deficit", "cad", "current account surplus",
            "cpi inflation", "inflation rate", "headline inflation", "core inflation",
            "kse-100", "kse 100", "stock market", "bull run", "market crash", "trading session",
            "foreign portfolio investment", "fipi", "lipi", "sovereign rating", "moody's", "fitch", "s&p"
        ]
    }
}

class SectorEntityMatcher:
    """Matches text against PSX sectors, company names, tickers, and commodities."""
    
    def __init__(self):
        # Precompile patterns for fast matching
        self.sector_rules = {}
        for sector, data in SECTOR_TAXONOMY.items():
            ticker_pats = [re.compile(r'\b' + re.escape(t) + r'\b') for t in data['tickers']]
            comp_pats = [re.compile(r'\b' + re.escape(c) + r'\b', re.IGNORECASE) for c in data['companies']]
            kw_pats = [re.compile(r'\b' + re.escape(k) + r'\b', re.IGNORECASE) for k in data['keywords']]
            self.sector_rules[sector] = {
                'tickers': ticker_pats,
                'raw_tickers': data['tickers'],
                'companies': comp_pats,
                'raw_companies': data['companies'],
                'keywords': kw_pats
            }
            
    def analyze_text(self, text: str) -> Dict:
        """
        Extracts matched sectors, tickers, companies, and determines relevance to PSX.
        """
        if not text:
            return {"sectors": [], "tickers": [], "companies": [], "is_psx_relevant": False, "relevance_score": 0.0}
            
        matched_sectors = {}
        detected_tickers = set()
        detected_companies = set()
        total_hits = 0
        
        for sector, rules in self.sector_rules.items():
            sector_hits = 0
            
            # Check tickers
            for i, pat in enumerate(rules['tickers']):
                if pat.search(text):
                    detected_tickers.add(rules['raw_tickers'][i])
                    sector_hits += 3 # High weight for ticker match
                    
            # Check company names
            for i, pat in enumerate(rules['companies']):
                if pat.search(text):
                    detected_companies.add(rules['raw_companies'][i])
                    sector_hits += 2 # High weight for company match
                    
            # Check keywords
            for pat in rules['keywords']:
                if pat.search(text):
                    sector_hits += 1
                    
            if sector_hits > 0:
                matched_sectors[sector] = sector_hits
                total_hits += sector_hits
                
        # Rank sectors by hit count
        sorted_sectors = sorted(matched_sectors.keys(), key=lambda s: matched_sectors[s], reverse=True)
        
        is_relevant = total_hits >= 2 or len(detected_tickers) > 0 or len(detected_companies) > 0
        relevance_score = min(1.0, round(total_hits / 6.0, 2))
        
        return {
            "sectors": sorted_sectors,
            "primary_sector": sorted_sectors[0] if sorted_sectors else "General",
            "tickers": sorted(list(detected_tickers)),
            "companies": sorted(list(detected_companies)),
            "is_psx_relevant": is_relevant,
            "relevance_score": relevance_score,
            "hit_weight": total_hits
        }

if __name__ == '__main__':
    matcher = SectorEntityMatcher()
    sample = "OGDC and PPL reported higher gas production while SBP cut the policy rate by 150 bps boosting cement sales for Lucky Cement."
    res = matcher.analyze_text(sample)
    print("Sample Analysis Result:")
    print(res)
