"""PSX Company & Ticker Mapper with aliases, historical renames, and ambiguity guards.

Loads official ticker/company/sector metadata from read-only repository sources and
combines it with verified PSX corporate aliases, historical ticker renames, and
strict disambiguation rules so generic English words never trigger false ticker links.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from data_sources.dataset_loader import CompanyMetadataLoader, CompanyRecord

# Ambiguous tickers / short symbols that collide with ordinary English or Pakistani words.
# These must NEVER be matched as bare lowercase words; they require either full company
# name match, explicit ticker notation (e.g. PSX:SYS, (LUCK)), or strict uppercase + equity context.
AMBIGUOUS_SYMBOLS: Set[str] = {
    "PSX", "KSE", "IMF", "SBP", "GDP", "CPI", "FBR", "ECC", "USD", "PKR", "OPEC",
    "OIL", "GAS", "NET", "POWER", "PACE", "NEXT", "TELE", "HOME", "LOAD", "IMAGE",
    "UNITY", "SILK", "WAVES", "WAVE", "STAR", "TRUST", "FIRST", "PRIME", "MODEL",
    "IDEAL", "DATA", "CASH", "AUTO", "TEXT", "MARI", "HUB", "SYS", "AIR", "BANK",
    "FAST", "LINK", "CITY", "REAL", "FINE", "BEST", "FREE", "OPEN", "HIGH", "LOW",
    "RED", "BLUE", "GREEN", "GOLD", "SUN", "DAWN", "PEARL", "CROWN", "TOWER",
    "SHIELD", "DIAMOND", "SERVICE", "BATA", "ATLAS", "CRESCENT", "PREMIER",
    "GENERAL", "NATIONAL", "UNITED", "ALLIED", "STANDARD", "FRONTIER", "PAK",
    "FATIMA", "LUCKY", "SAIF", "HABIB", "SHIFA", "SEARLE", "ABBOTT", "SHELL",
    "HONDA", "TOYOTA", "SUZUKI", "NESTLE", "LOTUS", "YOUW", "REDCO", "BOP", "NBP",
    "ABL", "UBL", "HBL", "MCB", "BAFL", "BAHL", "FABL", "AKBL", "SNBL", "JSBL",
    "ASKB", "PTC", "TRG", "AVN", "PPL", "POL", "PSO", "NRL", "PRL", "ATRL",
    "SNGP", "SSGC", "KEL", "LUCK", "FCCL", "DGKC", "MLCF", "PIOC", "CHCC", "ACPL",
    "BWCL", "KOHC", "FFC", "EFERT", "EPCL", "ENGRO", "HUBC", "KAPCO", "NCPL",
    "NPL", "LALPIR", "PKGP", "ALTN", "INDU", "HCAR", "PSMC", "MTL", "SAZEW",
    "GTYR", "AGTL", "GHNI", "GHNL", "GLAXO", "SEARL", "HINOON", "ABOT", "AGP",
    "FEROZ", "IBLHL", "CITI", "ILP", "NML", "NCL", "KTML", "GATM", "FAML",
    "ISL", "INIL", "MUGHAL", "ASTL", "AGHA", "PAEL", "DCR", "PABC", "PKGS",
    "COLG", "UPFL", "FFL", "NATF", "FCEPL", "PREMA", "TOMCL", "TGL", "GHGL",
    "PIAA", "PNSC", "PIBTL", "TPLP", "AIRLINK", "NETSOL", "OCTOPUS", "HUMNL",
    "WAFI", "SHEL", "CNERGY", "BYCO", "HASCOL", "APL", "MEBL", "BIPL", "BML",
    "HMB", "SCBPL", "EFUG", "AICL", "JGICL", "IGIHL", "DAWH", "PSEL", "THALL",
}

# Curated PSX major companies: ticker -> (canonical_name, sector, aliases, historical_tickers)
CURATED_PSX_ALIASES: Dict[str, Tuple[str, str, List[str], List[str]]] = {
    # Oil & Gas Exploration & Marketing / Refineries
    "OGDC": ("Oil & Gas Development Company Limited", "Oil & Gas Exploration Companies",
             ["oil and gas development company", "oil & gas development", "ogdcl", "ogdc"], []),
    "PPL": ("Pakistan Petroleum Limited", "Oil & Gas Exploration Companies",
            ["pakistan petroleum limited", "pakistan petroleum", "ppl"], []),
    "MARI": ("Mari Energies Limited", "Oil & Gas Exploration Companies",
             ["mari energies", "mari petroleum", "mpcl", "mari gas"], ["MPCL"]),
    "POL": ("Pakistan Oilfields Limited", "Oil & Gas Exploration Companies",
            ["pakistan oilfields limited", "pakistan oilfields"], []),
    "PSO": ("Pakistan State Oil Company Limited", "Oil & Gas Marketing Companies",
            ["pakistan state oil", "pso"], []),
    "APL": ("Attock Petroleum Limited", "Oil & Gas Marketing Companies",
            ["attock petroleum"], []),
    "HASCOL": ("Hascol Petroleum Limited", "Oil & Gas Marketing Companies",
               ["hascol petroleum", "hascol"], []),
    "WAFI": ("Wafi Energy Pakistan Limited", "Oil & Gas Marketing Companies",
             ["wafi energy", "shell pakistan"], ["SHEL"]),
    "SNGP": ("Sui Northern Gas Pipelines Limited", "Oil & Gas Marketing Companies",
             ["sui northern gas", "sui northern", "sngpl", "sngp"], []),
    "SSGC": ("Sui Southern Gas Company Limited", "Oil & Gas Marketing Companies",
             ["sui southern gas", "sui southern", "ssgcl", "ssgc"], []),
    "ATRL": ("Attock Refinery Limited", "Refinery",
             ["attock refinery", "atrl"], []),
    "NRL": ("National Refinery Limited", "Refinery",
            ["national refinery"], []),
    "PRL": ("Pakistan Refinery Limited", "Refinery",
            ["pakistan refinery"], []),
    "CNERGY": ("Cnergyico PK Limited", "Refinery",
               ["cnergyico", "byco petroleum", "byco"], ["BYCO"]),

    # Commercial Banks
    "HBL": ("Habib Bank Limited", "Commercial Banks",
            ["habib bank limited", "habib bank", "hbl"], []),
    "UBL": ("United Bank Limited", "Commercial Banks",
            ["united bank limited", "united bank", "ubl"], []),
    "MCB": ("MCB Bank Limited", "Commercial Banks",
            ["mcb bank", "muslim commercial bank", "mcb"], []),
    "MEBL": ("Meezan Bank Limited", "Commercial Banks",
             ["meezan bank", "mebl"], []),
    "NBP": ("National Bank of Pakistan", "Commercial Banks",
            ["national bank of pakistan", "nbp"], []),
    "ABL": ("Allied Bank Limited", "Commercial Banks",
            ["allied bank limited", "allied bank"], []),
    "BAHL": ("Bank AL Habib Limited", "Commercial Banks",
             ["bank al habib", "bank al-habib", "bahl"], []),
    "BAFL": ("Bank Alfalah Limited", "Commercial Banks",
             ["bank alfalah", "alfalah bank", "bafl"], []),
    "FABL": ("Faysal Bank Limited", "Commercial Banks",
             ["faysal bank", "fabl"], []),
    "BOP": ("The Bank of Punjab", "Commercial Banks",
            ["bank of punjab"], []),
    "AKBL": ("Askari Bank Limited", "Commercial Banks",
             ["askari bank", "akbl"], []),
    "HMB": ("Habib Metropolitan Bank Limited", "Commercial Banks",
            ["habib metropolitan bank", "habibmetro", "habib metro"], []),
    "SCBPL": ("Standard Chartered Bank (Pakistan) Limited", "Commercial Banks",
              ["standard chartered pakistan", "standard chartered bank pakistan", "scbpl"], []),
    "BIPL": ("BankIslami Pakistan Limited", "Commercial Banks",
             ["bankislami", "bank islami"], []),
    "SNBL": ("Soneri Bank Limited", "Commercial Banks",
             ["soneri bank"], []),
    "JSBL": ("JS Bank Limited", "Commercial Banks",
             ["js bank"], []),
    "BOK": ("The Bank of Khyber", "Commercial Banks",
            ["bank of khyber"], []),

    # Cement
    "LUCK": ("Lucky Cement Limited", "Cement",
             ["lucky cement", "lucky core", "luck"], []),
    "DGKC": ("D.G. Khan Cement Company Limited", "Cement",
             ["dg khan cement", "d.g. khan cement", "dgkc"], []),
    "MLCF": ("Maple Leaf Cement Factory Limited", "Cement",
             ["maple leaf cement", "mlcf"], []),
    "FCCL": ("Fauji Cement Company Limited", "Cement",
             ["fauji cement", "fccl"], []),
    "PIOC": ("Pioneer Cement Limited", "Cement",
             ["pioneer cement", "pioc"], []),
    "CHCC": ("Cherat Cement Company Limited", "Cement",
             ["cherat cement", "chcc"], []),
    "BWCL": ("Bestway Cement Limited", "Cement",
             ["bestway cement", "bwcl"], []),
    "KOHC": ("Kohat Cement Company Limited", "Cement",
             ["kohat cement", "kohc"], []),
    "ACPL": ("Attock Cement Pakistan Limited", "Cement",
             ["attock cement", "acpl"], []),
    "FLYNG": ("Flying Cement Company Limited", "Cement",
              ["flying cement"], []),
    "POWER": ("Power Cement Limited", "Cement",
              ["power cement"], []),

    # Fertilizer & Chemicals
    # FFBL was a separately listed company until it merged into FFC (Jan 2025). The price panel has
    # FFBL rows up to 2024-12, so its news must stay on FFBL, not be moved to FFC.
    "FFC": ("Fauji Fertilizer Company Limited", "Fertilizer",
            ["fauji fertilizer company", "fauji fertilizer", "ffc"], []),
    "FFBL": ("Fauji Fertilizer Bin Qasim Limited", "Fertilizer",
             ["fauji fertilizer bin qasim", "ffbl"], []),
    "EFERT": ("Engro Fertilizers Limited", "Fertilizer",
              ["engro fertilizers", "engro fertilizer", "efert"], []),
    "ENGRO": ("Engro Corporation Limited", "Fertilizer",
              ["engro corporation", "engro corp", "engro holdings", "engro"], []),
    "FATIMA": ("Fatima Fertilizer Company Limited", "Fertilizer",
               ["fatima fertilizer", "fatima group"], []),
    "EPCL": ("Engro Polymer & Chemicals Limited", "Chemical",
             ["engro polymer", "epcl"], []),
    "LOTCHEM": ("Lotte Chemical Pakistan Limited", "Chemical",
                ["lotte chemical pakistan", "lotte chemical", "lotchem"], []),
    "LCI": ("Lucky Core Industries Limited", "Chemical",
            ["lucky core industries", "ici pakistan"], ["ICI"]),
    "COLG": ("Colgate-Palmolive (Pakistan) Limited", "Chemical",
             ["colgate palmolive pakistan", "colgate-palmolive pakistan"], []),

    # Power Generation & Distribution
    "HUBC": ("The Hub Power Company Limited", "Power Generation & Distribution",
             ["hub power company", "hub power", "hubco", "hubc"], []),
    "KEL": ("K-Electric Limited", "Power Generation & Distribution",
            ["k-electric", "k electric", "kelectric", "karachi electric", "kesc"], ["KESC"]),
    "KAPCO": ("Kot Addu Power Company Limited", "Power Generation & Distribution",
              ["kot addu power", "kapco"], []),
    "NCPL": ("Nishat Chunian Power Limited", "Power Generation & Distribution",
             ["nishat chunian power", "ncpl"], []),
    "NPL": ("Nishat Power Limited", "Power Generation & Distribution",
            ["nishat power"], []),
    "ALTN": ("Altern Energy Limited", "Power Generation & Distribution",
             ["altern energy"], []),
    "EPQL": ("Engro Powergen Qadirpur Limited", "Power Generation & Distribution",
             ["engro powergen", "epql"], []),
    "LALPIR": ("Lalpir Power Limited", "Power Generation & Distribution",
               ["lalpir power"], []),
    "PKGP": ("Pakgen Power Limited", "Power Generation & Distribution",
             ["pakgen power"], []),

    # Technology & Communication
    "SYS": ("Systems Limited", "Technology & Communication",
            ["systems limited", "systems ltd"], []),
    "TRG": ("TRG Pakistan Limited", "Technology & Communication",
            ["trg pakistan", "the resource group pakistan"], []),
    "NETSOL": ("NetSol Technologies Limited", "Technology & Communication",
               ["netsol technologies", "netsol"], []),
    "AVN": ("Avanceon Limited", "Technology & Communication",
            ["avanceon"], []),
    "AIRLINK": ("Air Link Communication Limited", "Technology & Communication",
                ["air link communication", "airlink communication", "airlink"], []),
    "PTC": ("Pakistan Telecommunication Company Limited", "Technology & Communication",
            ["pakistan telecommunication", "ptcl"], []),
    "OCTOPUS": ("Octopus Digital Limited", "Technology & Communication",
                ["octopus digital"], []),
    "HUMNL": ("Hum Network Limited", "Technology & Communication",
              ["hum network"], []),
    "TELE": ("Telecard Limited", "Technology & Communication",
             ["telecard"], []),

    # Automobile Assembler & Parts / Tyres
    "INDU": ("Indus Motor Company Limited", "Automobile Assembler",
             ["indus motor company", "indus motor", "toyota indus"], []),
    "HCAR": ("Honda Atlas Cars (Pakistan) Limited", "Automobile Assembler",
             ["honda atlas cars", "honda atlas"], []),
    "PSMC": ("Pak Suzuki Motor Company Limited", "Automobile Assembler",
             ["pak suzuki motor", "pak suzuki", "psmc"], []),
    "SAZEW": ("Sazgar Engineering Works Limited", "Automobile Assembler",
              ["sazgar engineering", "sazgar", "sazew"], []),
    "MTL": ("Millat Tractors Limited", "Automobile Assembler",
            ["millat tractors", "mtl"], []),
    "AGTL": ("Al-Ghazi Tractors Limited", "Automobile Assembler",
             ["al-ghazi tractors", "al ghazi tractors", "agtl"], []),
    "GHNI": ("Ghandhara Industries Limited", "Automobile Assembler",
             ["ghandhara industries", "ghni"], []),
    "GHNL": ("Ghandhara Automobiles Limited", "Automobile Assembler",
             ["ghandhara automobiles", "ghandhara nissan", "ghnl"], []),
    "GTYR": ("Ghandhara Tyre & Rubber Company Limited", "Automobile Parts & Accessories",
             ["ghandhara tyre", "general tyre and rubber", "general tyre pakistan", "gtyr"], []),
    "THALL": ("Thal Limited", "Automobile Parts & Accessories",
              ["thal limited"], []),
    "PTL": ("Panther Tyres Limited", "Automobile Parts & Accessories",
            ["panther tyres", "panther tyre"], []),

    # Pharmaceuticals
    "SEARL": ("The Searle Company Limited", "Pharmaceuticals",
              ["searle company", "the searle", "searle pakistan", "searl"], []),
    "GLAXO": ("GlaxoSmithKline Pakistan Limited", "Pharmaceuticals",
              ["glaxosmithkline pakistan", "gsk pakistan", "glaxo pakistan"], []),
    "HINOON": ("Highnoon Laboratories Limited", "Pharmaceuticals",
               ["highnoon laboratories", "highnoon pharma", "hinoon"], []),
    "ABOT": ("Abbott Laboratories (Pakistan) Limited", "Pharmaceuticals",
             ["abbott laboratories pakistan", "abbott pakistan"], []),
    "AGP": ("AGP Limited", "Pharmaceuticals",
            ["agp limited", "agp pharma"], []),
    "FEROZ": ("Ferozsons Laboratories Limited", "Pharmaceuticals",
              ["ferozsons laboratories", "ferozsons"], []),
    "CPHL": ("Citi Pharma Limited", "Pharmaceuticals",
             ["citi pharma"], []),
    "BFBIO": ("BF Biosciences Limited", "Pharmaceuticals",
              ["bf biosciences"], []),

    # Food, Consumer, Textile, Steel, Logistics, Others
    "NESTLE": ("Nestle Pakistan Limited", "Food & Personal Care Products",
               ["nestle pakistan"], []),
    "UPFL": ("Unilever Pakistan Foods Limited", "Food & Personal Care Products",
             ["unilever pakistan foods", "unilever pakistan"], []),
    "FFL": ("Fauji Foods Limited", "Food & Personal Care Products",
            ["fauji foods"], []),
    "NATF": ("National Foods Limited", "Food & Personal Care Products",
             ["national foods limited", "national foods"], []),
    "UNITY": ("Unity Foods Limited", "Food & Personal Care Products",
              ["unity foods"], []),
    "FCEPL": ("FrieslandCampina Engro Pakistan Limited", "Food & Personal Care Products",
              ["frieslandcampina engro", "engro foods", "fcepl"], ["EFOODS"]),
    "ILP": ("Interloop Limited", "Textile Composite",
            ["interloop limited", "interloop"], []),
    "NML": ("Nishat Mills Limited", "Textile Composite",
            ["nishat mills", "nml"], []),
    "NCL": ("Nishat (Chunian) Limited", "Textile Composite",
            ["nishat chunian limited", "nishat chunian"], []),
    "GATM": ("Gul Ahmed Textile Mills Limited", "Textile Composite",
             ["gul ahmed textile", "gul ahmed"], []),
    "KTML": ("Kohinoor Textile Mills Limited", "Textile Composite",
             ["kohinoor textile"], []),
    "ISL": ("International Steels Limited", "Engineering",
            ["international steels limited", "international steels"], []),
    "INIL": ("International Industries Limited", "Engineering",
             ["international industries limited", "international industries"], []),
    "MUGHAL": ("Mughal Iron & Steel Industries Limited", "Engineering",
               ["mughal iron", "mughal steel", "mughal steels"], []),
    "ASTL": ("Amreli Steels Limited", "Engineering",
             ["amreli steels", "amreli steel", "astl"], []),
    "AGHA": ("Agha Steel Industries Limited", "Engineering",
             ["agha steel industries", "agha steel"], []),
    "PAEL": ("Pak Elektron Limited", "Cable & Electrical Goods",
             ["pak elektron", "pael"], []),
    "PKGS": ("Packages Limited", "Paper & Board",
             ["packages limited", "packages ltd"], []),
    "PABC": ("Pakistan Aluminium Beverage Cans Limited", "Miscellaneous",
             ["pakistan aluminium beverage cans", "pabc"], []),
    "DCR": ("Dolmen City REIT", "Real Estate Investment Trust",
            ["dolmen city reit", "dolmen city"], []),
    "TGL": ("Tariq Glass Industries Limited", "Glass & Ceramics",
            ["tariq glass"], []),
    "GHGL": ("Ghani Glass Limited", "Glass & Ceramics",
             ["ghani glass"], []),
    "PIAA": ("Pakistan International Airlines Corporation", "Transport",
             ["pakistan international airlines", "pia privatization", "pia"], []),
    "PNSC": ("Pakistan National Shipping Corporation", "Transport",
             ["pakistan national shipping", "pnsc"], []),
    "PIBTL": ("Pakistan International Bulk Terminal Limited", "Transport",
              ["pakistan international bulk terminal", "pibtl"], []),
    "PACE": ("Pace (Pakistan) Limited", "Property",
             ["pace pakistan"], []),
    "IMAGE": ("Image Pakistan Limited", "Textile Composite",
              ["image pakistan"], []),
    "WAVES": ("Waves Corporation Limited", "Cable & Electrical Goods",
              ["waves corporation", "waves singer"], []),
    "BATA": ("Bata Pakistan Limited", "Leather & Tanneries",
             ["bata pakistan"], []),
    "SRVI": ("Service Industries Limited", "Leather & Tanneries",
             ["service industries limited", "service global footwear"], []),
    "SHFA": ("Shifa International Hospitals Limited", "Miscellaneous",
             ["shifa international hospital", "shifa international"], []),
    "PAKT": ("Pakistan Tobacco Company Limited", "Tobacco",
             ["pakistan tobacco company", "pakistan tobacco"], []),
    "PMPK": ("Philip Morris (Pakistan) Limited", "Tobacco",
             ["philip morris pakistan"], []),
    "AICL": ("Adamjee Insurance Company Limited", "Insurance",
             ["adamjee insurance"], []),
    "EFUG": ("EFU General Insurance Limited", "Insurance",
             ["efu general insurance", "efu insurance"], []),
    "DAWH": ("Dawood Hercules Corporation Limited", "Inv. Banks / Inv. Cos. / Securities Cos.",
             ["dawood hercules"], []),
}

# Suffixes stripped when automatically generating normalized company name aliases
LEGAL_SUFFIX_RE = re.compile(
    r"\b(?:limited|ltd\.?|company|co\.?|corporation|corp\.?|pakistan|industries|mills|factory|holdings|group|\(pakistan\)|\(pvt\.?\))\b",
    flags=re.IGNORECASE,
)


@dataclass
class TickerAliasEntry:
    ticker: str
    company_name: str
    sector: str
    aliases: List[str] = field(default_factory=list)
    historical_tickers: List[str] = field(default_factory=list)
    is_ambiguous_symbol: bool = False
    is_kse100: bool = False


class PSXTickerMapper:
    """Registry of PSX tickers, normalized company names, aliases, and historical renames."""

    def __init__(self, metadata_loader: Optional[CompanyMetadataLoader] = None) -> None:
        self.metadata_loader = metadata_loader or CompanyMetadataLoader()
        self.entries: Dict[str, TickerAliasEntry] = {}
        self.historical_to_current: Dict[str, str] = {}
        self.alias_to_ticker: Dict[str, str] = {}
        self._build_registry()

    def _build_registry(self) -> None:
        # 1. Load metadata from repository files
        raw_companies: Dict[str, CompanyRecord] = self.metadata_loader.load_companies()
        for sym, rec in raw_companies.items():
            self.entries[sym] = TickerAliasEntry(
                ticker=sym,
                company_name=rec.company_name,
                sector=rec.sector or rec.sector_category or "Unknown",
                aliases=[],
                historical_tickers=[],
                is_ambiguous_symbol=(sym in AMBIGUOUS_SYMBOLS or len(sym) <= 3),
                is_kse100=rec.is_kse100,
            )

        # 2. Merge curated PSX aliases & historical ticker mappings
        for sym, (cname, sector, aliases, hist) in CURATED_PSX_ALIASES.items():
            if sym not in self.entries:
                self.entries[sym] = TickerAliasEntry(
                    ticker=sym,
                    company_name=cname,
                    sector=sector,
                    aliases=list(aliases),
                    historical_tickers=list(hist),
                    is_ambiguous_symbol=(sym in AMBIGUOUS_SYMBOLS or len(sym) <= 3),
                    is_kse100=True,
                )
            else:
                entry = self.entries[sym]
                if not entry.company_name:
                    entry.company_name = cname
                if not entry.sector or entry.sector == "Unknown":
                    entry.sector = sector
                entry.aliases = sorted(set(entry.aliases) | {a.lower() for a in aliases})
                entry.historical_tickers = sorted(set(entry.historical_tickers) | set(hist))

            for h in hist:
                self.historical_to_current[h.upper()] = sym

        # 3. Auto-derive safe normalized company name variants for all named companies
        for sym, entry in self.entries.items():
            derived: Set[str] = {a.lower().strip() for a in entry.aliases if a.strip()}
            if entry.company_name:
                full_low = re.sub(r"\s+", " ", entry.company_name.lower()).strip()
                if len(full_low) >= 6:
                    derived.add(full_low)
                # Without trailing "limited" / "ltd"
                no_ltd = re.sub(r"\b(?:limited|ltd\.?)\b", "", full_low, flags=re.IGNORECASE)
                no_ltd = re.sub(r"\s+", " ", no_ltd).strip(" .,-()")
                # A single word left after removing "Limited" is usually an ordinary English
                # word ("Systems Limited" -> "systems", "Packages Limited" -> "packages").
                # Auto-adding it linked 126 of 131 SYS articles to weather/policy news, so a
                # single-word alias is only allowed if it was curated by hand above.
                if (
                    len(no_ltd) >= 6
                    and no_ltd.upper() not in AMBIGUOUS_SYMBOLS
                    and (" " in no_ltd or no_ltd in derived)
                ):
                    derived.add(no_ltd)
                # Core name only if multi-word and unambiguous
                core = re.sub(r"\s+", " ", LEGAL_SUFFIX_RE.sub(" ", full_low)).strip(" .,-()")
                if len(core) >= 8 and " " in core and core.upper() not in AMBIGUOUS_SYMBOLS:
                    derived.add(core)
            entry.aliases = sorted(derived, key=len, reverse=True)
            for al in entry.aliases:
                # Never overwrite a longer/curated collision carelessly; prefer KSE-100
                if al not in self.alias_to_ticker or entry.is_kse100:
                    self.alias_to_ticker[al] = sym

    def resolve_ticker(self, raw_symbol: str) -> Optional[str]:
        """Resolve a ticker symbol (including historical renames) to its canonical PSX ticker."""
        if not raw_symbol:
            return None
        s = raw_symbol.strip().upper()
        if s in self.historical_to_current:
            return self.historical_to_current[s]
        if s in self.entries:
            return s
        return None

    def get_entry(self, ticker: str) -> Optional[TickerAliasEntry]:
        resolved = self.resolve_ticker(ticker)
        return self.entries.get(resolved) if resolved else None

    def list_tickers(self) -> List[str]:
        return sorted(self.entries.keys())
