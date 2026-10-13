# Pakistan Stock Exchange (PSX): Core Liquid Ticker Universe

This universe comprises the most liquid constituents of the **KSE-30** and **KSE-100** benchmark indices, representing the primary evaluation targets for INVESTOPAK regime characterisation, GA parameter optimization, and screener interactions.

---

## 1. Benchmark Indices

| Ticker / Symbol | Full Name / Description | Category | Weight / Role |
| :--- | :--- | :--- | :--- |
| **KSE100** | KSE-100 Index | Benchmark Index | Primary market-wide benchmark |
| **KSE30** | KSE-30 Index | Blue-chip Index | Free-float market-cap liquid leaders |

---

## 2. Sectoral Constituents (Liquid Equities)

### Commercial Banks
| Ticker | Company Name | Trading Board | Notes |
| :--- | :--- | :--- | :--- |
| **MEBL** | Meezan Bank Limited | Ready / Futures | Largest Islamic commercial bank |
| **MCB** | MCB Bank Limited | Ready / Futures | High dividend payout, liquid banking blue-chip |
| **UBL** | United Bank Limited | Ready / Futures | High dividend yield, active institutional volume |
| **HBL** | Habib Bank Limited | Ready / Futures | Benchmark banking heavyweight |
| **BAFL** | Bank Alfalah Limited | Ready / Futures | Active retail and corporate trading volume |

### Oil & Gas Exploration & Production (E&P)
| Ticker | Company Name | Trading Board | Notes |
| :--- | :--- | :--- | :--- |
| **OGDC** | Oil & Gas Development Co. | Ready / Futures | Index heavyweight, sovereign E&P leader |
| **PPL** | Pakistan Petroleum Limited | Ready / Futures | Sovereign exploration leader, gas portfolio |
| **MARI** | Mari Petroleum Company Ltd | Ready / Futures | High-margin exploration & production |
| **POL** | Pakistan Oilfields Limited | Ready / Futures | High dividend E&P constituent |

### Oil & Gas Marketing & Refineries
| Ticker | Company Name | Trading Board | Notes |
| :--- | :--- | :--- | :--- |
| **PSO** | Pakistan State Oil | Ready / Futures | Largest fuel retailer, circular debt exposure |
| **ATRL** | Attock Refinery Limited | Ready / Futures | High volatility, high beta trading scrip |
| **PRL** | Pakistan Refinery Limited | Ready / Futures | High volume refinery stock |

### Fertilizers & Petrochemicals
| Ticker | Company Name | Trading Board | Notes |
| :--- | :--- | :--- | :--- |
| **ENGRO** | Engro Corporation Limited | Ready / Futures | Premier diversified conglomerate |
| **FFC** | Fauji Fertilizer Company | Ready / Futures | Stable defensive dividend stock |
| **EFERT** | Engro Fertilizers Limited | Ready / Futures | High dividend payout, consumer agriculture |
| **EPCL** | Engro Polymer & Chemicals | Ready / Futures | PVC producer, petrochemicals leader |

### Cement & Construction Materials
| Ticker | Company Name | Trading Board | Notes |
| :--- | :--- | :--- | :--- |
| **LUCK** | Lucky Cement Limited | Ready / Futures | Largest cement manufacturer, conglomerate |
| **DGKC** | D.G. Khan Cement Company | Ready / Futures | High-beta cement cyclical |
| **MLCF** | Maple Leaf Cement Factory | Ready / Futures | High liquidity retail and institutional favorite |
| **FCCL** | Fauji Cement Company Ltd | Ready / Futures | Northern and central region volume leader |

### Technology & Communication
| Ticker | Company Name | Trading Board | Notes |
| :--- | :--- | :--- | :--- |
| **SYS** | Systems Limited | Ready / Futures | Leading IT exporter, mega-cap tech growth |
| **TRG** | TRG Pakistan Limited | Ready / Futures | High-beta venture tech investment holding |
| **NETSOL** | NetSol Technologies Ltd | Ready / Futures | Export software and leasing solutions |
| **PTC** | Pakistan Telecommunication | Ready / Futures | National telecom infrastructure |

### Power Generation & Distribution
| Ticker | Company Name | Trading Board | Notes |
| :--- | :--- | :--- | :--- |
| **HUBC** | The Hub Power Company Ltd | Ready / Futures | Largest independent power producer (IPP) |
| **KEL** | K-Electric Limited | Ready / Futures | Highest volume retail equity in PSX |
| **KAPCO** | Kot Addu Power Company | Ready / Futures | Liquid IPP with historical dividend track |

### Pharmaceuticals & Consumer Goods
| Ticker | Company Name | Trading Board | Notes |
| :--- | :--- | :--- | :--- |
| **SEARL** | The Searle Company Ltd | Ready / Futures | Active pharmaceutical trading equity |
| **NESTLE** | Nestlé Pakistan Limited | Ready | Mega-cap FMCG multinational |
| **UNITY** | Unity Foods Limited | Ready / Futures | High turnover retail consumer scrip |

---

## 3. Data Integration Standard
* Each stock corresponds to `backend/data/stocks/TICKER.csv`.
* Columns required: `Date`, `Open`, `High`, `Low`, `Close`, `Volume`.
* Minimum history threshold: 250 trading rows (~1 trading year) for HMM regime stability.
