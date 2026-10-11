# INVESTOPAK (PSX Prototype)

INVESTOPAK is an AI-assisted investment decision-support and quantitative market regime detection platform tailored for the Pakistan Stock Exchange (PSX).

This repository contains the prototype frontend interface, feasibility spikes for multi-regime quantitative modeling, and quantitative calibration evaluations (Brier Score, Expected Calibration Error).

---

## Repository Structure

```text
PSX-prototype-/
├── .github/
│   └── pull_request_template.md    # Pull request checklist & review template
├── docs/
│   └── milestones.md               # Module 1 tracking table & milestone matrix
├── .gitignore                      # Root Git ignore rules (Python, venv, SQLite, IDEs)
├── CONTRIBUTING.md                 # Contribution guidelines, branch conventions & PR workflow
├── README.md                       # Project overview and setup instructions
└── InvestGen-Landing/              # Prototype interface & feasibility spikes
    ├── index.html                  # Landing page
    ├── dashboard.html              # Portfolio & market analytics dashboard
    ├── screener-demo.html          # Interactive AI stock screener demo
    ├── calibration.html            # Quantitative model calibration & reliability workbench
    ├── css/                        # Frontend stylesheets
    ├── js/                         # Client-side scripts & visualization logic
    ├── data/                       # Pre-cached market data (market_data.json)
    ├── poc_results.json            # Model feasibility benchmark outputs
    ├── requirements.txt            # Python dependencies (pandas, psxdata)
    ├── poc_feasibility_spike.py    # Initial regime detection feasibility spike
    └── unified_comparison.py       # Offline Brier score & ECE model comparison script
```

---

## Getting Started

### 1. Running the Frontend Prototype

The frontend is built with vanilla HTML5, CSS3, and JavaScript (ES6) with CDN assets (Chart.js, FontAwesome). It requires no build step or package manager.

#### Option A: Local Python Web Server (Recommended)
From the repository root directory, run:
```bash
python -m http.server 8000 --directory InvestGen-Landing
```
Then navigate to:
* **Landing Page**: [http://localhost:8000](http://localhost:8000)
* **AI Screener Demo**: [http://localhost:8000/screener-demo.html](http://localhost:8000/screener-demo.html)
* **Model Calibration Workbench**: [http://localhost:8000/calibration.html](http://localhost:8000/calibration.html)

#### Option B: Direct File Open
You can also open `InvestGen-Landing/index.html` directly in any modern web browser.

---

### 2. Quantitative Model & Calibration Scripts

The repository includes offline feasibility experiments to evaluate regime detection models (HMM vs GMM vs Rule-Based heuristics) and confidence calibration (Brier Score, ECE).

#### Requirements
* Python 3.10+ (tested on Python 3.13)

#### Setup
1. (Optional) Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # macOS/Linux:
   source .venv/bin/activate
   ```
2. Install base dependencies:
   ```bash
   pip install -r InvestGen-Landing/requirements.txt
   ```
   *Note: Running `unified_comparison.py` also utilizes `scikit-learn` and `numpy` for statistical evaluations:*
   ```bash
   pip install scikit-learn numpy
   ```

#### Running the Unified Evaluation
To run the offline quantitative comparison across the 4 PSX test cases (LUCK, ENGRO, OGDC, SYS):
```bash
python InvestGen-Landing/unified_comparison.py
```

---

### 3. Backend Service Status

* **Current Branch**: Backend service files are **not present** on the `main` or `feat/taha-calibration-ci` branch.
* **Status**: A FastAPI backend service (`InvestGen-Landing/backend/`) is actively being developed by a teammate on the remote branch `origin/manahil`.
* Verified setup, API endpoints, and running instructions for the backend service will be documented here once that branch is integrated into the team integration branch (`develop`).

---

## Continuous Integration & Release Automation

The repository includes a GitHub Actions workflow defined in [`.github/workflows/ci.yml`](.github/workflows/ci.yml):
* **Validation**: Automatically triggers on pushes and pull requests targeting `main` and `develop`. It compiles Python source files to ensure syntax integrity, installs requirements if present, and executes automated test suites (or logs a notice when test suites are still under development on isolated feature branches).
* **Draft Releases**: Automatically triggers when a semantic version tag (e.g., `v0.1.0`) is pushed. It builds a clean ZIP archive of the repository using `git archive` (excluding caches, virtual environments, and IDE configs) and publishes a **Draft** GitHub Release for team review before final publication.

---

## Contributing and Milestones

* See [CONTRIBUTING.md](file:///c:/Users/Taha%20Salam/OneDrive/Documents/PSX-prototype-/CONTRIBUTING.md) for branch naming conventions (`feat/*`, `fix/*`), review procedures, and integration workflows.
* See [docs/milestones.md](file:///c:/Users/Taha%20Salam/OneDrive/Documents/PSX-prototype-/docs/milestones.md) for Module 1 mid-evaluation status and owner assignments.
