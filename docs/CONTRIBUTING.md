# Contributing to INVESTOPAK (PSX Prototype)

Thank you for contributing to the INVESTOPAK Final Year Project repository. To maintain codebase integrity and ensure smooth collaboration across all team members, please follow the guidelines below.

---

## 1. Branching Strategy

We use a feature-branch workflow structured around two primary shared branches:

* **`main` (Production / Release Branch)**:
  * Contains stable, evaluated deliverables and release milestones.
  * Direct commits to `main` are discouraged.
  * *Note*: Branch protection rules on GitHub (e.g., required PR reviews, passing status checks) are recommended and will be formally configured upon team agreement.

* **`develop` (Proposed Integration Branch)**:
  * Serves as the central integration branch where completed features are merged and tested together before final milestone releases.
  * **Team Status**: The `develop` branch is currently proposed and pending team consensus/creation on GitHub. Until `develop` is created, feature branches should branch from `main` with careful isolation.

### Feature & Fix Branches
All active work should take place on dedicated branches branching off `develop` (or `main` until `develop` is established):

| Branch Prefix | Usage | Example |
| :--- | :--- | :--- |
| `feat/<name>-<topic>` | New features, spikes, or infrastructure | `feat/taha-calibration-ci` |
| `fix/<name>-<topic>` | Bug fixes or interface corrections | `fix/immad-screener-layout` |
| `docs/<name>-<topic>` | Pure documentation updates | `docs/taha-milestone-update` |

---

## 2. Development Workflow

1. **Sync Latest Changes**:
   ```bash
   git fetch origin
   ```
2. **Create Your Feature Branch**:
   ```bash
   git checkout -b feat/<your-name>-<feature-description>
   ```
3. **Keep Personal Settings Untracked**:
   * Do not commit local IDE files (`.vscode/`), personal configuration (`pyrightconfig.json`), virtual environment directories (`.venv/`), or SQLite database instances (`*.db`). These patterns are tracked in the root `.gitignore`.
4. **Test Before Committing**:
   * If working on Python code, verify syntax and run self-tests locally.
   * If modifying frontend pages in `InvestGen-Landing/`, test by serving locally (see `README.md`) and checking the browser developer console for errors.

---

## 3. Pull Request and Review Process

1. **Push Branch**:
   ```bash
   git push -u origin feat/<your-name>-<feature-description>
   ```
2. **Open a Pull Request**:
   * Target the agreed integration branch (`develop` once established, or `main`).
   * Fill out all sections of `.github/pull_request_template.md`.
3. **Code Review**:
   * Require review from at least one teammate before merging.
   * Ensure changes do not break or overwrite components owned by teammates (e.g., frontend screener vs. backend engine vs. calibration spike).
4. **Merge**:
   * Use "Squash and merge" or standard merge commit as agreed by the team to keep Git history clean.
