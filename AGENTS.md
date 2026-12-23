# CareAI Project Instructions — Recovery Protocol (`old`)

## Persistent Recovery Trigger: `old`

Whenever the user types **exactly** `old` (case-insensitive, trimmed of whitespace), treat it as an explicit request to recover the **original working CareAI v1.0 baseline** from the permanent GitHub recovery checkpoint recorded below.

### Recorded Permanent Recovery Checkpoint (Verified)

- **Repository:** `https://github.com/Vineeth-KK/AI-Mental-Health-System.git`
- **Recovery Branch:** `careai-original-working-version`
- **Recovery Tag (annotated):** `careai-v1-stable`
- **Tag Object SHA:** `6942a4add5e6437802aba40e547c27dcbc2b076a`
- **Exact Target Commit SHA:** `43937effe321afc13fb00bdcadb0a2714a7b38a7`
- **Commit Summary:** `fix(ai): migrate Groq models to gpt-oss, add dynamic model verification, resolve repeated-response issue, and improve error transparency`
- **Pre-existing Preserved Checkpoints:**
  - Branch `careai-before-dual-environment` & tag `careai-before-dual-environment-tag` -> `151163f70f348afd45fca0dacfbcf2369d8e66f2`
  - Branch `backup-state-3ad96bb` -> `3ad96bb1a6f064a62f2dd9a6e0a138c60d17c004`

### Pre-existing & Phase Checkpoints (Verified)

- **Original Working Baseline (`old`):**
  - Branch: `careai-original-working-version` | Tag: `careai-v1-stable` (obj `6942a4add5e6437802aba40e547c27dcbc2b076a`)
  - Target Commit SHA: `43937effe321afc13fb00bdcadb0a2714a7b38a7`
- **Phase 0 Hardening Checkpoint (`phase0`):**
  - Branch: `careai-v2-phase-0` | Tag: `careai-v2-p0` (obj `dfdb10c769aa9e4b7ffa0957a8dbae35b45821b5`)
  - Target Commit SHA: `2e480f440ffc9328dbc0377931367aaae2028031`
  - Commit Summary: `feat(careai-v2): complete phase 0 security hardening and baseline fixes`
- **Phase 1 Privacy Checkpoint (`phase1`):**
  - Branch: `careai-v2-phase-1` | Tag: `careai-v2-p1` (obj `7daf151f95f935d0565ceffe9e2130b9dc439578`)
  - Target Commit SHA: `960adb62e8e9033c0965519bf1e0d9c013a1fc83`
  - Commit Summary: `feat(careai-v2): complete phase 1 privacy consent and data controls`
- **Phase 2 Orchestration Checkpoint (`phase2`):**
  - Branch: `careai-v2-phase-2` | Tag: `careai-v2-p2` (obj `28bddb8354283f641e652e806292b6cea091dd39`)
  - Target Commit SHA: `359bbe564244bf3d335c3436a0e95c2fca078916`
  - Commit Summary: `feat(careai-v2): complete phase 2 advanced agent orchestration and resilience`
- **Phase 3 Memory, RAG & Eval Checkpoint (`phase3`):**
  - Branch: `careai-v2-phase-3` | Tag: `careai-v2-p3` (obj `695a4c47c78844a2d6f7d48c6050574c89e0681d`)
  - Target Commit SHA: `03177ed6ec7ec6deb39d6c3dfb4e250c9180a7ab`
  - Commit Summary: `feat(careai-v2): complete phase 3 semantic memory hybrid RAG and AI evaluation centre`
- **Phase 4 Wellbeing Intelligence & XAI Checkpoint (`phase4`):**
  - Branch: `careai-v2-phase-4` | Tag: `careai-v2-p4` (obj `a16758aaae04910ddb3b690b2e97d979d8230285`)
  - Target Commit SHA: `46a64c15b44f26fd83b2524ac1ff576c449c50cb`
  - Commit Summary: `feat(careai-v2): complete phase 4 personal wellbeing intelligence and explainable AI`
- **Phase 5 Adaptive Planning & Counselor Intel Checkpoint (`phase5`):**
  - Branch: `careai-v2-phase-5` | Tag: `careai-v2-p5` (obj `adfa5b45a85f49eb597913fe10bdd003c39eccd2`)
  - Target Commit SHA: `5318389fe42d88e78c3888c62aaf182b45230868`
  - Commit Summary: `feat(careai-v2): complete phase 5 adaptive planning and counselor intelligence`
- **Phase 6 Multilingual Voice Companion & Safety Checkpoint (`phase6`):**
  - Branch: `careai-v2-phase-6` | Tag: `careai-v2-p6` (obj `8b4bc3cd91b0e58032039bd1f655f1963a8452a9`)
  - Target Commit SHA: `0e51fdb3ed53e0094e4ce8f1cf52c6d372efeca9`
  - Commit Summary: `feat(careai-v2): complete phase 6 multilingual voice companion and safety`
- **Phase 7 Integration & QA Pre-Redesign Checkpoint (`phase7`):**
  - Branch: `careai-v2-phase-7` | Tag: `careai-v2-p7` (obj `2898affb6d64d1bfaacea7206c808203cf7bbb84`)
  - Target Commit SHA: `c8dd064168b8764d5ebb3950c27dc91701dc2a3f`
  - Commit Summary: `feat(careai-v2): complete phase 7 integration and quality assurance`
- **Phase 8 UI/UX Redesign Checkpoint (`phase8`):**
  - Branch: `careai-v2-phase-8` | Tag: `careai-v2-p8` (obj `1fea1a0324b11de572ffc9473d3892db03456df1`)
  - Target Commit SHA: `aed6fb5c1a83af16936f4330edaff4df937546e2`
  - Commit Summary: `feat(careai-v2): complete phase 8 UI/UX redesign with Serene Clinical Clarity`
- **Phase 9 Production Checkpoint (`phase9` / `oldui`):**
  - Branch: `careai-v2-pre-restorative-ui` | Tag: `careai-v2-oldui` (obj `63b1931d680cc63ee528d05003bab33e845cd432`) | Tag `careai-v2-p9` (obj `9f57b0ee777e5ddae5a6d5a9fe723b2ca26d2886`)
  - Target Commit SHA: `04efe2a252831d438a9df56cf14d9ff5dac3e7b7`
  - Commit Summary: `feat(careai-v2): merge phase 9 production-ready release into master`
- **Pre-Encore Editorial UI Checkpoint:**
  - Branch: `careai-v2-pre-editorial-ui` | Tag: `careai-v2-pre-editorial`
  - Target Commit SHA: `d6391998111de47cc5ee7671dacc598334c928e6`
  - Commit Summary: `feat(ui): transform CareAI 2.0 to Restorative Intelligence design system`

## Persistent Recovery Trigger: `oldui`

Whenever the user types **exactly** `oldui` (case-insensitive, trimmed of whitespace), treat it as an explicit request to restore the **pre-Restorative Intelligence UI** (`careai-v2-oldui` / `04efe2a252831d438a9df56cf14d9ff5dac3e7b7`) safely without destroying databases, user accounts, chat histories, `.env`, or unrelated backend changes:

1. Verify `refs/heads/careai-v2-pre-restorative-ui` and `refs/tags/careai-v2-oldui^{}` via `git ls-remote origin` match `04efe2a252831d438a9df56cf14d9ff5dac3e7b7`.
2. Inspect current branch/HEAD/uncommitted state (`git status`, `git branch --show-current`).
3. Preserve all current work in a new timestamped backup branch before restoring UI files.
4. Fetch `careai-v2-pre-restorative-ui` and `careai-v2-oldui` from `origin`.
5. Verify commit integrity (`git rev-parse careai-v2-oldui^{}` equals `04efe2a252831d438a9df56cf14d9ff5dac3e7b7`) and inspect UI differences (`templates/`, `static/`, `app.py` landing route).
6. Summarize differences and **stop to obtain explicit user confirmation** before restoring UI files (`git checkout careai-v2-oldui -- templates/ static/` or checking out a working branch from `careai-v2-oldui`).
7. Run safe read-only verification checks (`pytest tests/test_phase8_ui_redesign.py` and `/health`).

## Persistent Recovery Trigger: `beforefinalupgrade`

Whenever the user types **exactly** `beforefinalupgrade` (case-insensitive, trimmed of whitespace), treat it as an explicit request to recover the **pre-Final Advanced Upgrade checkpoint** (`careai-v2-pre-final-upgrade-tag` / `bd9c29cf5205c02df419c7441413bd499d1557c9`) using the exact same non-destructive 7-step recovery protocol:

1. Verify `refs/heads/careai-v2-pre-final-upgrade` and `refs/tags/careai-v2-pre-final-upgrade-tag^{}` via `git ls-remote origin` match `bd9c29cf5205c02df419c7441413bd499d1557c9` (never substitute `master`).
2. Inspect current branch/HEAD/uncommitted state.
3. Preserve all current work in a new timestamped backup branch before switching files.
4. Fetch `careai-v2-pre-final-upgrade` and `careai-v2-pre-final-upgrade-tag` from `origin`.
5. Verify commit integrity and inspect backward compatibility of any newer DB schema changes.
6. Summarize differences and **stop to obtain explicit user confirmation** before switching active files.
7. Checkout a working branch from `careai-v2-pre-final-upgrade-tag` and run safe read-only verification checks.

## Persistent Recovery Trigger: `phase8`

Whenever the user types **exactly** `phase8` (case-insensitive, trimmed of whitespace), treat it as an explicit request to recover the **CareAI 2.0 Phase 8 verified UI/UX redesign checkpoint** (`careai-v2-p8` / `aed6fb5c1a83af16936f4330edaff4df937546e2`) using the exact same non-destructive 7-step recovery protocol:

1. Verify `refs/heads/careai-v2-phase-8` and `refs/tags/careai-v2-p8^{}` via `git ls-remote origin` match `aed6fb5c1a83af16936f4330edaff4df937546e2` (never substitute `master`).
2. Inspect current branch/HEAD/uncommitted state.
3. Preserve all current CareAI 2.0 work in a new timestamped backup branch before switching files.
4. Fetch `careai-v2-phase-8` and `careai-v2-p8` from `origin`.
5. Verify commit integrity and inspect backward compatibility of any newer DB schema changes against Phase 8 models.
6. Summarize differences and **stop to obtain explicit user confirmation** before switching active files.
7. Checkout a working branch from `careai-v2-p8` and run safe read-only verification checks.

## Persistent Recovery Trigger: `phase7`

Whenever the user types **exactly** `phase7` (case-insensitive, trimmed of whitespace), treat it as an explicit request to recover the **CareAI 2.0 Phase 7 verified pre-redesign checkpoint** (`careai-v2-p7` / `c8dd064168b8764d5ebb3950c27dc91701dc2a3f`) using the exact same non-destructive 7-step recovery protocol:

1. Verify `refs/heads/careai-v2-phase-7` and `refs/tags/careai-v2-p7^{}` via `git ls-remote origin` match `c8dd064168b8764d5ebb3950c27dc91701dc2a3f` (never substitute `master`).
2. Inspect current branch/HEAD/uncommitted state.
3. Preserve all current CareAI 2.0 work in a new timestamped backup branch before switching files.
4. Fetch `careai-v2-phase-7` and `careai-v2-p7` from `origin`.
5. Verify commit integrity and inspect backward compatibility of any newer DB schema changes against Phase 7 models.
6. Summarize differences and **stop to obtain explicit user confirmation** before switching active files.
7. Checkout a working branch from `careai-v2-p7` and run safe read-only verification checks.

## Persistent Recovery Trigger: `phase6`

Whenever the user types **exactly** `phase6` (case-insensitive, trimmed of whitespace), treat it as an explicit request to recover the **CareAI 2.0 Phase 6 verified checkpoint** (`careai-v2-p6` / `0e51fdb3ed53e0094e4ce8f1cf52c6d372efeca9`) using the exact same non-destructive 7-step recovery protocol:

1. Verify `refs/heads/careai-v2-phase-6` and `refs/tags/careai-v2-p6^{}` via `git ls-remote origin` match `0e51fdb3ed53e0094e4ce8f1cf52c6d372efeca9` (never substitute `master`).
2. Inspect current branch/HEAD/uncommitted state.
3. Preserve all current CareAI 2.0 work in a new timestamped backup branch before switching files.
4. Fetch `careai-v2-phase-6` and `careai-v2-p6` from `origin`.
5. Verify commit integrity and inspect backward compatibility of any newer DB schema changes against Phase 6 models.
6. Summarize differences and **stop to obtain explicit user confirmation** before switching active files.
7. Checkout a working branch from `careai-v2-p6` and run safe read-only verification checks.

## Persistent Recovery Trigger: `phase5`

Whenever the user types **exactly** `phase5` (case-insensitive, trimmed of whitespace), treat it as an explicit request to recover the **CareAI 2.0 Phase 5 verified checkpoint** (`careai-v2-p5` / `5318389fe42d88e78c3888c62aaf182b45230868`) using the exact same non-destructive 7-step recovery protocol:

1. Verify `refs/heads/careai-v2-phase-5` and `refs/tags/careai-v2-p5^{}` via `git ls-remote origin` match `5318389fe42d88e78c3888c62aaf182b45230868` (never substitute `master`).
2. Inspect current branch/HEAD/uncommitted state.
3. Preserve all current CareAI 2.0 work in a new timestamped backup branch before switching files.
4. Fetch `careai-v2-phase-5` and `careai-v2-p5` from `origin`.
5. Verify commit integrity and inspect backward compatibility of any newer DB schema changes against Phase 5 models.
6. Summarize differences and **stop to obtain explicit user confirmation** before switching active files.
7. Checkout a working branch from `careai-v2-p5` and run safe read-only verification checks.

## Persistent Recovery Trigger: `phase4`

Whenever the user types **exactly** `phase4` (case-insensitive, trimmed of whitespace), treat it as an explicit request to recover the **CareAI 2.0 Phase 4 verified checkpoint** (`careai-v2-p4` / `46a64c15b44f26fd83b2524ac1ff576c449c50cb`) using the exact same non-destructive 7-step recovery protocol:

1. Verify `refs/heads/careai-v2-phase-4` and `refs/tags/careai-v2-p4^{}` via `git ls-remote origin` match `46a64c15b44f26fd83b2524ac1ff576c449c50cb` (never substitute `master`).
2. Inspect current branch/HEAD/uncommitted state.
3. Preserve all current CareAI 2.0 work in a new timestamped backup branch before switching files.
4. Fetch `careai-v2-phase-4` and `careai-v2-p4` from `origin`.
5. Verify commit integrity and inspect backward compatibility of any newer DB schema changes against Phase 4 models.
6. Summarize differences and **stop to obtain explicit user confirmation** before switching active files.
7. Checkout a working branch from `careai-v2-p4` and run safe read-only verification checks.

## Persistent Recovery Trigger: `phase3`

Whenever the user types **exactly** `phase3` (case-insensitive, trimmed of whitespace), treat it as an explicit request to recover the **CareAI 2.0 Phase 3 verified checkpoint** (`careai-v2-p3` / `03177ed6ec7ec6deb39d6c3dfb4e250c9180a7ab`) using the exact same non-destructive 7-step recovery protocol:

1. Verify `refs/heads/careai-v2-phase-3` and `refs/tags/careai-v2-p3^{}` via `git ls-remote origin` match `03177ed6ec7ec6deb39d6c3dfb4e250c9180a7ab` (never substitute `master`).
2. Inspect current branch/HEAD/uncommitted state.
3. Preserve all current CareAI 2.0 work in a new timestamped backup branch before switching files.
4. Fetch `careai-v2-phase-3` and `careai-v2-p3` from `origin`.
5. Verify commit integrity and inspect backward compatibility of any newer DB schema changes against Phase 3 models.
6. Summarize differences and **stop to obtain explicit user confirmation** before switching active files.
7. Checkout a working branch from `careai-v2-p3` and run safe read-only verification checks.

## Persistent Recovery Trigger: `phase2`

Whenever the user types **exactly** `phase2` (case-insensitive, trimmed of whitespace), treat it as an explicit request to recover the **CareAI 2.0 Phase 2 verified checkpoint** (`careai-v2-p2`) using the exact same non-destructive 7-step recovery protocol:

1. Verify `refs/heads/careai-v2-phase-2` and `refs/tags/careai-v2-p2^{}` via `git ls-remote origin` (never substitute `master`).
2. Inspect current branch/HEAD/uncommitted state.
3. Preserve all current CareAI 2.0 work in a new timestamped backup branch before switching files.
4. Fetch `careai-v2-phase-2` and `careai-v2-p2` from `origin`.
5. Verify commit integrity and inspect backward compatibility of any newer DB schema changes against Phase 2 models.
6. Summarize differences and **stop to obtain explicit user confirmation** before switching active files.
7. Checkout a working branch from `careai-v2-p2` and run safe read-only verification checks.

## Persistent Recovery Trigger: `phase1`

Whenever the user types **exactly** `phase1` (case-insensitive, trimmed of whitespace), treat it as an explicit request to recover the **CareAI 2.0 Phase 1 verified checkpoint** (`careai-v2-p1` / `960adb62e8e9033c0965519bf1e0d9c013a1fc83`) using the exact same non-destructive 7-step recovery protocol:

1. Verify `refs/heads/careai-v2-phase-1` and `refs/tags/careai-v2-p1^{}` via `git ls-remote origin` match `960adb62e8e9033c0965519bf1e0d9c013a1fc83` (never substitute `master`).
2. Inspect current branch/HEAD/uncommitted state.
3. Preserve all current CareAI 2.0 work in a new timestamped backup branch before switching files.
4. Fetch `careai-v2-phase-1` and `careai-v2-p1` from `origin`.
5. Verify commit integrity and inspect backward compatibility of any newer DB schema changes against Phase 1 models.
6. Summarize differences and **stop to obtain explicit user confirmation** before switching active files.
7. Checkout a working branch from `careai-v2-p1` and run safe read-only verification checks.

## Persistent Recovery Trigger: `phase0`

Whenever the user types **exactly** `phase0` (case-insensitive, trimmed of whitespace), treat it as an explicit request to recover the **CareAI 2.0 Phase 0 verified checkpoint** (`careai-v2-p0` / `2e480f440ffc9328dbc0377931367aaae2028031`) using the exact same non-destructive 7-step recovery protocol below:

1. Verify `refs/heads/careai-v2-phase-0` and `refs/tags/careai-v2-p0^{}` via `git ls-remote origin` match `2e480f440ffc9328dbc0377931367aaae2028031` (never substitute `master`).
2. Inspect current branch/HEAD/uncommitted state.
3. Preserve all current CareAI 2.0 work in a new timestamped backup branch before switching files.
4. Fetch `careai-v2-phase-0` and `careai-v2-p0` from `origin`.
5. Verify commit integrity and inspect backward compatibility of any newer DB schema changes against Phase 0 models.
6. Summarize differences and **stop to obtain explicit user confirmation** before switching active files.
7. Checkout a working branch from `careai-v2-p0` and run safe read-only verification checks.

### Mandatory Safe Recovery Procedure (Execute in Order)

When the user types `old`:

1. **Identify the Original Checkpoint**
   - Verify the remote references for `refs/heads/careai-original-working-version` and `refs/tags/careai-v1-stable^{}` using `git ls-remote origin` (do NOT assume local refs are unaltered).
   - Confirm the resolved commit SHA matches `43937effe321afc13fb00bdcadb0a2714a7b38a7`.
   - **NEVER** fetch or substitute `master` / `origin/master` in place of the checkpoint.

2. **Inspect Current Working State**
   - Run `git status`, `git branch --show-current`, and `git rev-parse HEAD`.
   - Detect any uncommitted changes (staged, unstaged, and untracked files).

3. **Preserve All Current CareAI 2.0 Work Safely**
   - Before switching branches or modifying any files, preserve the current state in a new timestamped backup branch (e.g., `backup-careai2-YYYYMMDD-HHMMSS`) or safe non-destructive backup/stash commit after informing the user.
   - Never discard, overwrite, or delete existing recovery branches or tags.

4. **Retrieve the Original Working Version from GitHub**
   - Fetch the exact recovery branch and tag from GitHub:
     `git fetch origin careai-original-working-version refs/tags/careai-v1-stable:refs/tags/careai-v1-stable`
   - Do **not** pull `master`.

5. **Verify Commit Integrity & Check Database Backward Compatibility**
   - Verify `git rev-parse careai-v1-stable^{}` equals `43937effe321afc13fb00bdcadb0a2714a7b38a7`.
   - If CareAI 2.0 introduced database schema changes, inspect current migrations/tables against the v1 models (`models/*.py`, `services/db_migration.py`) and warn the user of any incompatibility BEFORE restoring.

6. **Explain Changes & Request Explicit Confirmation**
   - Summarize clearly: current branch/commit, backup branch/location created, exact files that differ between the current state and `43937effe321afc13fb00bdcadb0a2714a7b38a7`, and any database compatibility notes.
   - **STOP and ask for explicit user confirmation** before checking out or replacing the active working tree.

7. **Safe Verification After Recovery**
   - After user approval and safe checkout (e.g., checking out a new working branch from `careai-v1-stable` so the tag/branch remain untouched), verify:
     - `git rev-parse HEAD` matches `43937effe321afc13fb00bdcadb0a2714a7b38a7`
     - Environment separation remains intact (local Ollama/Llama 3.2/SQLite vs. production Render Groq/PostgreSQL)
     - Non-destructive configuration and read-only smoke checks pass (e.g., Flask app factory import, `/health` check)

### Absolute Prohibitions

- **NEVER** retrieve or substitute the latest `master` branch for `careai-original-working-version` / `careai-v1-stable`.
- **NEVER** run destructive Git commands: `git reset --hard`, `git clean -fd`, `git push --force`, or `git branch -D` on recovery checkpoints.
- **NEVER** delete, overwrite, or reset any database (`instance/mhapp.db`, PostgreSQL), user account, journal entry, conversation history, `.env`, or secret configuration.
- **NEVER** automatically deploy or trigger a Render redeployment without explicit user approval.
- Keep CareAI strictly positioned as a **non-diagnostic wellbeing support application**. AI-generated observations must never be framed as clinical diagnoses.
