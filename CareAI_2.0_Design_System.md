# CareAI 2.0 – Design System Documentation (Phase 8)

## 1. Visual Direction: "Serene Clinical Clarity"
CareAI 2.0 uses a calm, high-craft SaaS & Health Analytics workbench aesthetic designed for psychological safety, clarity, and non-diagnostic transparency.

- **Light Mode (Default):** Warm alabaster canvas (`#F8FAFC`), crisp white elevated surfaces (`#FFFFFF`), subtle slate borders (`#E2E8F0`), and high-contrast slate typography (`#0F172A`).
- **Dark Mode:** Deep obsidian canvas (`#0B0E14`), elevated graphite surfaces (`#151B26`), subtle translucent borders (`rgba(255, 255, 255, 0.08)`), and crisp off-white typography (`#F8FAFC`).
- **Brand Primary:** Restorative Teal (`#0D9488` light / `#14B8A6` dark) for primary actions, active navigation, and brand accents.
- **Brand Secondary:** Warm Amber (`#D97706` light / `#F59E0B` dark) for gentle wellbeing highlights and non-urgent indicators.
- **Semantic Status Pairs:** Success (`#059669` / `#34D399`), Warning (`#D97706` / `#FBBF24`), High (`#EA580C` / `#FB923C`), Critical/Crisis (`#DC2626` / `#F87171`), Info (`#2563EB` / `#60A5FA`).

## 2. Typography & Spacing
- **Headings:** `'Plus Jakarta Sans', 'Inter', sans-serif` (weights 600–800, tracking `-0.025em`, `text-wrap: balance`).
- **Body & UI:** `'Inter', system-ui, sans-serif` (`16px` base, `1.55` line-height, `tabular-nums` on all numeric metrics, charts, and tables).
- **Radii:** `--radius-sm: 8px`, `--radius-md: 12px`, `--radius-lg: 16px`, `--radius-xl: 22px`, `--radius-full: 9999px`.

## 3. App Shell & Navigation (`templates/base.html`)
- **Desktop:** Collapsible left sidebar (`#careSidebar`, `264px` expanded / `76px` collapsed) with state persisted in `localStorage` (`careai-sidebar-collapsed`).
- **Mobile:** Bootstrap Offcanvas drawer (`#careMobileDrawer`) triggered from the sticky topbar (`#care-topbar`).
- **Navigation Groups:**
  - *Wellbeing:* Overview, AI Companion, Daily Check-in, Reflective Journal
  - *Insights & Growth:* Wellbeing Intelligence, Wellbeing Plans
  - *Account & Trust:* Privacy & Settings
  - *Authorized Portals (Role-Gated):* Counselor Portal, AI Evaluation

## 4. Reusable Components (`static/css/style.css`)
- **Surfaces:** `.care-card`, `.care-surface-subtle`, `.card-hover`
- **Buttons:** `.care-btn-primary`, `.care-btn-secondary`, `.care-icon-btn` (42px+ touch targets, visible `:focus-visible` ring)
- **Badges:** `.pill-badge`, `.badge-low`, `.badge-moderate`, `.badge-high`, `.badge-critical`
- **Safety & Crisis:** `.care-crisis-strip` (semantic left-border accent `#DC2626`)
- **Theme & Chart Manager (`static/js/theme.js`):** Zero-flash `<head>` theme initialization (`localStorage` key `careai-theme`: `light` | `dark` | `system`), live Chart.js grid/tick/legend updates on `careai:themechange`, and `prefers-reduced-motion` support.
