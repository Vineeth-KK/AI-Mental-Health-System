/**
 * CareAI 2.0 – Theme, Sidebar & Chart Theme Manager
 * Stores only non-sensitive UI preferences in localStorage.
 */
(function () {
  const THEME_KEY = 'careai-theme'; // 'light' | 'dark' | 'system'
  const SIDEBAR_KEY = 'careai-sidebar-collapsed';

  function getSystemTheme() {
    return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches
      ? 'dark'
      : 'light';
  }

  function resolveTheme(pref) {
    if (pref === 'light' || pref === 'dark') return pref;
    return getSystemTheme();
  }

  function applyTheme(pref, persist = true) {
    const resolved = resolveTheme(pref);
    document.documentElement.setAttribute('data-bs-theme', resolved);
    document.documentElement.setAttribute('data-care-theme-pref', pref);
    if (persist) {
      try { localStorage.setItem(THEME_KEY, pref); } catch (_) {}
    }
    updateThemeUI(pref, resolved);
    updateAllChartsTheme();
    window.dispatchEvent(new CustomEvent('careai:themechange', { detail: { pref, resolved } }));
  }

  function updateThemeUI(pref, resolved) {
    document.querySelectorAll('[data-theme-toggle]').forEach((btn) => {
      const icon = btn.querySelector('i');
      const label = btn.querySelector('[data-theme-label]');
      if (icon) {
        icon.className = resolved === 'dark' ? 'bi bi-moon-stars-fill' : 'bi bi-sun-fill';
      }
      if (label) {
        label.textContent = resolved === 'dark' ? 'Dark' : 'Light';
      }
      btn.setAttribute('aria-label', `Switch theme (current: ${resolved})`);
    });
    document.querySelectorAll('[data-theme-option]').forEach((opt) => {
      const isMatch = opt.getAttribute('data-theme-option') === pref;
      opt.classList.toggle('active', isMatch);
      opt.setAttribute('aria-pressed', isMatch ? 'true' : 'false');
    });
  }

  function getChartColors() {
    const styles = getComputedStyle(document.documentElement);
    return {
      grid: styles.getPropertyValue('--chart-grid').trim() || 'rgba(15, 23, 42, 0.06)',
      tick: styles.getPropertyValue('--chart-tick').trim() || '#64748b',
      legend: styles.getPropertyValue('--chart-legend').trim() || '#334155',
      tooltipBg: styles.getPropertyValue('--chart-tooltip-bg').trim() || '#0f172a',
      tooltipText: styles.getPropertyValue('--chart-tooltip-text').trim() || '#f8fafc',
      primary: styles.getPropertyValue('--brand-primary').trim() || '#0d9488',
      warm: styles.getPropertyValue('--brand-warm').trim() || '#d97706',
    };
  }

  function updateAllChartsTheme() {
    if (typeof Chart === 'undefined' || !Chart.instances) return;
    const c = getChartColors();
    Object.values(Chart.instances).forEach((chart) => {
      if (!chart || !chart.options) return;
      if (chart.options.scales) {
        Object.values(chart.options.scales).forEach((scale) => {
          if (scale.grid) scale.grid.color = c.grid;
          if (scale.ticks) scale.ticks.color = c.tick;
        });
      }
      if (chart.options.plugins?.legend?.labels) {
        chart.options.plugins.legend.labels.color = c.legend;
      }
      if (chart.options.plugins?.tooltip) {
        chart.options.plugins.tooltip.backgroundColor = c.tooltipBg;
        chart.options.plugins.tooltip.titleColor = c.tooltipText;
        chart.options.plugins.tooltip.bodyColor = c.tooltipText;
      }
      chart.update('none');
    });
  }

  function initSidebar() {
    const sidebar = document.getElementById('careSidebar');
    const collapseBtn = document.getElementById('sidebarCollapseBtn');
    if (!sidebar) return;

    try {
      if (localStorage.getItem(SIDEBAR_KEY) === 'true') {
        sidebar.classList.add('is-collapsed');
      }
    } catch (_) {}

    collapseBtn?.addEventListener('click', () => {
      const collapsed = sidebar.classList.toggle('is-collapsed');
      try { localStorage.setItem(SIDEBAR_KEY, collapsed ? 'true' : 'false'); } catch (_) {}
      const icon = collapseBtn.querySelector('i');
      if (icon) {
        icon.className = collapsed ? 'bi bi-layout-sidebar-inset' : 'bi bi-layout-sidebar';
      }
    });
  }

  document.addEventListener('DOMContentLoaded', () => {
    let savedPref = 'system';
    try { savedPref = localStorage.getItem(THEME_KEY) || 'system'; } catch (_) {}
    applyTheme(savedPref, false);

    // Quick toggle cycles light <-> dark
    document.querySelectorAll('[data-theme-toggle]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const current = document.documentElement.getAttribute('data-bs-theme') || 'light';
        applyTheme(current === 'dark' ? 'light' : 'dark', true);
      });
    });

    // Explicit theme option buttons (light / dark / system)
    document.querySelectorAll('[data-theme-option]').forEach((opt) => {
      opt.addEventListener('click', () => {
        applyTheme(opt.getAttribute('data-theme-option'), true);
      });
    });

    if (window.matchMedia) {
      window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
        const pref = document.documentElement.getAttribute('data-care-theme-pref') || 'system';
        if (pref === 'system') applyTheme('system', false);
      });
    }

    initSidebar();
  });

  window.CareAITheme = {
    getChartColors,
    updateAllChartsTheme,
    applyTheme,
  };
})();
