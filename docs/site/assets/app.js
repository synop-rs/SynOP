(function () {
  const root = document.documentElement;
  const saved = localStorage.getItem("synop-docs-theme");
  if (saved) root.setAttribute("data-theme", saved);

  const themeBtn = document.getElementById("theme-toggle");
  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const next = root.getAttribute("data-theme") === "light" ? "dark" : "light";
      root.setAttribute("data-theme", next);
      localStorage.setItem("synop-docs-theme", next);
    });
  }

  const menuBtn = document.getElementById("menu-toggle");
  const sidebar = document.getElementById("sidebar");
  const backdrop = document.getElementById("sidebar-backdrop");
  const drawerClose = document.getElementById("drawer-close");

  function setDrawer(open) {
    if (!sidebar) return;
    sidebar.classList.toggle("open", open);
    backdrop?.classList.toggle("open", open);
    document.body.classList.toggle("drawer-open", open);
    menuBtn?.setAttribute("aria-expanded", open ? "true" : "false");
  }

  menuBtn?.addEventListener("click", () => setDrawer(!sidebar?.classList.contains("open")));
  backdrop?.addEventListener("click", () => setDrawer(false));
  drawerClose?.addEventListener("click", () => setDrawer(false));
  sidebar?.querySelectorAll("a").forEach((a) => {
    a.addEventListener("click", () => setDrawer(false));
  });

  // Auto-collapse mobile On-This-Page TOC when tapping a section link
  const mobileToc = document.querySelector(".mobile-toc");
  mobileToc?.querySelectorAll("a").forEach((a) => {
    a.addEventListener("click", () => {
      mobileToc.removeAttribute("open");
    });
  });

  // Back-to-top floating pill
  const btt = document.getElementById("back-to-top");
  if (btt) {
    const toggleBtt = () => btt.classList.toggle("visible", window.scrollY > 420);
    window.addEventListener("scroll", toggleBtt, { passive: true });
    toggleBtt();
    btt.addEventListener("click", () => window.scrollTo({ top: 0, behavior: "smooth" }));
  }

  // Seamless cross-page language switcher (preserves current guide/page path!)
  const langSel = document.getElementById("lang-switcher");
  if (langSel) {
    langSel.addEventListener("change", () => {
      const targetLang = langSel.value;
      const rootPrefix = document.body.getAttribute("data-root") || "";
      const pagePath = document.body.getAttribute("data-page") || "index.html";
      localStorage.setItem("synop-docs-lang", targetLang);
      const dest = targetLang === "en"
        ? rootPrefix + pagePath
        : rootPrefix + targetLang + "/" + pagePath;
      window.location.href = dest;
    });
  }

  // Copy buttons
  const copiedText = document.body.getAttribute("data-copied") || "Copied";
  document.querySelectorAll("[data-copy]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const code = btn.closest(".code-block")?.querySelector("code")?.textContent || "";
      navigator.clipboard?.writeText(code).then(() => {
        const old = btn.textContent;
        btn.textContent = copiedText;
        setTimeout(() => (btn.textContent = old), 1200);
      });
    });
  });

  // Copy inline command buttons (CLI & API Explorer)
  document.addEventListener("click", (e) => {
    const btn = e.target.closest?.("[data-copy-text]");
    if (!btn) return;
    const text = btn.getAttribute("data-copy-text") || "";
    navigator.clipboard?.writeText(text).then(() => {
      const old = btn.textContent;
      btn.textContent = copiedText;
      setTimeout(() => (btn.textContent = old), 1200);
    });
  });

  // Synchronized multi-language / multi-mode tabs (persists per tab-group)
  function activateTab(box, key) {
    const btns = box.querySelectorAll(".tab-btn");
    const panels = box.querySelectorAll(".tab-panel");
    const hasKey = Array.from(btns).some((b) => b.getAttribute("data-tab") === key);
    if (!hasKey) return;
    btns.forEach((x) => x.classList.toggle("active", x.getAttribute("data-tab") === key));
    panels.forEach((p) => p.classList.toggle("active", p.getAttribute("data-panel") === key));
  }

  document.querySelectorAll(".tabs-container").forEach((box) => {
    const grp = box.getAttribute("data-tab-group");
    if (grp) {
      const savedKey = localStorage.getItem("synop-docs-tab-" + grp);
      if (savedKey) activateTab(box, savedKey);
    }
    box.querySelectorAll(".tab-btn").forEach((b) => {
      b.addEventListener("click", () => {
        const key = b.getAttribute("data-tab");
        if (grp) {
          localStorage.setItem("synop-docs-tab-" + grp, key);
          document.querySelectorAll(`.tabs-container[data-tab-group="${grp}"]`).forEach((other) => {
            activateTab(other, key);
          });
        } else {
          activateTab(box, key);
        }
      });
    });
  });

  // Instant Ctrl/Cmd+K Search (per-locale search-index.json)
  const modal = document.getElementById("search-modal");
  const input = document.getElementById("search-input");
  const resultsEl = document.getElementById("search-results");
  const localeBase = document.body.getAttribute("data-base") || "";
  const emptyMsg = document.body.getAttribute("data-search-empty") || "Type to search...";
  const noHitsMsg = document.body.getAttribute("data-search-no-hits") || "No matches found.";
  let searchIndex = null;

  async function ensureIndex() {
    if (searchIndex) return searchIndex;
    try {
      const resp = await fetch(localeBase + "search-index.json");
      searchIndex = await resp.json();
    } catch {
      searchIndex = [];
    }
    return searchIndex;
  }

  function renderResults(q) {
    if (!resultsEl || !searchIndex) return;
    const terms = q.trim().toLowerCase().split(/\s+/).filter(Boolean);
    if (!terms.length) {
      resultsEl.innerHTML = `<div style="padding:0.9rem;color:var(--text-muted)">${emptyMsg}</div>`;
      return;
    }
    const hits = [];
    for (const item of searchIndex) {
      const hay = (item.title + " " + item.section + " " + item.excerpt).toLowerCase();
      if (terms.every((t) => hay.includes(t))) hits.push(item);
      if (hits.length >= 25) break;
    }
    if (!hits.length) {
      resultsEl.innerHTML = `<div style="padding:0.9rem;color:var(--text-muted)">${noHitsMsg}</div>`;
      return;
    }
    resultsEl.innerHTML = hits
      .map(
        (h) =>
          `<a class="search-item" href="${localeBase}${h.url}"><strong>${h.title}</strong> — ${h.section}<small>${h.excerpt.slice(0, 140)}...</small></a>`
      )
      .join("");
  }

  function openSearch() {
    if (!modal || !input) return;
    modal.classList.add("open");
    input.focus();
    ensureIndex().then(() => renderResults(input.value));
  }
  function closeSearch() {
    modal?.classList.remove("open");
  }

  document.getElementById("search-trigger")?.addEventListener("click", openSearch);
  document.getElementById("search-close")?.addEventListener("click", closeSearch);
  modal?.addEventListener("click", (e) => {
    if (e.target === modal) closeSearch();
  });
  input?.addEventListener("input", () => renderResults(input.value));
  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      openSearch();
    } else if (e.key === "Escape") {
      closeSearch();
      setDrawer(false);
    }
  });
})();
