/* ═══════════════════════════════════════════════
   AgriSmart — Main JS
   Uses in-memory history instead of sessionStorage
   to avoid Edge Tracking Prevention issues.
   ═══════════════════════════════════════════════ */

// ─── In-memory history store ──────────────────
window._agriHistory = window._agriHistory || [];

function saveToHistory(type, data) {
  window._agriHistory.unshift({
    type,
    data,
    timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
  });
  if (window._agriHistory.length > 20) {
    window._agriHistory = window._agriHistory.slice(0, 20);
  }
  console.log('History saved. Total entries:', window._agriHistory.length);
}

function getHistory() {
  return window._agriHistory || [];
}

// ─── Utility: API call wrapper ────────────────
async function apiPost(endpoint, body, isFormData = false) {
  const options = {
    method: 'POST',
    body: isFormData ? body : JSON.stringify(body),
  };
  if (!isFormData) {
    options.headers = { 'Content-Type': 'application/json' };
  }
  const response = await fetch(endpoint, options);
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return await response.json();
}

// ─── Utility: show toast notification ────────
function showToast(message, type = 'success') {
  const toast = document.createElement('div');
  toast.style.cssText = `
    position: fixed; bottom: 24px; right: 24px;
    background: ${type === 'success' ? 'var(--green-800)' : '#7a2020'};
    color: #fff; padding: 14px 22px;
    border-radius: var(--radius-md);
    font-size: 14px; font-weight: 500;
    box-shadow: 0 8px 24px rgba(0,0,0,0.2);
    z-index: 9999; opacity: 0;
    transform: translateY(8px);
    transition: all 0.3s ease;
  `;
  toast.textContent = message;
  document.body.appendChild(toast);
  requestAnimationFrame(() => {
    toast.style.opacity = '1';
    toast.style.transform = 'translateY(0)';
  });
  setTimeout(() => {
    toast.style.opacity = '0';
    toast.style.transform = 'translateY(8px)';
    setTimeout(() => toast.remove(), 300);
  }, 3500);
}

// ─── Confidence bar renderer ──────────────────
function renderConfidenceBar(label, pct, container) {
  const row = document.createElement('div');
  row.className = 'confidence-row';
  row.innerHTML = `
    <span class="confidence-label">${label}</span>
    <div class="progress-bar" style="flex:1">
      <div class="progress-fill" style="width:0%"></div>
    </div>
    <span class="confidence-pct">${pct.toFixed(1)}%</span>
  `;
  container.appendChild(row);
  requestAnimationFrame(() => {
    row.querySelector('.progress-fill').style.width = pct + '%';
  });
}

// ─── Nav scroll effect ────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  const nav = document.querySelector('.nav');
  if (nav) {
    window.addEventListener('scroll', () => {
      nav.classList.toggle('scrolled', window.scrollY > 20);
    });
  }

  document.querySelectorAll('.nav-links a').forEach(link => {
    if (link.href === window.location.href) {
      link.classList.add('active');
    }
  });

  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach(entry => {
        if (entry.isIntersecting) {
          entry.target.classList.add('visible');
          observer.unobserve(entry.target);
        }
      });
    },
    { threshold: 0.1 }
  );
  document.querySelectorAll('.animate-in').forEach(el => observer.observe(el));
});