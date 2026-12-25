(function () {
  const MI = {};

  MI.$ = (selector, root) => (root || document).querySelector(selector);
  MI.$$ = (selector, root) => Array.from((root || document).querySelectorAll(selector));

  MI.toast = (message, type) => {
    const el = document.getElementById('toast');
    if (!el) return;
    el.textContent = message;
    el.className = 'toast is-visible' + (type === 'error' ? ' is-error' : '');
    window.clearTimeout(MI._toastTimer);
    MI._toastTimer = window.setTimeout(() => {
      el.className = 'toast';
    }, 2800);
  };

  MI.api = async (url, options) => {
    const opts = Object.assign({ headers: { 'Content-Type': 'application/json' } }, options || {});
    if (opts.body && typeof opts.body !== 'string') {
      opts.body = JSON.stringify(opts.body);
    }
    const response = await fetch(url, opts);
    let data = null;
    try {
      data = await response.json();
    } catch (error) {
      data = null;
    }
    if (!response.ok) {
      throw new Error((data && data.message) || '请求失败，请稍后再试');
    }
    return data;
  };

  MI.setBusy = (button, busy, text) => {
    if (!button) return;
    if (busy) {
      button.dataset.label = button.textContent;
      button.textContent = text || '处理中…';
      button.disabled = true;
    } else {
      button.textContent = button.dataset.label || button.textContent;
      button.disabled = false;
    }
  };

  MI.moodName = {
    angry: '烦躁',
    fear: '担忧',
    happy: '愉快',
    neutral: '平淡',
    sad: '低落',
    surprise: '意外'
  };

  window.MI = MI;
})();
