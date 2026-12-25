(function () {
  MI.$$('[data-export]').forEach((button) => {
    button.addEventListener('click', () => {
      const include = document.getElementById('include-text').checked ? '1' : '0';
      window.location.href = '/api/entries/export?format=' + button.dataset.export + '&include_text=' + include;
    });
  });

  MI.$$('[data-delete]').forEach((button) => {
    button.addEventListener('click', async () => {
      if (!window.confirm('删除这条记录？删除后无法恢复。')) return;
      try {
        await MI.api('/api/entries/' + button.dataset.delete, { method: 'DELETE' });
        const item = button.closest('.entry');
        if (item) item.remove();
        MI.toast('已删除');
      } catch (error) {
        MI.toast(error.message, 'error');
      }
    });
  });

  const toggle = document.getElementById('toggle-add');
  const form = document.getElementById('add-form');
  const dayInput = document.getElementById('add-day');

  if (toggle && form) {
    dayInput.value = new Date().toISOString().slice(0, 10);
    toggle.addEventListener('click', () => {
      form.hidden = !form.hidden;
      if (!form.hidden) document.getElementById('add-content').focus();
    });
  }

  if (form) {
    form.addEventListener('submit', async (event) => {
      event.preventDefault();
      const content = document.getElementById('add-content').value.trim();
      const mood = document.getElementById('add-mood').value;
      if (!content) {
        MI.toast('先写点内容', 'error');
        return;
      }
      try {
        await MI.api('/api/entries', {
          method: 'POST',
          body: {
            content: content,
            day: dayInput.value,
            mood_label: mood || null,
            mood_source: mood ? 'manual' : 'none',
            source: 'manual'
          }
        });
        MI.toast('已补记');
        window.location.reload();
      } catch (error) {
        MI.toast(error.message, 'error');
      }
    });
  }
})();
