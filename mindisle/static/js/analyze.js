(function () {
  const editor = document.getElementById('editor');
  if (!editor) return;

  const counter = document.getElementById('counter');
  const submit = document.getElementById('submit');
  const hint = document.getElementById('hint');
  const limit = 500;
  const defaultHint = '建议 500 字以内；超长会提示分段，不会截断原文。';

  function update() {
    const length = editor.value.trim().length;
    const over = length > limit;
    counter.textContent = length + ' / ' + limit;
    counter.classList.toggle('is-over', over);
    submit.disabled = over || length === 0;
    hint.textContent = over ? '已超过 ' + limit + ' 字，建议分段分析；原文不会被截断。' : defaultHint;
    hint.classList.toggle('is-warn', over);
  }

  editor.addEventListener('input', update);
  update();

  MI.$$('#samples .chip').forEach((button) => {
    button.addEventListener('click', () => {
      editor.value = button.dataset.fill || '';
      editor.focus();
      update();
    });
  });

  async function run() {
    const text = editor.value.trim();
    if (!text) {
      editor.focus();
      MI.toast('先写一句也可以', 'error');
      return;
    }
    if (text.length > limit) {
      MI.toast('内容超过 ' + limit + ' 字，请分段后再分析', 'error');
      return;
    }
    MI.setBusy(submit, true, '正在分析…');
    try {
      const data = await MI.api('/api/analysis', { method: 'POST', body: { text } });
      if (!data.ok) {
        hint.textContent = data.message || '这段内容暂时无法分析';
        hint.classList.add('is-warn');
        MI.toast(data.message || '暂时无法分析', 'error');
        return;
      }
      window.location.href = data.redirect;
    } catch (error) {
      MI.toast(error.message, 'error');
    } finally {
      MI.setBusy(submit, false);
    }
  }

  submit.addEventListener('click', run);
  editor.addEventListener('keydown', (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
      event.preventDefault();
      run();
    }
  });
})();
