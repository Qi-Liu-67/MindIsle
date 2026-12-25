(function () {
  const sync = document.getElementById('sync-runs');
  if (sync) {
    sync.addEventListener('click', async () => {
      MI.setBusy(sync, true, '扫描中…');
      try {
        const data = await MI.api('/lab/api/runs/sync', { method: 'POST' });
        MI.toast(data.message || '已同步');
        window.setTimeout(() => window.location.reload(), 600);
      } catch (error) {
        MI.toast(error.message, 'error');
      } finally {
        MI.setBusy(sync, false);
      }
    });
  }

  const tryout = document.getElementById('tryout-run');
  if (tryout) {
    const textarea = document.getElementById('tryout-text');
    const panel = document.getElementById('tryout-result');
    const params = new URLSearchParams(window.location.search);
    const model = params.get('model') === 'linsvm' ? 'linsvm' : 'logreg';

    function termChip(term, value, positive) {
      const el = document.createElement('span');
      el.className = 'term-chip' + (positive ? ' is-pos' : ' is-neg');
      const name = document.createElement('strong');
      name.textContent = term;
      const score = document.createElement('span');
      score.textContent = (value > 0 ? '+' : '') + Number(value).toFixed(3);
      el.appendChild(name);
      el.appendChild(score);
      return el;
    }

    function block(title, items, positive) {
      const wrap = document.createElement('div');
      wrap.className = 'tryout-block';
      const label = document.createElement('p');
      label.className = 'field-label';
      label.textContent = title;
      wrap.appendChild(label);
      const row = document.createElement('div');
      row.className = 'chips';
      if (!items.length) {
        const empty = document.createElement('span');
        empty.className = 'hint';
        empty.textContent = '没有明显贡献词';
        row.appendChild(empty);
      } else {
        items.slice(0, 8).forEach((item) => {
          row.appendChild(termChip(item.term, item.contribution, positive));
        });
      }
      wrap.appendChild(row);
      return wrap;
    }

    tryout.addEventListener('click', async () => {
      const text = textarea.value.trim();
      if (!text) {
        MI.toast('先粘贴一段文本', 'error');
        textarea.focus();
        return;
      }
      MI.setBusy(tryout, true, '试算中…');
      try {
        const data = await MI.api('/lab/api/predict', { method: 'POST', body: { text, model } });
        const res = data.result;
        panel.hidden = false;
        panel.textContent = '';

        const head = document.createElement('div');
        head.className = 'tryout-head';
        const verdict = document.createElement('p');
        verdict.className = 'tryout-verdict' + (res.label ? ' is-positive' : ' is-negative');
        verdict.textContent = res.label_display;
        const meta = document.createElement('p');
        meta.className = 'hint';
        meta.textContent = '分数 ' + res.score + ' · 阈值 ' + res.threshold + ' · 模型 ' + res.model.name + ' ' + res.model.version;
        head.appendChild(verdict);
        head.appendChild(meta);
        panel.appendChild(head);

        panel.appendChild(block('支持正类的词', res.contributions.support_positive, true));
        panel.appendChild(block('支持负类的词', res.contributions.support_negative, false));

        const note = document.createElement('p');
        note.className = 'notice-inline';
        note.textContent = res.note;
        panel.appendChild(note);
      } catch (error) {
        MI.toast(error.message, 'error');
      } finally {
        MI.setBusy(tryout, false);
      }
    });
  }

  MI.$$('[data-save]').forEach((button) => {
    button.addEventListener('click', async () => {
      const card = button.closest('.case');
      const note = card.querySelector('.case-note').value;
      const status = card.querySelector('.case-state').value;
      MI.setBusy(button, true, '保存中…');
      try {
        const data = await MI.api('/lab/api/cases/' + button.dataset.save, {
          method: 'POST',
          body: { note, status }
        });
        MI.toast(data.message || '已保存');
        const badge = card.querySelector('.case-status');
        badge.textContent = status === 'pending' ? '待复核' : '已复核';
        badge.classList.toggle('is-done', status !== 'pending');
        const who = card.querySelector('.case-reviewer');
        if (who && data.case && data.case.reviewer) {
          who.textContent = '复核人 ' + data.case.reviewer + ' · ' + String(data.case.reviewed_at || '').slice(0, 16).replace('T', ' ');
          who.classList.remove('is-empty');
        }
      } catch (error) {
        MI.toast(error.message, 'error');
      } finally {
        MI.setBusy(button, false);
      }
    });
  });
})();
