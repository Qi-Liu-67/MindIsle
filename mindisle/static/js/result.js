(function () {
  const holder = document.getElementById('analysis-data');
  if (!holder) return;

  const blob = JSON.parse(holder.textContent);
  const text = blob.text || '';
  const result = blob.result || {};
  const analysisId = blob.analysis_id;
  const annotated = document.getElementById('annotated');

  const evidenceByStart = {};
  (result.labels || []).forEach((item) => {
    (item.spans || []).forEach((span) => {
      evidenceByStart[span.start] = (span.evidence || []).map((ev) => ({
        start: ev.start,
        end: ev.end,
        term: ev.term
      }));
    });
  });

  function renderSentence(span, chunk, offset, evidence) {
    const items = (evidence || []).slice().sort((a, b) => a.start - b.start);
    let cursor = 0;
    items.forEach((item) => {
      const start = item.start - offset;
      const end = item.end - offset;
      if (start < cursor || end > chunk.length || start < 0 || end <= start) return;
      if (start > cursor) {
        span.appendChild(document.createTextNode(chunk.slice(cursor, start)));
      }
      const mark = document.createElement('em');
      mark.className = 'ev';
      mark.textContent = chunk.slice(start, end);
      mark.title = '依据词';
      span.appendChild(mark);
      cursor = end;
    });
    if (cursor < chunk.length) {
      span.appendChild(document.createTextNode(chunk.slice(cursor)));
    }
  }

  const fragment = document.createDocumentFragment();
  let cursor = 0;
  (result.sentences || []).forEach((sentence) => {
    if (sentence.start > cursor) {
      fragment.appendChild(document.createTextNode(text.slice(cursor, sentence.start)));
    }
    const span = document.createElement('span');
    span.className = 'sent';
    span.dataset.start = String(sentence.start);
    if (sentence.accepted && sentence.label) {
      span.dataset.mood = sentence.label;
      span.title = '建议标签：' + sentence.display;
      renderSentence(span, text.slice(sentence.start, sentence.end), sentence.start, evidenceByStart[sentence.start]);
    } else {
      span.appendChild(document.createTextNode(text.slice(sentence.start, sentence.end)));
    }
    fragment.appendChild(span);
    cursor = sentence.end;
  });
  if (cursor < text.length) {
    fragment.appendChild(document.createTextNode(text.slice(cursor)));
  }
  annotated.appendChild(fragment);

  // 标签列表：点击定位原句
  const labelList = document.getElementById('label-list');
  (result.labels || []).forEach((item) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'label-chip';
    button.dataset.mood = item.label;

    const name = document.createElement('span');
    name.className = 'label-name';
    name.textContent = item.display;

    const count = document.createElement('span');
    count.className = 'label-count';
    count.textContent = item.spans.length + ' 句';

    button.appendChild(name);
    button.appendChild(count);

    const terms = [];
    (item.spans || []).forEach((span) => {
      (span.evidence || []).forEach((ev) => {
        if (ev.term && terms.indexOf(ev.term) === -1) terms.push(ev.term);
      });
    });
    if (terms.length) {
      const termRow = document.createElement('span');
      termRow.className = 'label-terms';
      terms.slice(0, 4).forEach((term) => {
        const chip = document.createElement('span');
        chip.className = 'term';
        chip.textContent = term;
        termRow.appendChild(chip);
      });
      button.appendChild(termRow);
    }

    button.addEventListener('click', () => {
      MI.$$('.sent').forEach((el) => el.classList.remove('is-active'));
      MI.$$('.label-chip').forEach((el) => el.classList.remove('is-on'));
      button.classList.add('is-on');
      const target = document.querySelector('.sent[data-mood="' + item.label + '"]');
      if (target) {
        target.classList.add('is-active');
        target.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }
    });

    labelList.appendChild(button);
  });

  // 保存：默认采用分数最高的建议标签，用户可改
  const picker = document.getElementById('mood-picker');
  const saveButton = document.getElementById('save-entry');
  let mood = '';
  let moodSource = 'none';

  function selectMood(label, source) {
    mood = label;
    moodSource = source;
    if (!picker) return;
    MI.$$('.mood-option', picker).forEach((option) => {
      option.classList.toggle('is-on', (option.dataset.mood || '') === label);
    });
  }

  if (picker) {
    MI.$$('.mood-option', picker).forEach((option) => {
      option.addEventListener('click', () => {
        selectMood(option.dataset.mood || '', option.dataset.mood ? 'manual' : 'none');
      });
    });
    const top = (result.labels || [])[0];
    if (top) selectMood(top.label, 'auto');
  }

  if (saveButton) {
    saveButton.addEventListener('click', async () => {
      const note = document.getElementById('note').value;
      MI.setBusy(saveButton, true, '保存中…');
      try {
        await MI.api('/api/entries', {
          method: 'POST',
          body: {
            content: text,
            mood_label: mood || null,
            mood_source: moodSource,
            note: note,
            analysis_id: analysisId,
            source: 'analysis'
          }
        });
        MI.toast('已保存到记录本');
        const card = document.getElementById('save-card');
        card.innerHTML = '<div class="card-head"><h3>保存为记录</h3></div>' +
          '<div class="empty">已保存。之后可以在记录本里查看或删除。</div>' +
          '<a class="btn btn-ghost btn-block" href="/journal">去记录本查看</a>';
      } catch (error) {
        MI.toast(error.message, 'error');
      } finally {
        MI.setBusy(saveButton, false);
      }
    });
  }
})();
