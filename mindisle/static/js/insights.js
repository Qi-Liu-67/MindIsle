(function () {
  const holder = document.getElementById('trend-data');
  const mount = document.getElementById('trend-chart');
  if (!holder || !mount) return;

  let trend;
  try {
    trend = JSON.parse(holder.textContent);
  } catch (error) {
    return;
  }
  if (!trend || !trend.has_data) return;

  const points = trend.points || [];
  const threshold = trend.threshold_pct;
  const NS = 'http://www.w3.org/2000/svg';
  const H = 240;
  const PAD = { top: 20, right: 24, bottom: 38, left: 40 };

  function el(name, attrs, text) {
    const node = document.createElementNS(NS, name);
    Object.keys(attrs || {}).forEach((key) => node.setAttribute(key, attrs[key]));
    if (text != null) node.textContent = text;
    return node;
  }

  const clamp = (v) => Math.max(0, Math.min(100, v));

  function draw() {
    const width = Math.max(300, Math.round(mount.clientWidth || 720));
    const plotW = width - PAD.left - PAD.right;
    const plotH = H - PAD.top - PAD.bottom;
    const n = points.length;

    const xAt = (i) => (n <= 1 ? PAD.left + plotW / 2 : PAD.left + (plotW * i) / (n - 1));
    const yAt = (v) => PAD.top + plotH - (plotH * clamp(v)) / 100;

    while (mount.firstChild) mount.removeChild(mount.firstChild);

    // viewBox 宽度等于实测像素宽度，保证用户坐标与 CSS 像素 1:1，tooltip 定位才准确
    const svg = el('svg', {
      viewBox: '0 0 ' + width + ' ' + H,
      width: width,
      height: H,
      class: 'trend-svg',
      role: 'img',
      'aria-label': '近 ' + trend.days + ' 天每一条记录的抑郁倾向值曲线',
    });

    // 横向网格与刻度
    [0, 50, 100].forEach((v) => {
      const y = yAt(v);
      svg.appendChild(el('line', { x1: PAD.left, y1: y, x2: width - PAD.right, y2: y, class: 'trend-grid' }));
      svg.appendChild(el('text', { x: PAD.left - 8, y: y + 4, class: 'trend-axis-y' }, v + '%'));
    });

    // 阈值参考线
    const ty = yAt(threshold);
    svg.appendChild(el('line', { x1: PAD.left, y1: ty, x2: width - PAD.right, y2: ty, class: 'trend-threshold' }));
    svg.appendChild(el('text', { x: width - PAD.right, y: ty - 7, class: 'trend-threshold-label' }, '阈值 ' + threshold + '%'));

    // 折线：一条记录一个点，按记录顺序连续连线
    let path = '';
    let pen = false;
    points.forEach((p, i) => {
      if (p.pct == null) {
        pen = false;
        return;
      }
      path += (pen ? ' L ' : ' M ') + xAt(i).toFixed(1) + ' ' + yAt(p.pct).toFixed(1);
      pen = true;
    });
    svg.appendChild(el('path', { d: path, class: 'trend-line', fill: 'none' }));

    // x 轴标签：首末必显，其余按密度抽样
    const step = n <= 10 ? 1 : n <= 31 ? 3 : Math.ceil(n / 8);
    points.forEach((p, i) => {
      const isEdge = i === 0 || i === n - 1;
      if (!isEdge && !p.is_latest && i % step !== 0) return;
      svg.appendChild(el('text', { x: xAt(i), y: H - PAD.bottom + 20, class: 'trend-axis-x' }, p.label));
    });

    // 悬浮提示
    const tip = document.createElement('div');
    tip.className = 'trend-tip';
    mount.appendChild(tip);

    const cursor = el('line', { x1: 0, y1: PAD.top, x2: 0, y2: PAD.top + plotH, class: 'trend-cursor' });
    cursor.style.opacity = '0';
    svg.appendChild(cursor);

    const colW = n <= 1 ? plotW : plotW / (n - 1);

    points.forEach((p, i) => {
      const x = xAt(i);
      if (p.pct == null) return;

      const y = yAt(p.pct);
      svg.appendChild(
        el('circle', {
          cx: x,
          cy: y,
          r: p.is_latest ? 5 : 3.5,
          class: 'trend-dot' + (p.pct >= threshold ? ' is-high' : '') + (p.is_latest ? ' is-latest' : ''),
        })
      );

      // 用整列做命中区域，30/90 天时也容易悬停
      const hit = el('rect', {
        x: Math.max(PAD.left, x - colW / 2),
        y: PAD.top,
        width: Math.max(6, colW),
        height: plotH,
        class: 'trend-hit',
        tabindex: '0',
        'aria-label': '第 ' + p.index + ' 条（' + p.day + '）倾向值 ' + p.pct + '%',
      });
      const show = () => {
        tip.textContent = '';
        const title = document.createElement('strong');
        title.textContent = '第 ' + p.index + ' 条记录' + (p.is_latest ? ' · 最新' : '');
        const value = document.createElement('span');
        value.textContent = '倾向值 ' + p.pct + '%' + (p.pct >= threshold ? ' · 高于阈值' : '');
        const dayText = document.createElement('span');
        dayText.textContent = p.day;
        tip.appendChild(title);
        tip.appendChild(value);
        tip.appendChild(dayText);

        const tipW = 118;
        tip.style.left = Math.min(Math.max(x - tipW / 2, 2), Math.max(2, width - tipW - 2)) + 'px';
        tip.style.top = Math.max(0, y - 66) + 'px';
        tip.classList.add('is-visible');
        cursor.setAttribute('x1', x);
        cursor.setAttribute('x2', x);
        cursor.style.opacity = '1';
      };
      const hide = () => {
        tip.classList.remove('is-visible');
        cursor.style.opacity = '0';
      };
      hit.addEventListener('mouseenter', show);
      hit.addEventListener('mouseleave', hide);
      hit.addEventListener('focus', show);
      hit.addEventListener('blur', hide);
      svg.appendChild(hit);
    });

    mount.appendChild(svg);
  }

  draw();

  let timer = null;
  window.addEventListener('resize', () => {
    window.clearTimeout(timer);
    timer = window.setTimeout(draw, 120);
  });
})();

// 情绪分布饼图：一类感受一个扇区，颜色沿用全局 mood 配色
(function () {
  const holder = document.getElementById('mood-data');
  const mount = document.getElementById('mood-pie');
  if (!holder || !mount) return;

  let items;
  try {
    items = JSON.parse(holder.textContent);
  } catch (error) {
    return;
  }
  if (!items || !items.length) return;

  const NS = 'http://www.w3.org/2000/svg';
  const SIZE = 148;
  const C = SIZE / 2;
  const R = 66;
  const total = items.reduce((sum, item) => sum + item.count, 0) || 1;

  function el(name, attrs, text) {
    const node = document.createElementNS(NS, name);
    Object.keys(attrs || {}).forEach((key) => node.setAttribute(key, attrs[key]));
    if (text != null) node.textContent = text;
    return node;
  }

  const svg = el('svg', {
    viewBox: '0 0 ' + SIZE + ' ' + SIZE,
    class: 'pie-svg',
    role: 'img',
    'aria-label': '情绪分布饼图，共 ' + total + ' 条带标签记录',
  });

  const slices = [];
  let angle = -Math.PI / 2;

  if (items.length === 1) {
    const only = items[0];
    const circle = el('circle', { cx: C, cy: C, r: R, class: 'pie-slice', 'data-mood': only.label });
    circle.appendChild(el('title', {}, only.display + ' ' + only.count + ' 次 · ' + only.pct + '%'));
    svg.appendChild(circle);
    slices.push({ node: circle, item: only });
  } else {
    items.forEach((item) => {
      const sweep = (item.count / total) * Math.PI * 2;
      const start = angle;
      const end = angle + sweep;
      const x1 = C + R * Math.cos(start);
      const y1 = C + R * Math.sin(start);
      const x2 = C + R * Math.cos(end);
      const y2 = C + R * Math.sin(end);
      const large = sweep > Math.PI ? 1 : 0;
      const d =
        'M ' + C + ' ' + C +
        ' L ' + x1.toFixed(2) + ' ' + y1.toFixed(2) +
        ' A ' + R + ' ' + R + ' 0 ' + large + ' 1 ' + x2.toFixed(2) + ' ' + y2.toFixed(2) + ' Z';
      const slice = el('path', { d: d, class: 'pie-slice', 'data-mood': item.label });
      slice.appendChild(el('title', {}, item.display + ' ' + item.count + ' 次 · ' + item.pct + '%'));
      svg.appendChild(slice);
      slices.push({ node: slice, item: item });
      angle = end;
    });
  }

  const legend = document.createElement('ul');
  legend.className = 'pie-legend';

  slices.forEach((entry) => {
    const row = document.createElement('li');
    row.className = 'pie-legend-row';
    row.setAttribute('data-mood', entry.item.label);

    const dot = document.createElement('span');
    dot.className = 'pie-legend-dot';
    const name = document.createElement('span');
    name.className = 'pie-legend-name';
    name.textContent = entry.item.display;
    const value = document.createElement('span');
    value.className = 'pie-legend-value';
    value.textContent = entry.item.count + ' 次 · ' + entry.item.pct + '%';

    const focus = () => {
      slices.forEach((other) => other.node.classList.toggle('is-dim', other !== entry));
      row.classList.add('is-active');
    };
    const blur = () => {
      slices.forEach((other) => other.node.classList.remove('is-dim'));
      row.classList.remove('is-active');
    };
    row.addEventListener('mouseenter', focus);
    row.addEventListener('mouseleave', blur);
    entry.node.addEventListener('mouseenter', focus);
    entry.node.addEventListener('mouseleave', blur);

    row.appendChild(dot);
    row.appendChild(name);
    row.appendChild(value);
    legend.appendChild(row);
  });

  mount.appendChild(svg);
  mount.appendChild(legend);
})();
