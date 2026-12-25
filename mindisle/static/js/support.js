(function () {
  const start = document.getElementById('breath-start');
  if (!start) return;

  const box = document.getElementById('breath');
  const circle = document.getElementById('breath-circle');
  const phase = document.getElementById('breath-phase');
  const roundLabel = document.getElementById('breath-round');
  const steps = [
    ['吸气', 4000, 'in'],
    ['屏息', 7000, 'hold'],
    ['呼气', 8000, 'out']
  ];
  let running = false;

  const wait = (ms) => new Promise((resolve) => window.setTimeout(resolve, ms));

  async function run() {
    if (running) return;
    running = true;
    start.disabled = true;
    box.hidden = false;

    for (let round = 1; round <= 4 && running; round += 1) {
      roundLabel.textContent = '第 ' + round + ' / 4 轮';
      for (const step of steps) {
        if (!running) break;
        const name = step[0];
        const duration = step[1];
        const mode = step[2];
        phase.textContent = name;
        circle.style.transitionDuration = duration + 'ms';
        circle.classList.remove('is-done');
        if (mode === 'in') {
          circle.classList.add('is-in');
        } else if (mode === 'hold') {
          circle.classList.add('is-in');
        } else {
          circle.classList.remove('is-in');
        }
        await wait(duration);
      }
    }

    running = false;
    start.disabled = false;
    start.textContent = '再来一轮';
    box.hidden = true;
    MI.toast('完成 4 轮，感觉一下肩膀有没有松一点');
  }

  start.addEventListener('click', run);
})();
