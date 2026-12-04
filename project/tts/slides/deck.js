(() => {
  "use strict";
  const frames = [...document.querySelectorAll('.slide-frame')];
  const deck = document.querySelector('.deck');
  let current = 0;
  let overview = false;
  function scale() {
    const columns = innerWidth < 1000 ? 1 : 2;
    const factor = overview ? Math.min((innerWidth - 72) / columns / 1600, .65)
      : Math.min((innerWidth - 40) / 1600, (innerHeight - 112) / 900, 1);
    document.documentElement.style.setProperty('--slide-scale', Math.max(.1, factor));
  }
  function update(index) {
    current = Math.max(0, Math.min(index, frames.length - 1));
    document.getElementById('counter').value = `${current + 1} / ${frames.length}`;
    document.getElementById('previous').disabled = current === 0;
    document.getElementById('next').disabled = current === frames.length - 1;
  }
  function go(index) {
    update(index);
    frames[current].scrollIntoView({block: 'start'});
    history.replaceState(null, '', `#slide-${current + 1}`);
  }
  function toggleOverview() {
    overview = !overview;
    deck.classList.toggle('overview', overview);
    document.getElementById('overview').setAttribute('aria-pressed', String(overview));
    scale();
    go(current);
  }
  function fitContent() {
    for (const slide of document.querySelectorAll('.slide')) {
      const list = slide.querySelector('.bullet-list');
      if (!list) continue;
      let size = 30;
      list.style.fontSize = `${size}px`;
      while (list.getBoundingClientRect().height > slide.querySelector('.content').getBoundingClientRect().height + 1 && size > 24) {
        list.style.fontSize = `${--size}px`;
      }
      slide.dataset.bodyFontSize = String(size);
    }
  }
  document.getElementById('previous').onclick = () => go(current - 1);
  document.getElementById('next').onclick = () => go(current + 1);
  document.getElementById('overview').onclick = toggleOverview;
  document.getElementById('print').onclick = () => print();
  document.getElementById('fullscreen').onclick = () => document.fullscreenElement
    ? document.exitFullscreen() : document.documentElement.requestFullscreen();
  document.addEventListener('keydown', event => {
    if (event.altKey || event.ctrlKey || event.metaKey || document.querySelector('dialog[open]')) return;
    if (['ArrowRight', 'ArrowDown', 'PageDown', ' '].includes(event.key)) { event.preventDefault(); go(current + 1); }
    if (['ArrowLeft', 'ArrowUp', 'PageUp'].includes(event.key)) { event.preventDefault(); go(current - 1); }
    if (event.key === 'Home') { event.preventDefault(); go(0); }
    if (event.key === 'End') { event.preventDefault(); go(frames.length - 1); }
    if (event.key.toLowerCase() === 'o') toggleOverview();
  });
  const observer = new IntersectionObserver(entries => {
    const visible = entries.filter(entry => entry.isIntersecting).sort((a, b) => b.intersectionRatio - a.intersectionRatio);
    if (visible[0]) update(Number(visible[0].target.dataset.index));
  }, {threshold: [.25, .5, .75]});
  frames.forEach(frame => observer.observe(frame));
  document.querySelectorAll('.chart-link').forEach(link => {
    link.onclick = event => {
      event.preventDefault();
      document.querySelector('#chart-dialog img').src = link.querySelector('img').src;
      document.querySelector('#chart-dialog .dialog-bar strong').textContent = link.querySelector('img').alt;
      document.getElementById('chart-dialog').showModal();
    };
  });
  document.getElementById('close-chart').onclick = () => document.getElementById('chart-dialog').close();
  addEventListener('resize', scale);
  addEventListener('beforeprint', fitContent);
  document.fonts.ready.then(() => {
    scale(); fitContent();
    const match = location.hash.match(/^#slide-(\d+)$/);
    update(match ? Number(match[1]) - 1 : 0);
    if (match) go(current);
    document.documentElement.dataset.ready = 'true';
  });
  window.voiceLabDeck = { go, fitContent, toggleOverview };
})();
