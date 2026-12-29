(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  const steps = [...document.querySelectorAll('.steps button')];
  const panels = steps.map(button => byId(button.getAttribute('aria-controls')));
  function showStep(index) {
    steps.forEach((button, i) => {
      button.setAttribute('aria-pressed', String(index === i));
      panels[i].hidden = index !== i;
    });
  }
  steps.forEach((button, i) => button.addEventListener('click', () => showStep(i)));

  // Preserve incoming links from the interactive page that previously lived here.
  function followHash() {
    const target = location.hash.slice(1);
    if (['workbench', 'quota', 'gate', 'compare'].includes(target)) {
      location.replace('demo.html#' + target);
      return;
    }
    const index = panels.findIndex(panel => panel.id === target);
    if (index >= 0) {
      showStep(index);
      byId('demo').scrollIntoView();
    }
  }
  window.addEventListener('hashchange', followHash);
  followHash();

  const sample = window.APP_DATA.samples[0];
  const number = n => String(n + 1).padStart(2, '0');
  const boxes = sample.regions.map((region, i) => {
    const [x, y, r, b] = region.xyxy;
    const button = document.createElement('button');
    const tag = document.createElement('span');
    tag.textContent = number(i);
    button.append(tag);
    button.type = 'button';
    button.setAttribute('aria-label', '查看 bbox ' + number(i));
    Object.assign(button.style, {
      left: 100 * x / sample.width + '%', top: 100 * y / sample.height + '%',
      width: 100 * (r - x) / sample.width + '%', height: 100 * (b - y) / sample.height + '%'
    });
    button.addEventListener('click', () => inspect(i));
    byId('sheet').append(button);
    return button;
  });
  function inspect(index) {
    const region = sample.regions[index];
    const [x, y, r, b] = region.xyxy;
    boxes.forEach((box, i) => box.setAttribute('aria-pressed', String(index === i)));
    byId('which').textContent = 'bbox ' + number(index);
    byId('score').textContent = (region.ocr_score * 100).toFixed(1) + '%';
    // Clip the source too, so a wide presentation view never reveals the next exercise.
    const bounds = [x - 10, y - 10, r - x + 20, b - y + 20];
    byId('crop').setAttribute('viewBox', bounds.join(' '));
    ['x', 'y', 'width', 'height'].forEach((attr, i) => byId('bounds').setAttribute(attr, bounds[i]));
    showFormula(byId('predicted'), region.text);
    byId('predicted').classList.toggle('miss', region.is_error);
    showFormula(byId('expected'), region.gt ?? region.text);
    byId('try').href = 'demo.html?box=' + (index + 1) + '#workbench';
  }
  inspect(sample.default_box);

  const viewer = byId('viewer');
  const video = byId('recording');
  const chapter = byId('chapter');
  const list = byId('chapter-list');
  const readPercent = byId('read-percent');
  const menu = document.querySelector('header nav');
  const sections = [{hash:'#home', textContent:'封面'}, ...menu.querySelectorAll('a')].map(link => {
    const tab = document.createElement('a');
    tab.href = link.hash;
    tab.textContent = link.textContent;
    list.append(tab);
    return { tab, section: byId(link.hash.slice(1)) };
  });
  menu.hidden = true;
  let selected;
  function updateChapter() {
    const distance = document.documentElement.scrollHeight - innerHeight;
    const progress = distance > 0 ? Math.min(1, Math.max(0, scrollY / distance)) : 0;
    const current = progress >= .999 ? sections.at(-1) :
      sections.findLast(item => item.section.getBoundingClientRect().top <= innerHeight * .32);
    const percent = Math.round(progress * 100) + '%';
    if (readPercent.textContent !== percent) readPercent.textContent = percent;
    const wasHidden = chapter.hidden;
    chapter.hidden = !current || !video.paused;
    if (chapter.hidden || (selected === current && !wasHidden)) return;
    selected?.tab.removeAttribute('aria-current');
    selected = current;
    current.tab.setAttribute('aria-current', 'location');
    const rect = current.tab.getBoundingClientRect();
    list.scrollLeft += rect.left + rect.width / 2 - list.getBoundingClientRect().left - list.clientWidth / 2;
  }
  window.addEventListener('scroll', updateChapter, { passive: true });
  window.addEventListener('resize', updateChapter);
  new ResizeObserver(updateChapter).observe(document.body);
  video.addEventListener('play', updateChapter);
  video.addEventListener('pause', updateChapter);
  updateChapter();

  const play = byId('movie-play');
  const talk = new URLSearchParams(location.search).get('talk') === '1';
  function toggleVideo() {
    if (!video.paused) return video.pause();
    video.play().catch(() => { play.hidden = true; video.controls = true; });
  }
  video.controls = false;
  play.hidden = false;
  play.addEventListener('click', toggleVideo);
  video.addEventListener('play', () => {
    play.hidden = true;
    video.controls = !talk;
  });
  video.addEventListener('pause', () => { video.controls = !video.ended; });
  video.addEventListener('ended', () => { video.controls = false; play.hidden = false; });
  video.addEventListener('error', () => { play.hidden = true; video.controls = true; });
  if (talk) video.addEventListener('click', () => {
    if (!video.controls) video.pause();
  });

  // Optional speaker link. The ordinary project page keeps normal keyboard scrolling.
  if (talk) {
    document.documentElement.classList.add('talk');
    const stops = [
      ['home'], ['abstract'], ['loop', '#loop .enlarge'], ['loop-video', '.movie'],
      ['pipeline', '#pipeline .enlarge'], ['sampling'], ['sampling-comparison'],
      ['training-plan'], ['metrics'], ['strategy-results', '#strategy-results'], ['results-plot', '#results-plot .charts'],
      ['attribution'], ['compact'], ['release', '.acceptance']
    ];
    const current = () => stops.findIndex(([id]) => id === location.hash.slice(1));
    function go(index) {
      const [id, center] = stops[Math.min(stops.length - 1, Math.max(0, index))];
      if (id !== 'loop-video' && !video.paused) video.pause();
      const target = center ? document.querySelector(center) : byId(id);
      const top = target.getBoundingClientRect().top + scrollY;
      let pad = center ? Math.max(60, (innerHeight + 52 - target.offsetHeight) / 2) : id === 'home' ? 0 : 56;
      if (id === 'release') {
        const rule = target.previousElementSibling;
        pad = target.getBoundingClientRect().top - rule.getBoundingClientRect().top + 64;
      }
      history.replaceState(null, '', '#' + id);
      window.scrollTo({top: Math.max(0, top - pad), behavior: 'instant'});
    }
    document.addEventListener('keydown', event => {
      if (viewer.open || document.fullscreenElement || event.altKey || event.metaKey || event.ctrlKey) return;
      const at = Math.max(0, current());
      if (event.code === 'Space' && stops[at][0] === 'loop-video') {
        event.preventDefault();
        if (!event.repeat) toggleVideo();
        return;
      }
      const next = {ArrowRight:at + 1, ArrowLeft:at - 1, PageDown:at + 1, PageUp:at - 1, Home:0, End:stops.length - 1}[event.key];
      if (next !== undefined) {
        event.preventDefault();
        if (!event.repeat) go(next);
      }
    });
    const align = () => { if (current() >= 0 && !document.fullscreenElement) go(current()); };
    window.addEventListener('resize', align);
    document.fonts.ready.then(align);
  }
  const picture = byId('original');
  const frame = picture.parentElement;
  function zoom(large) {
    picture.classList.toggle('large', large);
    byId('zoom').textContent = large ? '还原' : '放大';
    frame.scrollTo(0, 0);
  }
  document.querySelectorAll('.enlarge, .raw').forEach(link => {
    link.addEventListener('click', event => {
      if (event.ctrlKey || event.shiftKey || event.metaKey || event.altKey || !viewer.showModal) return;
      event.preventDefault();
      picture.src = link.href;
      picture.alt = link.querySelector('img')?.alt || link.textContent;
      zoom(false);
      viewer.showModal();
    });
  });
  for (const target of [byId('zoom'), picture]) {
    target.addEventListener('click', () => zoom(!picture.classList.contains('large')));
  }
  byId('close').addEventListener('click', () => viewer.close());
  viewer.addEventListener('click', event => {
    if (event.target === viewer) viewer.close();
  });
})();
