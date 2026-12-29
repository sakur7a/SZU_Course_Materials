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
    button.setAttribute('aria-label', '查看第 ' + number(i) + ' 框');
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
    byId('which').textContent = '第 ' + number(index) + ' 框';
    byId('score').textContent = (region.ocr_score * 100).toFixed(1) + '%';
    // Clip the source too, so a wide presentation view never reveals the next exercise.
    const bounds = [x - 10, y - 10, r - x + 20, b - y + 20];
    byId('crop').setAttribute('viewBox', bounds.join(' '));
    ['x', 'y', 'width', 'height'].forEach((attr, i) => byId('bounds').setAttribute(attr, bounds[i]));
    byId('predicted').textContent = region.text;
    byId('predicted').classList.toggle('miss', region.is_error);
    byId('expected').textContent = region.gt ?? region.text;
    byId('try').href = 'demo.html?box=' + (index + 1) + '#workbench';
  }
  inspect(sample.default_box);

  const viewer = byId('viewer');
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
