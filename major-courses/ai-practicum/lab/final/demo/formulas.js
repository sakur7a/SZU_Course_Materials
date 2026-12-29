// Static LaTeX compiled with KaTeX 0.18.10 (MathML output). No runtime or font CDN.
const worksheetMath = {
  "D=2k+b": '<mrow><mi>D</mi><mo>=</mo><mn>2</mn><mi>k</mi><mo>+</mo><mi>b</mi></mrow>',
  "0=2k+b": '<mrow><mn>0</mn><mo>=</mo><mn>2</mn><mi>k</mi><mo>+</mo><mi>b</mi></mrow>',
  "320+4x=560": '<mrow><mn>320</mn><mo>+</mo><mn>4</mn><mi>x</mi><mo>=</mo><mn>560</mn></mrow>',
};

function showFormula(element, value) {
  if (!Object.hasOwn(worksheetMath, value)) {
    element.textContent = value;
    return;
  }
  const math = document.createElementNS('http://www.w3.org/1998/Math/MathML', 'math');
  math.setAttribute('data-tex', value);
  math.innerHTML = worksheetMath[value];
  element.replaceChildren(math);
}

document.querySelectorAll('[data-formula]').forEach(el => showFormula(el, el.textContent));
