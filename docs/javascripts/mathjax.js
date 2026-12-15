// Math in Neo-Euler over Gyre Pagella, the pairing ddimmery.com uses, so
// formulas sit with the Palatino-derived body face. The fonts load from the
// same CDN as MathJax itself.
window.MathJax = {
  tex: {
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true,
  },
  options: {
    // Typeset only what pymdownx.arithmatex marked as math.
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex",
  },
  output: {
    font: "mathjax-pagella",
    fontExtensions: ["mathjax-euler"],
    displayOverflow: "scroll",
    // \text{...} takes the page's own faces rather than the math font's.
    mtextInheritFont: true,
  },
};

// Instant navigation swaps the page without reloading scripts, so typeset
// again whenever the document changes.
document$.subscribe(() => {
  if (!window.MathJax.typesetPromise) return;
  MathJax.startup.output.clearCache();
  MathJax.typesetClear();
  MathJax.texReset();
  MathJax.typesetPromise();
});
