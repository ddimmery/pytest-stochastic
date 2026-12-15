// Flag links that leave the docs so extra.css can mark them, as the writeup
// does. Instant navigation rewrites every href to an absolute URL, so a CSS
// selector on the attribute cannot tell internal links from external ones.
document$.subscribe(() => {
  for (const a of document.querySelectorAll(".md-content__inner a[href]")) {
    if (a.host && a.host !== location.host) a.classList.add("external");
  }
});
