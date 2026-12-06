import type { ProjectFile } from './project-files';

export const PREVIEW_CSP = "default-src 'none'; script-src 'none'; style-src 'unsafe-inline'; img-src 'none'; font-src 'none'; connect-src 'none'; frame-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'";
const TAGS = new Set('address article aside b blockquote br button caption code dd details div dl dt em fieldset figcaption figure footer h1 h2 h3 h4 h5 h6 header hr i input label legend li main mark meter nav ol option optgroup p pre progress s section select small span strong sub summary sup table tbody td textarea tfoot th thead tr u ul'.split(' '));
const ATTRS = new Set('class id title role style aria-label aria-labelledby aria-describedby aria-hidden aria-expanded aria-checked aria-selected for colspan rowspan open disabled checked selected multiple placeholder value min max step rows cols size name'.split(' '));
const DROP = new Set('script iframe frame frameset object embed applet svg math template noscript meta base img picture source video audio canvas portal'.split(' '));
const INPUT_TYPES = new Set(['text', 'checkbox', 'radio', 'range', 'number', 'color', 'date', 'search', 'tel', 'url', 'email']);
const HTML_NS = 'http://www.w3.org/1999/xhtml';
const LOCAL_ORIGIN = 'https://workspace-preview.invalid';

export function localStylesheetPath(htmlPath: string, href: string): string | null {
  if (!href || href.startsWith('//') || /^[a-z][a-z0-9+.-]*:/i.test(href) || href.includes('\\')) return null;
  try {
    const url = new URL(href, LOCAL_ORIGIN + '/' + htmlPath);
    if (url.origin !== LOCAL_ORIGIN || url.search || url.hash || !url.pathname.toLowerCase().endsWith('.css')) return null;
    return decodeURIComponent(url.pathname.slice(1));
  } catch { return null; }
}

/**
 * Parse only in an inert template (not a connected document), then rebuild a
 * small HTML allowlist from scratch. Never forward a raw HTML string to srcDoc.
 * Scripts, URLs, forms, active SVG, event attributes and remote assets are excluded.
 * The iframe additionally enforces opaque origin, no script permissions and CSP.
 */
export function buildSafeHtmlPreview(path: string, source: string, files: readonly ProjectFile[], doc: Document): string {
  const template = doc.createElement('template');
  template.innerHTML = source;
  const output = doc.createElement('div');
  const styles: string[] = [];
  const included = new Set<string>();
  let visited = 0;
  function addStyle(css: string) {
    // Prevent raw-text serialization from introducing new HTML markup.
    if (!/<\/style/i.test(css)) styles.push(css);
  }
  function visit(node: Node, parent: HTMLElement, depth: number) {
    if (++visited > 3000 || depth > 48) return;
    if (node.nodeType === 3) { parent.appendChild(doc.createTextNode(node.textContent ?? '')); return; }
    if (node.nodeType !== 1) return;
    const original = node as HTMLElement;
    if (original.namespaceURI !== HTML_NS) return;
    const tag = original.localName.toLowerCase();
    if (DROP.has(tag)) return;
    if (tag === 'style') { addStyle(original.textContent ?? ''); return; }
    if (tag === 'link') {
      if ((original.getAttribute('rel') ?? '').toLowerCase() !== 'stylesheet') return;
      const cssPath = localStylesheetPath(path, original.getAttribute('href') ?? '');
      if (!cssPath || included.has(cssPath)) return;
      const css = files.find(file => file.path === cssPath);
      if (css) { included.add(cssPath); addStyle(css.content); }
      return;
    }
    // Unwrap unknown/unsupported markup, including links and forms. Their
    // children can still render, but no navigation or form target survives.
    const target = TAGS.has(tag) ? doc.createElement(tag) : parent;
    if (target !== parent) {
      for (const { name, value } of Array.from(original.attributes)) {
        if (ATTRS.has(name)) target.setAttribute(name, value);
      }
      if (tag === 'button') target.setAttribute('type', 'button');
      if (tag === 'input') {
        const type = (original.getAttribute('type') ?? 'text').toLowerCase();
        target.setAttribute('type', INPUT_TYPES.has(type) ? type : 'text');
        target.setAttribute('autocomplete', 'off');
      }
      if (tag === 'textarea') target.setAttribute('autocomplete', 'off');
      parent.appendChild(target);
    }
    for (const child of Array.from(original.childNodes)) visit(child, target, depth + 1);
  }
  for (const node of Array.from(template.content.childNodes)) visit(node, output, 0);
  const style = styles.join('\n');
  return '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="' +
    PREVIEW_CSP + '"><meta name="viewport" content="width=device-width, initial-scale=1"><style>' +
    'body{margin:12px;font-family:system-ui,sans-serif;overflow-wrap:anywhere}*{box-sizing:border-box}\n' +
    style + '</style></head><body>' + output.innerHTML + '</body></html>';
}
