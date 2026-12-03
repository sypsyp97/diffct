/*
 * Search interface for the landing page box, the Ctrl+K / Cmd+K dialog and the search page.
 * All three share one engine: one index, one model worker, one set of preferences.
 *
 * Keyword results show while the user types. Semantic search is off until the visitor enables it,
 * because the model is a large download. When it is on, the model loads in a Web Worker on the
 * first query, never on page load, and semantic results merge in when the worker answers.
 */
import * as core from './search-core.js';

const staticBase = new URL('.', import.meta.url).href;
const siteRoot = new URL('../', staticBase).href;
const MODEL_MB = 377;
const SEMANTIC_DEBOUNCE_MS = 250;
const EXAMPLES = ['如何迭代重建?', 'how do I use a curved detector', 'multi GPU', 'install CUDA 13'];
const PREF_KEY = 'diffct-search';
// A load that makes no download progress for this long, or a query without an answer, fails.
const LOAD_STALL_MS = 180000;
const QUERY_TIMEOUT_MS = 120000;

// ---- engine -------------------------------------------------------------------------------

function readPrefs() {
  try { return JSON.parse(localStorage.getItem(PREF_KEY)) || {}; } catch (e) { return {}; }
}
function writePrefs(change) {
  try { localStorage.setItem(PREF_KEY, JSON.stringify({ ...readPrefs(), ...change })); } catch (e) { /* storage is optional */ }
}

const engine = {
  index: null,
  indexError: false,
  indexPromise: null,
  // idle | loading | ready | off | error
  model: readPrefs().semantic === 'on' ? 'idle' : 'off',
  loaded: 0,
  total: 0,
  downloading: false, // the worker fetches weights from the network, not from the browser cache
  stored: true, // the browser kept the downloaded weights for the next page
  backend: '',
  worker: null,
  listeners: new Set(),
  pending: null,
  nextId: 0,
  watchdog: 0,
  watching: '', // 'load' or 'query'
  fellBack: false,
};

function emit() { engine.listeners.forEach((f) => f()); }

/**
 * Load the index once per page. Callers share an attempt in flight. A failed attempt is not kept:
 * the next call, which comes only from a user action, starts a new one.
 */
function loadIndex() {
  if (!engine.indexPromise) {
    engine.indexPromise = (async () => {
      // Revalidate on every visit: after a deploy, a cached chunk list must not meet new vectors.
      const get = (name) => fetch(staticBase + name, { cache: 'no-cache' }).then((r) => {
        if (!r.ok) throw new Error(`${name} returned HTTP ${r.status}`);
        return r;
      });
      const [meta, chunks, vectors] = await Promise.all([
        get('search-meta.json').then((r) => r.json()),
        get('search-chunks.json').then((r) => r.json()),
        get('search-vectors.bin').then((r) => r.arrayBuffer()),
      ]);
      engine.index = core.createIndex(chunks, meta, vectors);
      engine.indexError = false;
      // The worker starts only after the index loads, so a model error before now came from a
      // failed index load: start the model.
      if (engine.model === 'error') startModel();
      emit();
      return engine.index;
    })();
    engine.indexPromise.catch(() => { engine.indexPromise = null; engine.indexError = true; emit(); });
  }
  return engine.indexPromise;
}

function watch(kind, ms) {
  clearTimeout(engine.watchdog);
  engine.watching = kind;
  engine.watchdog = setTimeout(() => failModel('Semantic search timed out.'), ms);
}

function unwatch() {
  clearTimeout(engine.watchdog);
  engine.watchdog = 0;
  engine.watching = '';
}

function dropPending() {
  if (engine.pending) engine.pending.reject(new Error('stale'));
  engine.pending = null;
}

/** The visitor changed the query: the old one no longer counts, nor does its timer. */
function cancelQuery() {
  dropPending();
  if (engine.watching === 'query') unwatch();
}

/** Stop the model after a failure. Keyword search stays; the visitor can retry. */
function failModel(reason) {
  console.error('Semantic search failed:', reason);
  unwatch();
  if (engine.worker) engine.worker.terminate();
  engine.worker = null;
  dropPending();
  engine.model = 'error';
  emit();
}

function spawnWorker(index, forceWasm) {
  const worker = new Worker(new URL('search-worker.js', import.meta.url), { type: 'module' });
  engine.worker = worker;
  watch('load', LOAD_STALL_MS);
  worker.onmessage = ({ data }) => {
    if (engine.worker !== worker) return;
    if (data.type === 'fallback') {
      if (forceWasm) { failModel('The WASM backend asked for a fallback.'); return; }
      // The worker keeps WebGPU state after a failure: retry the CPU backend in a fresh one.
      // A query that waited for the old worker runs again when the new one is ready.
      worker.terminate();
      dropPending();
      engine.fellBack = true;
      engine.model = 'loading';
      engine.loaded = 0;
      engine.total = 0;
      engine.downloading = false;
      spawnWorker(index, true);
    } else if (data.type === 'download') {
      engine.downloading = true;
    } else if (data.type === 'progress') {
      if (data.loaded > engine.loaded) watch('load', LOAD_STALL_MS);
      engine.loaded = data.loaded;
      engine.total = data.total;
    } else if (data.type === 'ready') {
      unwatch();
      engine.model = 'ready';
      engine.backend = data.backend;
      engine.stored = data.stored;
      // `loaded` permits the warm start on focus. It is true only while the weights are in the cache.
      writePrefs({ semantic: 'on', loaded: data.stored });
    } else if (data.type === 'vector') {
      if (engine.pending && engine.pending.id === data.id) {
        unwatch();
        engine.pending.resolve(data.vector);
        engine.pending = null;
      }
      return;
    } else if (data.type === 'error') {
      // An error for one query leaves the model usable; an error without an id ends the worker.
      if (data.id === undefined) { failModel(data.message); return; }
      console.error(data.message);
      if (engine.pending && engine.pending.id === data.id) {
        unwatch();
        engine.pending.reject(new Error(data.message));
        engine.pending = null;
      }
    }
    emit();
  };
  worker.onerror = (event) => {
    event.preventDefault();
    if (engine.worker === worker) failModel(event.message || 'The search worker failed.');
  };
  worker.onmessageerror = () => {
    if (engine.worker === worker) failModel('The search worker sent an unreadable message.');
  };
  worker.postMessage({ type: 'load', meta: index.meta, forceWasm });
}

function startModel() {
  if (engine.worker) return;
  engine.model = 'loading';
  engine.downloading = false;
  engine.loaded = 0;
  engine.total = 0;
  emit();
  loadIndex().then((index) => {
    if (engine.model === 'loading' && !engine.worker) spawnWorker(index, false);
  }).catch(() => {
    // Semantic search turned off while the index loaded stays off: a later index load starts
    // only a model in the error state.
    if (engine.model !== 'loading') return;
    engine.model = 'error';
    emit();
  });
}

function stopModel() {
  unwatch();
  if (engine.worker) engine.worker.terminate();
  engine.worker = null;
  dropPending();
  engine.model = 'off';
  writePrefs({ semantic: 'off' });
  emit();
}

// Another tab changed the preference: follow it, so that every open page shows the same state.
window.addEventListener('storage', (event) => {
  if (event.key !== PREF_KEY) return;
  const on = readPrefs().semantic === 'on';
  if (!on && engine.model !== 'off') stopModel();
  else if (on && engine.model === 'off') { engine.model = 'idle'; emit(); }
});

function enableModel() {
  engine.fellBack = false;
  writePrefs({ semantic: 'on' });
  engine.model = 'idle';
  startModel();
}

/** Start the model on the first query, only when the visitor enabled semantic search. */
function onFirstQuery() {
  if (engine.model === 'idle') startModel();
}

/** Read the model from the browser cache on focus, only when an earlier visit loaded it. */
function onFocus() {
  loadIndex();
  if (readPrefs().loaded && engine.model === 'idle') startModel();
}

function embed(text) {
  dropPending();
  const id = ++engine.nextId;
  return new Promise((resolve, reject) => {
    engine.pending = { id, resolve, reject };
    // Only the newest query is waited for: a new query restarts the timer.
    watch('query', QUERY_TIMEOUT_MS);
    engine.worker.postMessage({ type: 'embed', id, text });
  });
}

// ---- view ---------------------------------------------------------------------------------

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function appendHighlighted(node, text, terms) {
  if (!terms.length) { node.append(text); return; }
  const pattern = new RegExp('(' + terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|') + ')', 'gi');
  text.split(pattern).forEach((part, i) => {
    if (i % 2) node.append(el('mark', '', part));
    else node.append(part);
  });
}

const TAGS = {
  keyword: ['Keyword', 'Matches the words of the query'],
  semantic: ['Semantic', 'Matches the meaning of the query'],
  both: ['Both', 'Matches the words and the meaning of the query'],
};

let hostCount = 0;

function attach({ input, host, mode, maxGroups }) {
  const uid = ++hostCount;
  const listId = `srch-list-${uid}`;
  host.classList.add('srch-host');
  host.dataset.mode = mode;
  const bar = el('div', 'srch-bar');
  const status = el('span', 'srch-status');
  status.setAttribute('role', 'status');
  status.setAttribute('aria-live', 'polite');
  const actions = el('span', 'srch-actions');
  const count = el('span', 'srch-sr');
  count.setAttribute('role', 'status');
  bar.append(status, actions, count);
  const progress = el('progress', 'srch-progress');
  progress.max = 100;
  progress.hidden = true;
  progress.setAttribute('aria-label', 'Semantic search model');
  const message = el('div', 'srch-message');
  const list = el('ul', 'srch-list');
  list.id = listId;
  list.setAttribute('role', 'listbox');
  list.setAttribute('aria-label', 'Search results');
  const foot = el('div', 'srch-foot');
  host.append(bar, progress, message, list, foot);

  input.setAttribute('role', 'combobox');
  input.setAttribute('aria-controls', listId);
  input.setAttribute('aria-autocomplete', 'list');
  input.setAttribute('aria-expanded', 'false');

  let query = '';
  let keywordIds = [];
  let semantic = null; // result for `query`, or null
  let semanticPending = false;
  let timer = 0;
  let ticket = 0;
  let groups = [];
  let activeId = null;
  const expanded = new Set();

  const options = () => [...list.querySelectorAll('.srch-item:not([hidden])')];

  function setActive(option) {
    for (const o of list.querySelectorAll('.srch-item[aria-selected="true"]')) o.setAttribute('aria-selected', 'false');
    activeId = option ? option.id : null;
    if (option) {
      option.setAttribute('aria-selected', 'true');
      option.scrollIntoView({ block: 'nearest' });
      input.setAttribute('aria-activedescendant', option.id);
    } else {
      input.removeAttribute('aria-activedescendant');
    }
  }

  function button(label, onClick) {
    const b = el('button', 'srch-button', label);
    b.type = 'button';
    b.addEventListener('click', onClick);
    return b;
  }

  // Buttons are created once. A progress tick must not rebuild them, or a focused button loses focus.
  const keywordOnly = button('Keyword only', stopModel);
  const turnOn = button(`Enable semantic search (about ${MODEL_MB} MB)`, enableModel);
  const retry = button('Retry semantic search', enableModel);
  let actionsKey = '';
  function setActions(key, ...nodes) {
    if (key === actionsKey) return;
    actionsKey = key;
    // A focused button that leaves the page would drop the keyboard focus to the document.
    const focused = actions.contains(document.activeElement);
    actions.replaceChildren(...nodes);
    if (focused) (nodes[0] || input).focus();
  }

  function renderStatus() {
    progress.hidden = engine.model !== 'loading';
    const mb = (bytes) => Math.round(bytes / 1e6);
    const total = groups.reduce((n, g) => n + g.items.length + g.more.length, 0);
    // The status line shows only what the visitor needs to act on or wait for.
    let text = '';
    if (engine.indexError) {
      text = 'The search index is not available. Use the page search below.';
    } else if (engine.model === 'loading') {
      // The size note shows when the weights come from the network: no earlier page load stored
      // them, or the worker reports a download. A start from the browser cache also reports
      // bytes, but it takes about a second and is not a download, so it shows no byte count.
      const stored = readPrefs().loaded;
      text = 'Loading semantic search model';
      if (engine.downloading || stored !== true) text += ` (\u2248${MODEL_MB} MB${stored === false ? '' : ', one time'})`;
      if (engine.downloading && engine.total) {
        text += `: ${mb(engine.loaded)} of ${mb(engine.total)} MB`;
        progress.value = (100 * engine.loaded) / engine.total;
      } else {
        progress.removeAttribute('value');
      }
    } else if (engine.model === 'off') {
      text = 'Keyword search is active. Semantic search matches meaning, also across languages, and runs in your browser after you enable it.';
      setActions('off', turnOn);
    } else if (engine.model === 'error') {
      text = 'Semantic search stopped. Keyword results are still shown.';
      setActions('error', retry);
    } else {
      text = engine.model === 'ready' && engine.fellBack
        ? 'GPU acceleration failed in this browser, so semantic search runs on the CPU and answers more slowly.'
        : 'Semantic search is on.';
      if (engine.model === 'ready' && !engine.stored) text += ' This browser did not keep the model, so each page downloads it again.';
    }
    // While semantic search is on, the visitor can always turn it off.
    if (['idle', 'loading', 'ready'].includes(engine.model)) setActions('on', keywordOnly);
    // Screen readers still hear the result count.
    count.textContent = query && engine.index && !semanticPending ? `${total} result${total === 1 ? '' : 's'}` : '';
    host.dataset.state = semanticPending ? 'pending' : engine.model;
    status.textContent = text;
  }

  function renderEmpty() {
    setActive(null);
    list.replaceChildren();
    foot.replaceChildren();
    message.replaceChildren();
    input.setAttribute('aria-expanded', 'false');
    const label = el('span', 'srch-examples-label', 'Try:');
    const chips = el('span', 'srch-chips');
    for (const example of EXAMPLES) {
      chips.append(button(example, () => { input.value = example; input.focus(); onInput(); }));
    }
    message.append(label, chips);
    message.className = 'srch-message srch-examples';
    renderStatus();
  }

  function renderItem(item, first) {
    const chunk = engine.index.chunks[item.id];
    const sn = core.snippet(engine.index, item, core.highlightTerms(query), semantic);
    const a = el('a', 'srch-item' + (first ? '' : ' srch-sub'));
    a.id = `srch-${uid}-${item.id}`;
    a.href = siteRoot + chunk.u;
    a.setAttribute('role', 'option');
    a.setAttribute('aria-selected', a.id === activeId ? 'true' : 'false');
    const head = el('span', 'srch-head');
    if (first || !chunk.s) head.append(el('span', 'srch-title', chunk.p));
    if (chunk.s) head.append(el('span', 'srch-crumb', (first ? ' › ' : '') + chunk.s.split(' > ').join(' › ')));
    const [label, hint] = TAGS[item.tag];
    const tag = el('span', 'srch-tag srch-tag-' + item.tag, label);
    tag.title = hint;
    const text = el('span', 'srch-snippet' + (sn.code ? ' srch-code' : ''));
    appendHighlighted(text, sn.text, core.highlightTerms(query));
    a.append(head, tag, text);
    return a;
  }

  function renderResults() {
    const held = list.offsetHeight;
    message.replaceChildren();
    message.className = 'srch-message';
    list.replaceChildren();
    groups = engine.index
      ? core.combine(engine.index, keywordIds, semantic, { maxGroups, query })
      : [];
    for (const g of groups) {
      const li = el('li', 'srch-group');
      li.setAttribute('role', 'presentation');
      g.items.forEach((item, i) => li.append(renderItem(item, i === 0)));
      if (g.more.length) {
        const open = expanded.has(g.page);
        const extra = g.more.map((item) => {
          const a = renderItem(item, false);
          a.hidden = !open;
          li.append(a);
          return a;
        });
        const toggle = button(open ? 'Show fewer sections' : `${g.more.length} more section${g.more.length === 1 ? '' : 's'} on this page`, () => {
          const show = !expanded.has(g.page);
          if (show) expanded.add(g.page); else expanded.delete(g.page);
          extra.forEach((a) => { a.hidden = !show; });
          toggle.textContent = show ? 'Show fewer sections' : `${g.more.length} more section${g.more.length === 1 ? '' : 's'} on this page`;
          toggle.setAttribute('aria-expanded', String(show));
        });
        toggle.classList.add('srch-more');
        toggle.setAttribute('aria-expanded', String(open));
        li.append(toggle);
      }
      list.append(li);
    }
    // Hold the height while results merge, so the page below does not jump.
    list.style.minHeight = held && semantic ? `${held}px` : '';
    const current = activeId && document.getElementById(activeId);
    if (current && !current.hidden) setActive(current); else setActive(null);
    input.setAttribute('aria-expanded', String(groups.length > 0));
    if (!groups.length && !semanticPending) {
      const parts = [`No matches for “${query}”. Try other words or a shorter question.`];
      if (engine.model !== 'ready' && engine.model !== 'loading') parts.push('Semantic search can match by meaning.');
      message.append(el('p', '', parts.join(' ')));
      const plain = el('a', '', 'Try the standard keyword search');
      plain.href = `${siteRoot}search.html?q=${encodeURIComponent(query)}`;
      message.append(plain);
    }
    foot.replaceChildren();
    if (groups.length && mode !== 'page') {
      const all = el('a', '', 'All results');
      all.href = `${siteRoot}search.html?q=${encodeURIComponent(query)}`;
      foot.append(all);
    }
    renderStatus();
  }

  async function runSemantic(myTicket) {
    if (engine.model !== 'ready' || !query) return;
    semanticPending = true;
    renderStatus();
    try {
      const vector = await embed(engine.index.meta.query_prefix + query);
      if (myTicket !== ticket) return;
      semantic = core.semanticSearch(engine.index, core.queryVector(engine.index, vector));
      semanticPending = false;
      renderResults();
    } catch (e) {
      if (myTicket !== ticket) return;
      if (e.message !== 'stale') console.error(e);
      semanticPending = false;
      renderResults();
    }
  }

  function onInput() {
    const myTicket = ++ticket;
    clearTimeout(timer);
    query = input.value.trim();
    cancelQuery();
    semantic = null;
    semanticPending = false;
    list.style.minHeight = '';
    if (mode === 'page') {
      const url = new URL(window.location.href);
      if (query) url.searchParams.set('q', query); else url.searchParams.delete('q');
      history.replaceState(null, '', url);
      const native = document.getElementById('search-results');
      if (native) native.classList.toggle('srch-stale', query !== nativeQuery);
    }
    if (!query) { renderEmpty(); return; }
    onFirstQuery();
    loadIndex().then(() => {
      if (myTicket !== ticket) return;
      keywordIds = core.keywordSearch(engine.index, query);
      semanticPending = engine.model === 'ready' || engine.model === 'loading';
      renderResults();
      if (engine.model === 'ready') timer = setTimeout(() => runSemantic(myTicket), SEMANTIC_DEBOUNCE_MS);
    }).catch(() => renderStatus());
  }

  // The model becomes ready while a query waits: run it now.
  let lastModel = engine.model;
  let lastIndexError = engine.indexError;
  engine.listeners.add(() => {
    // The index loaded after a failed attempt: show the results of the query typed meanwhile.
    const recovered = lastIndexError && !engine.indexError;
    lastIndexError = engine.indexError;
    if (recovered && query) {
      keywordIds = core.keywordSearch(engine.index, query);
      semanticPending = engine.model === 'ready' || engine.model === 'loading';
    }
    if (lastModel !== 'ready' && engine.model === 'ready' && query && !semantic) {
      semanticPending = true;
      runSemantic(ticket);
    }
    if (engine.model !== 'ready' && engine.model !== 'loading') semanticPending = false;
    // Keyword only: results that came from the model leave the list at once.
    if (engine.model === 'off') semantic = null;
    const changed = lastModel !== engine.model;
    lastModel = engine.model;
    // Progress ticks update the status line only, so the list does not flicker. A model change
    // while the index loads also updates only the status line and its actions.
    if (!changed && !recovered) renderStatus();
    else if (query && engine.index) renderResults();
    else if (!query) renderEmpty();
    else renderStatus();
  });

  input.addEventListener('input', onInput);
  input.addEventListener('focus', onFocus);
  if (document.activeElement === input) onFocus();
  input.addEventListener('keydown', (event) => {
    // Selecting an input-method candidate sends Enter and arrow keys. They are not search commands.
    if (event.isComposing || event.keyCode === 229) return;
    const all = options();
    const at = all.findIndex((o) => o.id === activeId);
    if (event.key === 'ArrowDown' && all.length) {
      event.preventDefault();
      setActive(all[Math.min(at + 1, all.length - 1)]);
    } else if (event.key === 'ArrowUp' && all.length) {
      event.preventDefault();
      setActive(at > 0 ? all[at - 1] : null);
    } else if (event.key === 'Enter' && at >= 0) {
      event.preventDefault();
      all[at].click();
    } else if (event.key === 'Escape' && mode !== 'dialog' && input.value) {
      event.preventDefault();
      input.value = '';
      onInput();
    }
  });

  if (mode === 'dialog') {
    // Sphinx handlers on `document` cancel Escape when focus is outside a form control, which
    // stops the native close. Focus is there when it is on a result, and also after a rerender
    // removed the focused element. Close the dialog from here in both cases.
    const dialog = host.closest('dialog');
    document.addEventListener('keydown', (event) => {
      if (event.key !== 'Escape' || event.isComposing || !dialog.open) return;
      if (event.target instanceof Element && event.target.matches('input, textarea, select, button')) return;
      event.preventDefault();
      dialog.close();
    }, true);
  }

  let nativeQuery = '';
  function runNative(q) {
    const native = document.getElementById('search-results');
    // Sphinx declares `const Search` at top level, so it is a global binding, not `window.Search`.
    if (!native || typeof Search === 'undefined' || typeof Search.performSearch !== 'function') return;
    if (typeof Search.stopPulse === 'function') Search.stopPulse();
    nativeQuery = q;
    native.replaceChildren();
    native.classList.remove('srch-stale');
    if (q) Search.performSearch(q);
  }
  if (mode === 'page') {
    input.form.addEventListener('submit', (event) => {
      event.preventDefault();
      clearTimeout(timer);
      onInput();
      runNative(input.value.trim());
    });
    const initial = new URLSearchParams(window.location.search).get('q');
    nativeQuery = (initial || '').trim();
    if (initial) { input.value = initial; onInput(); }
  }
  if (!input.value) renderEmpty(); else onInput();
}

// ---- attach to the three places -------------------------------------------------------------

function init() {
  const landing = document.querySelector('.landing-search input');
  if (landing) {
    // The landing box replaces the navbar search button and the Ctrl+K dialog on this page.
    document.documentElement.classList.add('srch-landing');
    window.addEventListener('keydown', (event) => {
      if ((event.ctrlKey || event.metaKey) && !event.altKey && /^k$/i.test(event.key)) {
        event.preventDefault();
        event.stopImmediatePropagation();
        landing.focus();
        landing.select();
      }
    }, true);
    attach({ input: landing, host: document.querySelector('.landing-search .srch-mount'), mode: 'landing', maxGroups: 6 });
  }
  const dialogInput = document.querySelector('#pst-search-dialog input[name="q"]');
  if (dialogInput) {
    const host = el('div', 'srch-mount');
    dialogInput.closest('form').after(host);
    attach({ input: dialogInput, host, mode: 'dialog', maxGroups: 6 });
  }
  const pageInput = document.querySelector('.bd-search-container form.bd-search input[name="q"]');
  if (pageInput) {
    const host = el('div', 'srch-mount');
    pageInput.closest('form').after(host);
    attach({ input: pageInput, host, mode: 'page', maxGroups: 10 });
  }
}
init();
