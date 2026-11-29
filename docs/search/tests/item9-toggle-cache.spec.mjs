import {
  test, expect, landingUI, dialogUI, searchPageUI, enableSemanticButton,
  snapshot, stableSnapshot, statusText, trackWorkers, sleep, deferred, TINY_MODEL, WEIGHTS,
} from './harness.mjs';
import { readFileSync } from 'node:fs';
import path from 'node:path';

const QUERY = 'fan beam';
const keywordButton = (host, includeHidden = false) =>
  host.getByRole('button', { name: 'Keyword only', exact: true, includeHidden });
const semanticTag = (ui) => ui.host.getByRole('option').getByText(/^(Semantic|Both)$/).filter({ visible: true });
const preference = (page) => page.evaluate(() => JSON.parse(localStorage.getItem('diffct-search')));
const weightDownloads = (hub) => WEIGHTS.map((file) => hub.downloads(file));
const ready = (ui) => expect(ui.host).toHaveAttribute('data-state', 'ready', { timeout: 30_000 });

async function open(page, surface) {
  if (surface === 'landing') {
    await page.goto('/index.html');
    return landingUI(page);
  }
  if (surface === 'dialog') {
    await page.goto('/quickstart.html');
    const ui = dialogUI(page);
    await ui.trigger.click();
    await expect(ui.dialog).toBeVisible();
    return ui;
  }
  await page.goto('/search.html');
  return searchPageUI(page);
}

async function enableForQuery(ui, query = QUERY) {
  await ui.input.fill(query);
  await enableSemanticButton(ui.host).click();
  await expect(semanticTag(ui).first()).toBeVisible({ timeout: 30_000 });
  await ready(ui);
}

for (const surface of ['landing', 'dialog', 'page']) {
  test(`S1.1 idle toggle and status (${surface})`, async ({ page, hub }) => {
    await page.addInitScript(() => {
      localStorage.setItem('diffct-search', JSON.stringify({ semantic: 'on', loaded: false }));
    });
    const ui = await open(page, surface);
    await expect(ui.input).toBeVisible();
    await expect(ui.host).toHaveAttribute('data-state', 'idle');
    expect(await keywordButton(ui.host).isVisible()).toBe(true);
    expect(await statusText(ui.host)).toContain('Semantic search is on.');
  });

  test(`S1.1 toggle during loading, pending and ready (${surface})`, async ({ page, site, hub }) => {
    const ui = await open(page, surface);
    const weight = hub.hold(WEIGHTS[0]);
    const answer = site.gate('embed', (p) => p.text.endsWith(QUERY));
    await ui.input.focus();
    await enableSemanticButton(ui.host).click();
    try {
      await expect(ui.host).toHaveAttribute('data-state', 'loading');
      await expect(keywordButton(ui.host)).toBeVisible();
      await ui.input.fill(QUERY);
      weight.release();
      await answer.seen;
      await expect(ui.host).toHaveAttribute('data-state', 'pending');
      await expect(keywordButton(ui.host)).toBeVisible();
    } finally {
      weight.release();
      answer.release();
    }
    await ready(ui);
    await expect(keywordButton(ui.host)).toBeVisible();
    await expect.poll(() => statusText(ui.host)).toContain('Semantic search is on.');
  });
}

for (const surface of ['landing', 'page', 'dialog']) {
  test(`S1.2/S1.3 disable, resume and reload (${surface})`, async ({ page, hub }) => {
    const workers = trackWorkers(page);
    const ui = await open(page, surface);
    await ui.input.fill(QUERY);
    const keyword = await stableSnapshot(ui.listbox);
    await enableForQuery(ui);
    const taggedLinks = () => ui.host.getByRole('option').filter({
      has: page.getByText(/^(Semantic|Both)$/).filter({ visible: true }),
    }).evaluateAll((options) => options.map((o) => o.getAttribute('href') ?? o.querySelector('a[href]')?.getAttribute('href')));
    const links = await taggedLinks();
    const keywordLinks = new Set(keyword.map((row) => row.split('\t')[0]));
    const hit = links.find((link) => !keywordLinks.has(link)) ?? links[0];
    expect(hit, 'a semantic result for the current query has a link').toBeTruthy();
    const downloaded = weightDownloads(hub);
    for (const count of downloaded) expect(count).toBeGreaterThan(0);
    if (surface === 'page') await expect(dialogUI(page).host).toHaveAttribute('data-state', /^(idle|loading|pending|ready)$/);

    await expect(keywordButton(ui.host)).toBeVisible();
    await keywordButton(ui.host).click();
    // A direct snapshot catches results left behind until a later query or debounce.
    expect(await snapshot(ui.listbox)).toEqual(keyword);
    expect(await semanticTag(ui).count()).toBe(0);
    expect(await preference(page)).toMatchObject({ semantic: 'off' });
    await expect(ui.host).toHaveAttribute('data-state', 'off');
    if (surface === 'page') {
      const closed = dialogUI(page);
      await expect(closed.dialog).toBeHidden();
      expect(await closed.host.getAttribute('data-state')).toBe('off');
      expect(await enableSemanticButton(closed.host, true).count()).toBe(1);
    }
    await expect(enableSemanticButton(ui.host)).toBeVisible();
    await expect.poll(() => page.workers().length).toBe(0);

    async function resume() {
      const beforeResume = workers.length;
      await enableSemanticButton(ui.host).click();
      await expect.poll(taggedLinks, { timeout: 30_000 }).toContain(hit);
      await ready(ui);
      expect(await ui.input.inputValue()).toBe(QUERY);
      expect(workers.length - beforeResume).toBe(1);
      expect(weightDownloads(hub)).toEqual(downloaded);
    }
    await resume();

    await keywordButton(ui.host).click();
    const requests = hub.log.length;
    const started = workers.length;
    await page.reload();
    if (surface === 'dialog') await ui.trigger.click();
    await ui.input.fill(QUERY);
    expect(await stableSnapshot(ui.listbox)).toEqual(keyword);
    expect(await preference(page)).toMatchObject({ semantic: 'off' });
    await expect(enableSemanticButton(ui.host)).toBeVisible();
    await sleep(1500); // Watch for a delayed start after the first post-reload query.
    expect(workers.length).toBe(started);
    expect(page.workers()).toHaveLength(0);
    expect(hub.log.slice(requests)).toEqual([]);
    await resume();
  });
}

for (const surface of ['landing', 'dialog', 'page']) {
  test(`S2.1 each replacement toggle receives focus (${surface})`, async ({ page, hub }) => {
    const ui = await open(page, surface);
    await ui.input.fill(QUERY);
    const enable = enableSemanticButton(ui.host);
    const stop = keywordButton(ui.host);
    const weight = hub.hold(WEIGHTS[0]);
    try {
      await enable.click();
      await expect(stop).toBeFocused();
    } finally {
      weight.release();
    }
    await ready(ui);
    await stop.click();
    await expect(enable).toBeFocused();
  });
}

test('S2.2 one Escape after enabling closes the ready dialog and focuses its opener', async ({ page, hub }) => {
  const ui = await open(page, 'dialog');
  await enableForQuery(ui);
  await page.keyboard.press('Escape');
  await expect(ui.dialog).toBeHidden();
  await expect(ui.trigger).toBeFocused();
});

test('S2.3 one Escape from the body closes the dialog', async ({ page, hub }) => {
  const ui = await open(page, 'dialog');
  await expect(ui.input).toBeFocused();
  await ui.input.blur();
  await expect(page.locator('body')).toBeFocused();
  await page.keyboard.press('Escape');
  await expect(ui.dialog).toBeHidden();
});

for (const surface of ['landing', 'page']) {
  test(`S2.4 Escape during composition (${surface})`, async ({ page, hub }) => {
    const ui = await open(page, surface);
    await ui.input.fill(QUERY);
    const before = await stableSnapshot(ui.listbox);
    await ui.input.focus();
    await ui.input.dispatchEvent('compositionstart');
    await ui.input.dispatchEvent('keydown', { key: 'Escape', code: 'Escape', isComposing: true });
    await expect(ui.input).toBeFocused();
    await expect(ui.input).toHaveValue(QUERY);
    expect(await snapshot(ui.listbox)).toEqual(before);
    await ui.input.dispatchEvent('compositionend');
    if (surface === 'landing') {
      await page.keyboard.press('Escape');
      await expect(ui.input).toHaveValue('');
    }
  });
}

// Keep every observable loading message, including a size note replaced before the next poll.
async function recordLoading(ui) {
  return ui.host.evaluateHandle((host) => {
    const samples = [];
    function sample() {
      if (!['loading', 'pending'].includes(host.dataset.state)) return;
      const visible = (el) => el.checkVisibility({ visibilityProperty: true }) && el.getClientRects().length;
      const status = [...host.querySelectorAll('[role="status"]')].filter(visible).map((el) => el.innerText).join(' ');
      const progress = [...host.querySelectorAll('progress')].filter(visible);
      samples.push({ state: host.dataset.state, status, progressVisible: progress.length > 0,
        determinate: progress.some((el) => el.hasAttribute('value')) });
    }
    const observer = new MutationObserver(sample);
    observer.observe(host, { subtree: true, attributes: true, childList: true, characterData: true });
    sample();
    return samples;
  });
}

const mbCount = /([\d.,]+)\s+of\s+([\d.,]+)\s+MB\b/i;
for (const loaded of [false, true]) {
  test(`S3.1 network load shows the weight size and progress (loaded=${loaded})`, async ({ page, site, hub }) => {
    // The ONNX tensor references the first 2048 bytes. Padding changes the transfer size only.
    const sizeMB = loaded ? 3 : 2;
    const firstChunk = 1024 * 1024;
    const data = Buffer.alloc(sizeMB * firstChunk);
    readFileSync(path.join(TINY_MODEL, WEIGHTS[1])).copy(data);
    hub.serve(WEIGHTS[1], data);
    const partial = deferred();
    const finish = deferred();
    const pathname = '/__fixture/' + WEIGHTS[1];
    site.state.overlays.set(pathname, { async stream(res) {
      res.writeHead(200, { 'content-type': 'application/octet-stream', 'content-length': data.length,
        'access-control-allow-origin': '*', 'cache-control': 'no-store' });
      res.write(data.subarray(0, firstChunk));
      partial.resolve();
      await finish.promise;
      res.end(data.subarray(firstChunk));
    } });
    hub.redirectDownload(WEIGHTS[1], site.origin + pathname);
    if (loaded) {
      await page.addInitScript(() => {
        localStorage.setItem('diffct-search', JSON.stringify({ semantic: 'on', loaded: true }));
      });
    }
    const first = hub.hold('*');
    const ui = await open(page, 'landing');
    const samples = await recordLoading(ui);
    try {
      await ui.input.focus();
      if (!loaded) await enableSemanticButton(ui.host).click();
      await Promise.race([first.seen, partial.promise]);
      await expect(ui.host.locator('progress:visible')).toBeVisible();
      if (!loaded) await expect.poll(() => statusText(ui.host)).toContain('MB');
      if (weightDownloads(hub).every((n) => n === 0)) {
        expect((await samples.jsonValue()).filter((s) => mbCount.test(s.status))).toEqual([]);
      }
      first.release();
      await partial.promise;
      // The server cannot send byte 1048577 before the visitor sees the count.
      // Both decimal and binary MB round to these integers.
      await expect.poll(async () => {
        const count = (await statusText(ui.host)).match(mbCount);
        return count?.slice(1).map((n) => Math.round(Number(n.replace(',', '.'))));
      }).toEqual([1, sizeMB]);
    } finally {
      first.release();
      finish.resolve();
    }
    await ready(ui);
    const loading = await samples.jsonValue();
    expect(loading.filter((s) => s.state === 'loading'
      && (!s.progressVisible || (!loaded && !s.status.includes('MB'))))).toEqual([]);
  });
}

test('S3.2/S3.3 cached load stays indeterminate and excludes size probes from downloads', async ({ page, site, hub }) => {
  const ui = await open(page, 'landing');
  await enableForQuery(ui);
  await expect.poll(() => preference(page)).toMatchObject({ loaded: true });
  const before = weightDownloads(hub);
  for (const count of before) expect(count).toBeGreaterThan(0);
  const pipeline = site.gate('pipeline', () => true);
  const session = site.gate('session', () => true);
  await page.reload();
  const samples = await recordLoading(ui);
  try {
    await ui.input.focus();
    for (const gate of [pipeline, session]) {
      await gate.seen;
      await expect.poll(() => statusText(ui.host)).toContain('Loading');
      const progress = ui.host.locator('progress:visible');
      await expect(progress).toBeVisible();
      expect(await progress.getAttribute('value')).toBeNull();
      gate.release();
    }
  } finally {
    pipeline.release();
    session.release();
  }
  await ready(ui);
  const loading = await samples.jsonValue();
  expect(loading.length).toBeGreaterThan(0);
  expect(loading.filter((s) => !s.status.includes('Loading') || s.status.includes('MB')
    || !s.progressVisible || s.determinate)).toEqual([]);
  expect(weightDownloads(hub)).toEqual(before);
});

test('S3.3 a one-byte probe and a full request count as one download', async ({ page, hub }) => {
  await open(page, 'landing');
  const file = WEIGHTS[0];
  const url = new URL(`/__fixture/resolve/main/${file}`, page.url()).href;
  await page.route(url, (route) => hub.handle(route));
  const probeSize = await page.evaluate(async (url) => {
    const r = await fetch(url, { headers: { Range: 'bytes=0-0' } });
    return (await r.arrayBuffer()).byteLength;
  }, url);
  expect(probeSize).toBe(1);
  expect(hub.count(file)).toBe(1);
  expect(hub.downloads(file)).toBe(0);
  const fullSize = await page.evaluate(async (url) => (await (await fetch(url)).arrayBuffer()).byteLength, url);
  expect(fullSize).toBeGreaterThan(1);
  expect(hub.downloads(file)).toBe(1);
});

test('S4.1/S4.2 rejected weight writes still give semantic results and record loaded false', async ({ page, site, hub }) => {
  site.state.control.rejectWeightWrites = true;
  const ui = await open(page, 'landing');
  await enableForQuery(ui);
  expect([...new Set(site.probes('rejected-write').map((p) => p.params.file))].sort()).toEqual(WEIGHTS);
  const status = await statusText(ui.host);
  expect.soft(status).toContain('did not keep the model');
  expect.soft(status).not.toMatch(/\bkeyword\b/i);
  expect(await preference(page)).toMatchObject({ semantic: 'on', loaded: false });
});

test('S4.3 after rejected writes only the first query starts another download', async ({ page, site, hub }) => {
  site.state.control.rejectWeightWrites = true;
  const workers = trackWorkers(page);
  const ui = await open(page, 'landing');
  await enableForQuery(ui);
  const before = weightDownloads(hub);
  const started = workers.length;
  const finished = indexRequests(page, 'requestfinished');
  await page.reload();
  await ui.input.focus();
  await expect.poll(() => [...new Set(finished)].sort()).toEqual(INDEX_FILES);
  await sleep(1500); // Observe focus without typing after the index is available.
  expect(workers.length).toBe(started);
  expect(weightDownloads(hub)).toEqual(before);
  const weight = hub.hold(WEIGHTS[1]);
  const samples = await recordLoading(ui);
  try {
    await ui.input.fill(QUERY);
    await weight.seen;
    await expect.poll(() => statusText(ui.host)).toContain('MB');
  } finally {
    weight.release();
  }
  await ready(ui);
  await expect(semanticTag(ui).first()).toBeVisible();
  expect(workers.length).toBeGreaterThan(started);
  for (const [i, count] of weightDownloads(hub).entries()) expect(count).toBeGreaterThan(before[i]);
  expect((await samples.jsonValue()).filter((s) => /one time/i.test(s.status))).toEqual([]);
});

test('S4.4 a stored model records loaded true', async ({ page, hub }) => {
  const ui = await open(page, 'landing');
  await enableForQuery(ui);
  await expect.poll(() => preference(page)).toMatchObject({ semantic: 'on', loaded: true });
});

async function checkFromClick(button, verify) {
  await expect(button).toBeVisible();
  const click = await button.page().evaluateHandle(() => ({
    time: new Promise((resolve) => document.addEventListener('click', () => resolve(Date.now()),
      { capture: true, once: true })),
  }));
  await Promise.all([
    click.evaluate((event) => event.time).then((time) => {
      const timeout = time + 2000 - Date.now();
      expect(timeout, 'time remaining since the click in tab A').toBeGreaterThan(0);
      return verify({ timeout });
    }),
    button.click(),
  ]);
}

for (const surface of ['landing', 'page', 'dialog']) {
  test(`S5.1/S5.2 a second tab follows both toggles within two seconds (${surface})`, async ({ page, context, hub }) => {
    const a = await open(page, 'landing');
    await enableForQuery(a);
    const second = await context.newPage();
    const workers = trackWorkers(second);
    const b = await open(second, surface);
    await b.input.fill(QUERY);
    await expect(semanticTag(b).first()).toBeVisible({ timeout: 30_000 });
    expect(second.workers()).toHaveLength(1);
    if (surface === 'dialog') {
      await b.input.press('Escape');
      await expect(b.dialog).toBeHidden();
    }
    if (surface === 'page') await expect(dialogUI(second).host).toBeAttached();
    const hosts = await second.locator('.srch-host').all();
    expect(hosts.length).toBeGreaterThan(0);
    for (const host of hosts) {
      await expect(keywordButton(host, true)).toHaveCount(1);
      await expect(enableSemanticButton(host, true)).toHaveCount(0);
    }

    await checkFromClick(keywordButton(a.host), (off) => Promise.all([
      ...hosts.flatMap((host) => [
        expect(host).toHaveAttribute('data-state', 'off', off),
        expect(enableSemanticButton(host, true)).toHaveCount(1, off),
      ]),
      ...(surface === 'dialog' ? [] : [expect(enableSemanticButton(b.host)).toBeVisible(off)]),
      expect.poll(() => second.workers().length, off).toBe(0),
    ]));
    if (surface === 'dialog') {
      await b.trigger.click();
      await expect(enableSemanticButton(b.host)).toBeVisible();
      await b.input.press('Escape');
      await expect(b.dialog).toBeHidden();
    }
    const started = workers.length;
    await checkFromClick(enableSemanticButton(a.host), (on) => Promise.all([
      ...hosts.flatMap((host) => [
        expect(host).toHaveAttribute('data-state', /^(idle|loading|pending|ready)$/, on),
        expect(keywordButton(host, true)).toHaveCount(1, on),
        expect(enableSemanticButton(host, true)).toHaveCount(0, on),
      ]),
      ...(surface === 'dialog' ? [] : [expect(keywordButton(b.host)).toBeVisible(on)]),
    ]));
    await sleep(2000); // Leave the receiving tab untouched for the propagation window.
    expect(workers.length).toBe(started);
    if (surface === 'dialog') {
      await b.trigger.click();
      await expect(keywordButton(b.host)).toBeVisible();
    }
    await b.input.fill('cone beam');
    await expect(semanticTag(b).first()).toBeVisible({ timeout: 30_000 });
    expect(workers.length).toBeGreaterThan(started);
    await second.close();
  });
}

const INDEX_FILES = ['search-chunks.json', 'search-meta.json', 'search-vectors.bin'];
function indexRequests(page, event = 'request') {
  const files = [];
  page.context().on(event, (request) => {
    const name = new URL(request.url()).pathname.split('/').pop();
    if (INDEX_FILES.includes(name)) files.push(name);
  });
  return files;
}

for (const visitor of ['fresh', 'returning']) {
  test(`S6.1/S6.2 landing stays unfocused and idle for 1.5 seconds (${visitor})`, async ({ page, hub }) => {
    if (visitor === 'returning') {
      await page.addInitScript(() => {
        localStorage.setItem('diffct-search', JSON.stringify({ semantic: 'on', loaded: true }));
      });
    }
    const files = indexRequests(page);
    const workers = trackWorkers(page);
    const ui = await open(page, 'landing');
    expect(await ui.input.getAttribute('autofocus')).toBeNull();
    await expect(ui.input).not.toBeFocused();
    await sleep(1500);
    await expect(ui.input).not.toBeFocused();
    expect(files).toEqual([]);
    expect(workers).toHaveLength(0);
  });
}

test('S6.3 direct focus loads the index for a fresh visitor', async ({ page, hub }) => {
  const files = indexRequests(page);
  const ui = await open(page, 'landing');
  await expect(ui.input).toHaveAttribute('role', 'combobox');
  expect(files).toEqual([]);
  await ui.input.focus();
  await expect.poll(() => [...new Set(files)].sort()).toEqual(INDEX_FILES);
});

test('S6.3 the landing shortcut focuses the input and loads the index and cached model', async ({ page, hub }) => {
  const ui = await open(page, 'landing');
  await enableForQuery(ui);
  await expect.poll(() => preference(page)).toMatchObject({ semantic: 'on', loaded: true });
  const files = indexRequests(page);
  const workers = trackWorkers(page);
  await page.reload();
  await expect(ui.input).toHaveAttribute('role', 'combobox');
  expect(files).toEqual([]);
  expect(workers).toHaveLength(0);
  await page.keyboard.press('ControlOrMeta+k');
  await expect(ui.input).toBeFocused();
  await expect.poll(() => [...new Set(files)].sort()).toEqual(INDEX_FILES);
  await ready(ui);
  expect(workers).toHaveLength(1);
});

test.describe('S7 dialog scrolling in Chromium', () => {
  test.use({ viewport: { width: 900, height: 330 } });
  test.skip(({ browserName }) => browserName !== 'chromium', 'S7 specifies Chromium');

  async function overflowingResults(page) {
    await page.goto('/quickstart.html');
    // A downward wheel must have room to move the background page.
    expect(await page.evaluate(() => document.scrollingElement.scrollHeight - innerHeight - scrollY)).toBeGreaterThan(1);
    const ui = dialogUI(page);
    await page.keyboard.press('ControlOrMeta+k');
    await expect(ui.dialog).toBeVisible();
    await ui.input.fill('reconstruction');
    const options = ui.host.getByRole('option');
    await expect(options.first()).toBeVisible();
    const last = options.last();
    // Find the scroll container by its rendered geometry, independent of theme markup.
    const handle = await last.evaluateHandle((option) => {
      for (let el = option.parentElement; el && el !== document.body; el = el.parentElement) {
        if (el.scrollHeight > el.clientHeight + 1 && /^(auto|scroll|overlay)$/.test(getComputedStyle(el).overflowY)) return el;
      }
      return null;
    });
    const panel = handle.asElement();
    expect(panel, 'the results overflow a scrollable panel').toBeTruthy();
    return { panel, last, dialog: ui.dialog };
  }

  async function wheelToEnd(page, panel) {
    const point = await panel.evaluate((el) => {
      const r = el.getBoundingClientRect();
      return { x: (r.left + r.right) / 2, y: (Math.max(0, r.top) + Math.min(innerHeight, r.bottom)) / 2 };
    });
    await page.mouse.move(point.x, point.y);
    await page.mouse.wheel(0, await panel.evaluate((el) => el.scrollHeight));
    await expect.poll(() => panel.evaluate((el) => el.scrollHeight - el.clientHeight - el.scrollTop)).toBeLessThanOrEqual(1);
  }

  async function backdropPoint(dialog) {
    return dialog.evaluate((el) => {
      const r = el.getBoundingClientRect();
      const points = [
        [r.left / 2, innerHeight / 2], [(innerWidth + r.right) / 2, innerHeight / 2],
        [innerWidth / 2, r.top / 2], [innerWidth / 2, (innerHeight + r.bottom) / 2],
      ];
      for (const point of points) {
        const [x, y] = point.map(Math.floor);
        if (x < 0 || y < 0 || x >= innerWidth || y >= innerHeight) continue;
        if (x >= r.left && x < r.right && y >= r.top && y < r.bottom) continue;
        const hit = document.elementFromPoint(x, y);
        // A native ::backdrop retargets the wheel to the dialog itself.
        if (hit && (hit === el || !el.contains(hit))) return { x, y };
      }
      throw new Error('No backdrop point outside the dialog');
    });
  }

  async function finalWheel(page, panel, target) {
    const event = await panel.evaluateHandle((el) => ({
      settled: new Promise((resolve) => {
        window.addEventListener('wheel', (e) => {
          const insidePanel = e.composedPath().includes(el);
          let previous = scrollY;
          let since = performance.now();
          function frame(now) {
            if (previous !== scrollY) { previous = scrollY; since = now; }
            if (now - since >= 150) resolve({ insidePanel, y: scrollY });
            else requestAnimationFrame(frame);
          }
          requestAnimationFrame(frame);
        }, { once: true, capture: true, passive: true });
      }),
    }));
    await page.mouse.wheel(0, 600);
    const result = await event.evaluate((o) => o.settled);
    expect(result.insidePanel).toBe(target === 'panel end');
    return result.y;
  }

  for (const target of ['panel end', 'backdrop']) {
    test(`S7 wheel over the ${target} keeps the page in place`, async ({ page, hub }) => {
      const { panel, dialog } = await overflowingResults(page);
      const initial = await page.evaluate(() => scrollY);
      if (target === 'panel end') {
        await wheelToEnd(page, panel);
        expect(await page.evaluate(() => scrollY)).toBe(initial);
      } else {
        const point = await backdropPoint(dialog);
        await page.mouse.move(point.x, point.y);
      }
      expect(await finalWheel(page, panel, target)).toBe(initial);
    });
  }

  test('S7 the panel bottom and final result fit the short viewport', async ({ page, hub }) => {
    await page.setViewportSize({ width: 900, height: 260 });
    const { panel, last } = await overflowingResults(page);
    expect(await panel.evaluate((el) => el.getBoundingClientRect().bottom <= innerHeight)).toBe(true);
    await panel.evaluate((el, option) => {
      const bottom = el.getBoundingClientRect().top + el.clientTop + el.clientHeight;
      el.scrollTop += option.getBoundingClientRect().bottom - bottom;
    }, await last.elementHandle());
    await expect(last).toBeInViewport();
    expect(await last.evaluate((el) => el.getBoundingClientRect().bottom <= innerHeight + 1)).toBe(true);
  });
});
