import {
  test, expect, landingUI, dialogUI, searchPageUI, enableSemanticButton,
  snapshot, stableSnapshot, statusText, trackWorkers, sleep,
} from './harness.mjs';

const QUERY = 'fan beam';
const WEIGHTS = ['onnx/model_quantized.onnx', 'onnx/model_quantized.onnx_data'];
const keywordButton = (host) => host.getByRole('button', { name: 'Keyword only', exact: true });
const semanticTag = (ui) => ui.host.getByRole('option').getByText(/^(Semantic|Both)$/);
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
    await ui.input.focus();
    await expect(ui.host).toHaveAttribute('data-state', 'idle');
    await expect(keywordButton(ui.host)).toBeVisible();
    await expect.poll(() => statusText(ui.host)).toContain('Semantic search is on.');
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
    const pageBox = await open(page, surface === 'landing' ? 'landing' : 'page');
    const dialog = dialogUI(page);
    const ui = surface === 'dialog' ? dialog : pageBox;
    if (surface === 'dialog') await dialog.trigger.click();
    await ui.input.fill(QUERY);
    const keyword = await stableSnapshot(ui.listbox);
    await enableForQuery(ui);
    const downloaded = weightDownloads(hub);
    for (const count of downloaded) expect(count).toBeGreaterThan(0);

    await keywordButton(ui.host).click();
    // A direct snapshot catches results left behind until a later query or debounce.
    expect(await snapshot(ui.listbox)).toEqual(keyword);
    expect(await semanticTag(ui).count()).toBe(0);
    expect(await preference(page)).toMatchObject({ semantic: 'off' });
    await expect(pageBox.host).toHaveAttribute('data-state', 'off');
    if (surface !== 'landing') await expect(dialog.host).toHaveAttribute('data-state', 'off');
    await expect(enableSemanticButton(ui.host)).toBeVisible();
    await expect.poll(() => page.workers().length).toBe(0);

    async function resume(box) {
      const beforeResume = workers.length;
      await enableSemanticButton(box.host).click();
      await expect(semanticTag(box).first()).toBeVisible({ timeout: 30_000 });
      await ready(box);
      expect(await box.input.inputValue()).toBe(QUERY);
      expect(workers.length - beforeResume).toBe(1);
      expect(weightDownloads(hub)).toEqual(downloaded);
    }
    await resume(ui);

    await keywordButton(ui.host).click();
    const requests = hub.log.length;
    const started = workers.length;
    await page.reload();
    await pageBox.input.fill(QUERY);
    expect(await stableSnapshot(pageBox.listbox)).not.toEqual([]);
    expect(await preference(page)).toMatchObject({ semantic: 'off' });
    await expect(enableSemanticButton(pageBox.host)).toBeVisible();
    await sleep(1500); // Watch for a delayed start after the first post-reload query.
    expect(workers.length).toBe(started);
    expect(page.workers()).toHaveLength(0);
    expect(hub.log.slice(requests)).toEqual([]);
    await resume(pageBox);
  });
}

test('S1.2e disabling in the dialog also removes semantic results from the page box', async ({ page, hub }) => {
  const box = await open(page, 'page');
  const pageQuery = 'cone beam';
  await box.input.fill(pageQuery);
  const keyword = await stableSnapshot(box.listbox);
  await enableForQuery(box, pageQuery);
  const dialog = dialogUI(page);
  await dialog.trigger.click();
  await dialog.input.fill(QUERY);
  await expect(semanticTag(dialog).first()).toBeVisible();
  await ready(dialog);
  await keywordButton(dialog.host).click();
  await expect(box.host).toHaveAttribute('data-state', 'off');
  await page.mouse.click(5, 5);
  await expect(dialog.dialog).toBeHidden();
  await box.input.focus();
  await expect(enableSemanticButton(box.host)).toBeVisible();
  await expect(box.input).toHaveValue(pageQuery);
  expect(await snapshot(box.listbox)).toEqual(keyword);
});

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

for (const surface of ['landing', 'dialog']) {
  test(`S2.4 Escape during and after composition (${surface})`, async ({ page, hub }) => {
    const ui = await open(page, surface);
    await ui.input.fill(QUERY);
    const before = await stableSnapshot(ui.listbox);
    await ui.input.dispatchEvent('compositionstart');
    await ui.input.dispatchEvent('keydown', { key: 'Escape', code: 'Escape', isComposing: true });
    if (surface === 'dialog') await expect(ui.dialog).toBeVisible();
    await expect(ui.input).toBeFocused();
    await expect(ui.input).toHaveValue(QUERY);
    expect(await snapshot(ui.listbox)).toEqual(before);
    await ui.input.dispatchEvent('compositionend');
    await page.keyboard.press('Escape');
    if (surface === 'landing') await expect(ui.input).toHaveValue('');
    else await expect(ui.dialog).toBeHidden();
  });
}

// Keep every observable loading message, including a size note replaced before the next poll.
async function recordLoading(ui) {
  return ui.host.evaluateHandle((host) => {
    const samples = [];
    function sample() {
      if (!['loading', 'pending'].includes(host.dataset.state)) return;
      const status = [...host.querySelectorAll('[role="status"]')].map((el) => el.textContent).join(' ');
      const determinate = [...host.querySelectorAll('progress[value]')].some((el) => el.checkVisibility());
      samples.push({ status, determinate });
    }
    const observer = new MutationObserver(sample);
    observer.observe(host, { subtree: true, attributes: true, childList: true, characterData: true });
    sample();
    return samples;
  });
}

test('S3.1 network load shows a size note, progress bar and byte count in MB', async ({ page, hub }) => {
  const ui = await open(page, 'landing');
  const firstDownload = hub.hold('*');
  const samples = await recordLoading(ui);
  try {
    await ui.input.focus();
    await enableSemanticButton(ui.host).click();
    await firstDownload.seen;
    await expect(ui.host.locator('progress:visible')).toBeVisible();
    await expect.poll(() => statusText(ui.host)).toContain('MB');
  } finally {
    firstDownload.release();
  }
  await ready(ui);
  const messages = (await samples.jsonValue()).map((s) => s.status);
  expect(messages.some((s) => /[\d.,]+\s+of\s+[\d.,]+\s+MB\b/i.test(s)), JSON.stringify(messages)).toBe(true);
});

test('S3.2/S3.3 cached load stays indeterminate and excludes size probes from downloads', async ({ page, site, hub }) => {
  const ui = await open(page, 'landing');
  await enableForQuery(ui);
  await expect.poll(() => preference(page)).toMatchObject({ loaded: true });
  const before = weightDownloads(hub);
  for (const count of before) expect(count).toBeGreaterThan(0);
  const gate = site.gate('pipeline', () => true);
  await page.reload();
  const samples = await recordLoading(ui);
  try {
    await ui.input.focus();
    await gate.seen;
    await expect.poll(() => statusText(ui.host)).toContain('Loading');
    const progress = ui.host.locator('progress:visible');
    await expect(progress).toBeVisible();
    expect(await progress.getAttribute('value')).toBeNull();
  } finally {
    gate.release();
  }
  await ready(ui);
  const loading = await samples.jsonValue();
  expect(loading.length).toBeGreaterThan(0);
  expect(loading.filter((s) => s.status.includes('MB') || s.determinate)).toEqual([]);
  expect(weightDownloads(hub)).toEqual(before);
});

test('S4.1/S4.2 rejected weight writes still give semantic results and record loaded false', async ({ page, site, hub }) => {
  site.state.control.rejectWeightWrites = true;
  const ui = await open(page, 'landing');
  await enableForQuery(ui);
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
  await page.reload();
  await ui.input.focus();
  await sleep(1500); // Observe focus without typing.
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

for (const surface of ['landing', 'page', 'dialog']) {
  test(`S5.1/S5.2 a second tab follows both toggles within two seconds (${surface})`, async ({ page, context, hub }) => {
    const a = await open(page, 'landing');
    await enableForQuery(a);
    const second = await context.newPage();
    const workers = trackWorkers(second);
    const pageBox = await open(second, surface === 'landing' ? 'landing' : 'page');
    const dialog = dialogUI(second);
    const boxes = surface === 'landing' ? [pageBox] : [pageBox, dialog];
    const b = surface === 'dialog' ? dialog : pageBox;
    if (surface === 'dialog') await dialog.trigger.click();
    await b.input.fill(QUERY);
    await expect(semanticTag(b).first()).toBeVisible({ timeout: 30_000 });
    expect(second.workers()).toHaveLength(1);

    // Run the assertions concurrently so a second host cannot get an extra two seconds.
    const deadline = { timeout: 2000 };
    await keywordButton(a.host).click();
    await Promise.all([
      ...boxes.map((box) => expect(box.host).toHaveAttribute('data-state', 'off', deadline)),
      expect(enableSemanticButton(b.host)).toBeVisible(deadline),
      expect.poll(() => second.workers().length, deadline).toBe(0),
    ]);
    const started = workers.length;
    await enableSemanticButton(a.host).click();
    await Promise.all([
      ...boxes.map((box) => expect(box.host).toHaveAttribute('data-state', /^(idle|loading|pending|ready)$/, deadline)),
      expect(keywordButton(b.host)).toBeVisible(deadline),
      expect(enableSemanticButton(b.host)).toHaveCount(0, deadline),
    ]);
    await sleep(2000); // Leave the receiving tab untouched for the propagation window.
    expect(workers.length).toBe(started);
    await b.input.fill('cone beam');
    await expect(semanticTag(b).first()).toBeVisible({ timeout: 30_000 });
    expect(workers.length).toBeGreaterThan(started);
    await second.close();
  });
}

const INDEX_FILES = ['search-chunks.json', 'search-meta.json', 'search-vectors.bin'];
function indexRequests(page) {
  const files = [];
  page.context().on('request', (request) => {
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
    return { panel, last };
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

  for (const target of ['panel end', 'backdrop']) {
    test(`S7 wheel over the ${target} keeps the page in place`, async ({ page, hub }) => {
      const { panel } = await overflowingResults(page);
      const initial = await page.evaluate(() => scrollY);
      if (target === 'panel end') {
        await wheelToEnd(page, panel);
        expect(await page.evaluate(() => scrollY)).toBe(initial);
      } else {
        await page.mouse.move(5, 5);
      }
      await page.mouse.wheel(0, 600);
      await sleep(250); // Wheel delivery and default scrolling are asynchronous.
      expect(await page.evaluate(() => scrollY)).toBe(initial);
    });
  }

  test('S7 the panel bottom and final result fit the short viewport', async ({ page, hub }) => {
    const { panel, last } = await overflowingResults(page);
    expect(await panel.evaluate((el) => el.getBoundingClientRect().bottom <= innerHeight)).toBe(true);
    await wheelToEnd(page, panel);
    await expect(last).toBeInViewport();
    expect(await last.evaluate((el) => el.getBoundingClientRect().bottom <= innerHeight + 1)).toBe(true);
  });
});
