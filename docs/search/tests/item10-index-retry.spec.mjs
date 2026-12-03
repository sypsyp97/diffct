import {
  test, expect, deferred, enableSemanticButton, landingUI, reference, sleep, snapshot, statusText,
} from './harness.mjs';

const META = '/_static/search-meta.json';
const CHUNKS = '/_static/search-chunks.json';
const VECTORS = '/_static/search-vectors.bin';
const INDEX_PATHS = [META, CHUNKS, VECTORS];
const UNAVAILABLE = 'The search index is not available. Use the page search below.';
const FIRST = 'fan beam';
const NEXT = 'cone beam geometry';
const LATEST = 'parallel projector gradient';
const LATER = 'iterative reconstruction';

async function openWithIndexFailure(page, { file, failure = 503, failureCount = 1, beforeContinue }) {
  const requests = [];
  const releaseFailure = deferred();
  let failures = 0;
  await page.clock.install();
  await page.route((url) => INDEX_PATHS.includes(url.pathname), async (route) => {
    const pathname = new URL(route.request().url()).pathname;
    requests.push(pathname);
    if (pathname === file && failures < failureCount) {
      failures += 1;
      await releaseFailure.promise;
      if (failure === 'abort') return route.abort('internetdisconnected');
      return route.fulfill({ status: failure, body: 'simulated index failure' });
    }
    await beforeContinue?.(pathname);
    return route.continue();
  });

  await page.goto('/index.html');
  const ui = landingUI(page);
  try {
    await expect(ui.input).toHaveAttribute('role', 'combobox');
    await ui.input.fill(FIRST);
    // Let the first query reach the search while the failed response is still pending.
    await page.clock.runFor(1000);
  } finally {
    releaseFailure.resolve();
  }
  await expect.poll(() => statusText(ui.host)).toContain(UNAVAILABLE);
  expect(requests, 'the simulated failure reached the search page').toContain(file);
  return { ui, requests };
}

async function expectRetry(requests, file) {
  await expect.poll(() => requests.filter((path) => path === file).length, {
    message: `the search requests ${file} again after the user action`,
  }).toBeGreaterThan(1);
}

async function expectResults(ui, expected) {
  await expect.poll(() => snapshot(ui.listbox)).toEqual(expected);
  await expect.poll(() => statusText(ui.host)).not.toContain(UNAVAILABLE);
}

async function expectNoNewIndexRequests(page, requests, before, message) {
  await page.clock.runFor(1000);
  await sleep(500); // Allow the browser's network events to reach the route handler.
  expect(requests, message).toEqual(before);
}

async function expectLoadedIndexReused(page, ui, requests, expected) {
  const afterLoad = [...requests];
  await ui.input.blur();
  await ui.input.focus();
  await expect(ui.input).toBeFocused();
  await expectNoNewIndexRequests(page, requests, afterLoad, 'index requests after refocusing without typing');

  await ui.input.fill(LATER);
  await expectResults(ui, expected);
  await expectNoNewIndexRequests(page, requests, afterLoad, 'index requests after changing the focused input');
}

for (const file of INDEX_PATHS) {
  for (const [failure, label] of [[503, 'HTTP 503'], ['abort', 'network abort']]) {
    test(`S1/S2: ${label} on ${file} recovers on a changed query`, async ({ browser, page, site }) => {
      const expected = await reference(browser, site, NEXT, 'keyword');
      const { ui, requests } = await openWithIndexFailure(page, { file, failure });

      await expect(ui.input).toBeFocused();
      await ui.input.fill(NEXT);
      await expectRetry(requests, file);
      await expectResults(ui, expected);
    });
  }
}

test('S2/S3: idle after a failure, then recover by refocusing with the same query', async ({ browser, page, site }) => {
  const expected = await reference(browser, site, FIRST, 'keyword');
  const { ui, requests } = await openWithIndexFailure(page, { file: CHUNKS });
  const atFailure = [...requests];

  await sleep(5000);
  expect(requests, 'index requests during five seconds of inactivity').toEqual(atFailure);
  expect(requests.filter((file) => file === CHUNKS)).toHaveLength(1);

  await ui.input.blur();
  await expect(ui.input).not.toBeFocused();
  await expectNoNewIndexRequests(page, requests, atFailure, 'index requests after blurring without refocusing');

  await ui.input.focus();
  await expect(ui.input).toHaveValue(FIRST);
  await expectRetry(requests, CHUNKS);
  await expectResults(ui, expected);
});

test('S2/S3: another changed query retries after two failed index loads', async ({ browser, page, site }) => {
  const expected = await reference(browser, site, LATEST, 'keyword');
  const { ui, requests } = await openWithIndexFailure(page, { file: CHUNKS, failureCount: 2 });
  const chunkRequests = () => requests.filter((file) => file === CHUNKS);
  const atFirstFailure = [...requests];
  await expectNoNewIndexRequests(page, requests, atFirstFailure, 'index requests after the first failure');
  expect(chunkRequests()).toHaveLength(1);

  await expect(ui.input).toBeFocused();
  const [secondFailure] = await Promise.all([
    page.waitForResponse((response) => new URL(response.url()).pathname === CHUNKS && response.status() === 503, {
      timeout: 15_000,
    }),
    ui.input.fill(NEXT),
  ]);
  await secondFailure.finished();
  await expect.poll(() => statusText(ui.host)).toContain(UNAVAILABLE);
  expect(chunkRequests()).toHaveLength(2);
  const atSecondFailure = [...requests];
  await expectNoNewIndexRequests(page, requests, atSecondFailure, 'index requests after the second failure');

  await expect(ui.input).toBeFocused();
  await ui.input.fill(LATEST);
  await expectResults(ui, expected);
  expect(chunkRequests(), 'the latest query uses the third index attempt').toHaveLength(3);
});

test('S3/S4: queries share the first index load and reuse it after it succeeds', async ({ browser, page, site }) => {
  const latestExpected = await reference(browser, site, LATEST, 'keyword');
  const laterExpected = await reference(browser, site, LATER, 'keyword');
  const releaseLoad = deferred();
  const requests = [];
  await page.clock.install();
  await page.route((url) => INDEX_PATHS.includes(url.pathname), async (route) => {
    requests.push(new URL(route.request().url()).pathname);
    await releaseLoad.promise;
    return route.continue();
  });

  const ui = landingUI(page);
  try {
    await page.goto('/index.html');
    await expect(ui.input).toHaveAttribute('role', 'combobox');
    await ui.input.fill(FIRST);
    await expect.poll(() => requests.length, { message: 'the first index load is in flight' }).toBeGreaterThan(0);
    for (const query of ['multi GPU', LATEST]) {
      await ui.input.fill(query);
      await page.clock.runFor(1000);
    }
  } finally {
    releaseLoad.resolve();
  }
  await expectResults(ui, latestExpected);
  expect([...requests].sort(), 'each index file is requested once during the first load').toEqual([...INDEX_PATHS].sort());
  await expectLoadedIndexReused(page, ui, requests, laterExpected);
});

test('S3/S4: queries share a pending retry and reuse the loaded index', async ({ browser, page, site }) => {
  const latestExpected = await reference(browser, site, LATEST, 'keyword');
  const laterExpected = await reference(browser, site, LATER, 'keyword');
  const releaseRetry = deferred();
  let holdRetry = false;
  const { ui, requests } = await openWithIndexFailure(page, {
    file: META,
    beforeContinue: () => holdRetry ? releaseRetry.promise : undefined,
  });
  const beforeRetry = requests.length;

  holdRetry = true;
  try {
    await ui.input.fill(NEXT);
    await expect.poll(() => requests.length, { message: 'the retry is in flight' }).toBeGreaterThan(beforeRetry);
    for (const query of ['multi GPU', LATEST]) {
      await ui.input.fill(query);
      await page.clock.runFor(1000);
    }
  } finally {
    releaseRetry.resolve();
  }
  await expectResults(ui, latestExpected);
  const retryRequests = requests.slice(beforeRetry);
  expect(retryRequests).toContain(META);
  expect(retryRequests, 'each index file is requested at most once in the retry').toEqual([...new Set(retryRequests)]);

  await expectLoadedIndexReused(page, ui, requests, laterExpected);
});

test.describe('with semantic search enabled', () => {
  test.use({ semanticSearch: true });

  test('S5: an index retry starts the model and the next query gets semantic results', async ({ browser, page, site, hub }) => {
    const query = LATEST;
    const keyword = await reference(browser, site, query, 'keyword');
    const semantic = await reference(browser, site, query, 'semantic');
    expect(semantic, 'the reference distinguishes semantic results from keyword results').not.toEqual(keyword);
    site.reset();

    const releaseRetry = deferred();
    let holdRetry = false;
    const { ui, requests } = await openWithIndexFailure(page, {
      file: VECTORS,
      failure: 'abort',
      beforeContinue: () => holdRetry ? releaseRetry.promise : undefined,
    });
    const pipelinesAtFailure = site.probes('pipeline').length;
    const sessionsAtFailure = site.probes('session').length;

    holdRetry = true;
    try {
      await ui.input.fill(NEXT);
      await expectRetry(requests, VECTORS);
      await page.clock.runFor(1000);
      await sleep(2000); // Keep the index pending while the worker could send probes.
      expect(site.probes('pipeline').length, 'model starts while the index retry is held').toBe(pipelinesAtFailure);
      expect(site.probes('session').length, 'model sessions while the index retry is held').toBe(sessionsAtFailure);
    } finally {
      releaseRetry.resolve();
    }
    await expect.poll(() => site.probes('pipeline').length, {
      timeout: 30_000, message: 'the model starts after the index retry is released',
    }).toBeGreaterThan(pipelinesAtFailure);
    await expect.poll(() => site.probes('session').length, {
      timeout: 30_000, message: 'the model creates a session after the index retry is released',
    }).toBeGreaterThan(sessionsAtFailure);

    const embedsBeforeQuery = site.probes('embed').length;
    await ui.input.fill(query);
    await expect.poll(() => site.probes('embed').slice(embedsBeforeQuery)
      .some(({ params }) => params.text.endsWith(query)), {
      timeout: 30_000, message: 'the new session embeds the next query',
    }).toBe(true);
    await expectResults(ui, semantic);
  });

  test('S5: an index retry on focus starts the model before the next query', async ({ browser, page, site, hub }) => {
    const query = LATEST;
    const keyword = await reference(browser, site, query, 'keyword');
    const semantic = await reference(browser, site, query, 'semantic');
    expect(semantic, 'the reference distinguishes semantic results from keyword results').not.toEqual(keyword);
    site.reset();

    const releaseVectors = deferred();
    let holdVectors = false;
    const { ui, requests } = await openWithIndexFailure(page, {
      file: VECTORS,
      failure: 'abort',
      beforeContinue: (file) => holdVectors && file === VECTORS ? releaseVectors.promise : undefined,
    });
    const atFailure = [...requests];
    await ui.input.blur();
    await expect(ui.input).not.toBeFocused();
    await expectNoNewIndexRequests(page, requests, atFailure, 'index requests after blur and before focus');

    holdVectors = true;
    try {
      await ui.input.focus();
      await expect(ui.input).toBeFocused();
      await expect(ui.input).toHaveValue(FIRST);
      await expectRetry(requests, VECTORS);
      await page.clock.runFor(1000);
      await sleep(2000); // Keep the vector response pending while the worker could send probes.
      expect(site.probes('pipeline'), 'model starts before the index is available').toHaveLength(0);
    } finally {
      releaseVectors.resolve();
    }
    await expect.poll(() => statusText(ui.host)).not.toContain(UNAVAILABLE);
    await expect.poll(() => site.probes('session').length, {
      timeout: 30_000, message: 'refocusing starts the model after the index loads and before the next query',
    }).toBeGreaterThan(0);

    const embedsBeforeQuery = site.probes('embed').length;
    await ui.input.fill(query);
    await expect.poll(() => site.probes('embed').slice(embedsBeforeQuery)
      .some(({ params }) => params.text.endsWith(query)), {
      timeout: 30_000, message: 'the model started on focus embeds the next query',
    }).toBe(true);
    await expectResults(ui, semantic);
  });

  test('S7: index recovery respects the visitor switching to keyword only', async ({ browser, page, site, hub }) => {
    const keyword = await reference(browser, site, NEXT, 'keyword');
    const releaseFailure = deferred();
    let vectorRequests = 0;
    await page.route((url) => url.pathname === VECTORS, async (route) => {
      vectorRequests += 1;
      if (vectorRequests > 1) return route.continue();
      await releaseFailure.promise;
      return route.fulfill({ status: 503, body: 'simulated index failure' });
    });

    const ui = landingUI(page);
    const keywordOnly = ui.host.getByRole('button', { name: 'Keyword only', exact: true });
    const modelProbeCounts = () => ({
      pipeline: site.probes('pipeline').length,
      session: site.probes('session').length,
    });
    let probesAtTurnOff;
    try {
      await page.goto('/index.html');
      await expect(ui.input).toHaveAttribute('role', 'combobox');
      await ui.input.fill(FIRST);
      await expect.poll(() => vectorRequests, { message: 'the first index load is in flight' }).toBe(1);

      probesAtTurnOff = modelProbeCounts();
      await keywordOnly.click();
      await expect(enableSemanticButton(ui.host)).toBeVisible();
      // Refocus while the first load is pending so the changed query triggers recovery.
      await ui.input.focus();
    } finally {
      releaseFailure.resolve();
    }

    await expect.poll(() => statusText(ui.host)).toContain(UNAVAILABLE);
    await expect(ui.input).toBeFocused();
    await ui.input.fill(NEXT);
    await expect.poll(() => vectorRequests, { message: 'the changed query requests the index again' }).toBe(2);
    await expectResults(ui, keyword);

    await sleep(2000); // Allow a delayed model start to report its probes.
    await expect(enableSemanticButton(ui.host)).toBeVisible();
    await expect(keywordOnly).toBeHidden();
    expect(modelProbeCounts(), 'model probes after choosing keyword only').toEqual(probesAtTurnOff);
  });
});
