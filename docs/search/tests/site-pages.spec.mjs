import fs from 'node:fs';
import path from 'node:path';
import { test, expect, sleep } from './harness.mjs';

const viewports = [{ width: 1440, height: 900 }, { width: 390, height: 844 }];
const namedImagePages = ['performance.html', 'clinical_helical_example.html', 'walnut_example.html'];

function documentPages(root) {
  // Sphinx also ships theme templates as .html assets under _static.
  return fs.readdirSync(root, { recursive: true }).filter((file) =>
    file.endsWith('.html') && !/^_(static|images|downloads|sources)\//.test(file)).sort();
}

function imagePages(root) {
  const candidates = documentPages(root).filter((file) =>
    fs.readFileSync(path.join(root, file), 'utf8').includes('_images/'));
  return [...new Set([...namedImagePages, ...candidates])];
}

async function openPage(page, file) {
  const response = await page.goto('/' + file);
  expect(response?.ok(), file).toBe(true);
}

async function articleImages(page, file) {
  await openPage(page, file);
  const images = await page.locator('article img[src]').evaluateAll((nodes) =>
    nodes.flatMap((img, index) => {
      const url = new URL(img.src);
      if (url.origin !== location.origin || !url.pathname.startsWith('/_images/')) return [];
      return [{
        index, pathname: decodeURIComponent(url.pathname),
        width: img.getAttribute('width'), height: img.getAttribute('height'),
        priority: img.getAttribute('fetchpriority'), loading: img.getAttribute('loading'),
      }];
    }));
  if (namedImagePages.includes(file)) expect(images.length, file).toBeGreaterThan(0);
  return images;
}

function pngSize(root, pathname) {
  const header = Buffer.alloc(24);
  const file = fs.openSync(path.join(root, pathname), 'r');
  try {
    expect(fs.readSync(file, header, 0, header.length, 0), pathname).toBe(header.length);
  } finally {
    fs.closeSync(file);
  }
  expect(header.subarray(0, 8).toString('hex'), pathname).toBe('89504e470d0a1a0a');
  expect(header.toString('ascii', 12, 16), pathname).toBe('IHDR');
  return { width: header.readUInt32BE(16), height: header.readUInt32BE(20) };
}

test('P1.1 article image dimensions match PNG headers', async ({ page, site }) => {
  for (const file of imagePages(site.root)) {
    for (const img of await articleImages(page, file)) {
      const pixels = pngSize(site.root, img.pathname);
      for (const axis of ['width', 'height']) {
        const label = `${file} ${img.pathname} ${axis}`;
        expect(img[axis], label).toMatch(/^\d+$/);
        expect(Number(img[axis]), label).toBe(pixels[axis]);
      }
    }
  }
});

test('P1.2 first image has high priority and later images load lazily', async ({ page, site }) => {
  for (const file of imagePages(site.root)) {
    const images = await articleImages(page, file);
    for (const [index, img] of images.entries()) {
      const label = `${file} ${img.pathname}`;
      if (index === 0) {
        expect(img.priority?.toLowerCase(), label).toBe('high');
        expect(img.loading?.toLowerCase(), label).not.toBe('lazy');
      } else {
        expect(img.loading?.toLowerCase(), label).toBe('lazy');
      }
    }
  }
});

for (const viewport of viewports) {
  test(`P1.3 visible images fit the article at ${viewport.width}px`, async ({ page, site }) => {
    await page.setViewportSize(viewport);
    for (const file of imagePages(site.root)) {
      for (const img of await articleImages(page, file)) {
        const element = page.locator('article img[src]').nth(img.index);
        if (!await element.isVisible()) continue;
        await element.scrollIntoViewIfNeeded();
        const box = await element.evaluate(async (node) => {
          await node.decode();
          const { width, height } = node.getBoundingClientRect();
          const article = node.closest('article');
          const css = getComputedStyle(article);
          const insets = [css.paddingLeft, css.paddingRight, css.borderLeftWidth, css.borderRightWidth];
          const column = article.getBoundingClientRect().width - insets.reduce((n, v) => n + parseFloat(v), 0);
          return { width, height, column };
        });
        const pixels = pngSize(site.root, img.pathname);
        const label = `${file} ${img.pathname} at ${viewport.width}px`;
        const relativeRatio = (box.width / box.height) / (pixels.width / pixels.height);
        expect(Math.abs(relativeRatio - 1), label).toBeLessThanOrEqual(0.01);
        expect(box.width, label).toBeLessThanOrEqual(box.column);
      }
    }
  });
}

test('P1.4 dark mode displays the loaded dark chart', async ({ page, site }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await openPage(page, 'performance.html');
  const charts = page.locator('article img:visible');
  await expect.poll(() => charts.evaluateAll((images) => images.map((img) => ({
    name: new URL(img.currentSrc || img.src).pathname.split('/').pop(),
    loaded: img.complete && img.naturalWidth > 0 && img.naturalHeight > 0,
  })).filter(({ name }) => /^scaling_(dark|light)\.png$/.test(name)))).toEqual([
    { name: 'scaling_dark.png', loaded: true },
  ]);
});

async function layoutDuringLoad(page, site, file, viewport) {
  site.state.fileDelay = (pathname) => /\.png$|\/search-chunks\.json$/i.test(pathname) ? 300 : 0;
  await page.setViewportSize(viewport);
  await page.addInitScript(() => {
    if (!PerformanceObserver.supportedEntryTypes.includes('layout-shift')) {
      throw new Error('This browser does not report layout-shift entries');
    }
    const shifts = [];
    function collect(entries) {
      for (const entry of entries) {
        if (entry.hadRecentInput) continue;
        const sources = entry.sources.map(({ node, currentRect, previousRect }) => {
          const el = node?.nodeType === Node.ELEMENT_NODE ? node : node?.parentElement;
          return {
            searchResults: el?.id === 'search-results',
            pageFooter: el?.matches('body > footer, [role="contentinfo"]') ?? false,
            install: Boolean(el?.closest('section#install')),
            dy: Math.abs(currentRect.y - previousRect.y),
            node: el?.id || el?.tagName,
          };
        });
        shifts.push({ time: entry.startTime, value: entry.value, sources });
      }
    }
    const observer = new PerformanceObserver((list) => collect(list.getEntries()));
    observer.observe({ type: 'layout-shift', buffered: true });
    window.finishLayoutSample = async () => {
      const cutoff = performance.getEntriesByType('navigation')[0].loadEventEnd + 1500;
      await new Promise((resolve) => setTimeout(resolve, Math.max(0, cutoff - performance.now())));
      collect(observer.takeRecords());
      observer.disconnect();
      return shifts.filter((shift) => shift.time <= cutoff);
    };
  });
  await openPage(page, file);
  await page.waitForFunction(() => performance.getEntriesByType('navigation')[0].loadEventEnd > 0);
  const shifts = await page.evaluate(() => window.finishLayoutSample());
  // CLS is the largest session sum. A 1 s gap or a 5 s window starts a new session.
  let cls = 0, sum = 0, start = -Infinity, last = -Infinity;
  for (const { time, value } of shifts) {
    if (time - last >= 1000 || time - start >= 5000) {
      start = time;
      sum = 0;
    }
    sum += value;
    cls = Math.max(cls, sum);
    last = time;
  }
  expect.soft(cls, `${file} at ${viewport.width}px`).toBeLessThan(0.05);
  return shifts.flatMap((shift) => shift.sources);
}

for (const viewport of viewports) {
  test(`P2.1 search results and footer stay stable at ${viewport.width}px`, async ({ page, site }) => {
    const sources = await layoutDuringLoad(page, site, 'search.html?q=cone', viewport);
    await expect(page.locator('#search-results')).toBeAttached();
    await expect(page.getByRole('contentinfo').first()).toBeAttached();
    expect(sources.filter((s) => s.searchResults || s.pageFooter)).toEqual([]);
  });

  test(`P2.2 install content stays stable at ${viewport.width}px`, async ({ page, site }) => {
    const sources = await layoutDuringLoad(page, site, 'index.html', viewport);
    await expect(page.locator('section#install')).toBeAttached();
    expect(sources.filter((s) => s.install && s.dy > 4)).toEqual([]);
  });
}

const prosePages = ['index.html', 'examples.html', 'execution.html', 'changelog.html', 'installation.html'];
for (const file of prosePages) {
  test(`P3.1 description matches the first paragraph of ${file}`, async ({ page, site }) => {
    // Read the published prose before a search widget can insert its own paragraphs.
    const { contents, paragraph } = await page.evaluate((html) => {
      const doc = new DOMParser().parseFromString(html, 'text/html');
      return {
        contents: Array.from(doc.querySelectorAll('meta[name="description" i]'), (meta) => meta.content),
        paragraph: doc.querySelector('article p')?.textContent,
      };
    }, fs.readFileSync(path.join(site.root, file), 'utf8'));
    expect(contents).toHaveLength(1);
    expect([...contents[0]].length).toBeLessThanOrEqual(161);
    const collapse = (text) => text.replace(/\s+/g, ' ').trim();
    const description = collapse(contents[0]);
    expect(description.length).toBeGreaterThan(0);
    expect(paragraph).toBeTruthy();
    const prose = collapse(paragraph);
    if (description !== prose) {
      expect(description).toMatch(/…$/);
      const prefix = description.slice(0, -1);
      expect(prefix.length).toBeGreaterThan(0);
      expect(prefix.length).toBeLessThan(prose.length);
      expect(prose.startsWith(prefix)).toBe(true);
    }
  });
}

test('P3.2 the home description opens with the project statement', async ({ page, site }) => {
  await openPage(page, 'index.html');
  await expect(page.locator('meta[name="description" i]')).toHaveAttribute('content',
    /^diffct provides differentiable projectors/);
});

function prefetchPaths(site) {
  return site.state.requests.filter(({ headers }) => /prefetch/i.test(headers['sec-purpose'] || ''))
    .map(({ path }) => path);
}

test.describe('Chromium document prefetch', () => {
  test.skip(({ browserName }) => browserName !== 'chromium', 'Speculation rules require Chromium');
  test.use({ viewport: viewports[0] });

  test('P4.1 every page has one valid prefetch rules script', async ({ page, site }) => {
    // Read each document at load, including pages that immediately redirect elsewhere.
    const reports = new Map();
    await page.exposeFunction('reportRules', (pathname, scripts) => { reports.set(pathname, scripts); });
    await page.addInitScript(() => {
      document.addEventListener('DOMContentLoaded', () => {
        window.addEventListener('load', () => {
          const scripts = document.querySelectorAll('script[type="speculationrules"]');
          window.reportRules(location.pathname, Array.from(scripts, (s) => s.textContent));
        }, { once: true });
      }, { once: true });
    });
    for (const file of documentPages(site.root)) {
      const pathname = '/' + file;
      await page.goto(pathname, { waitUntil: 'commit' });
      await expect.poll(() => reports.has(pathname), { message: file }).toBe(true);
      const scripts = reports.get(pathname);
      expect(scripts, file).toHaveLength(1);
      const rules = JSON.parse(scripts[0]);
      expect(Array.isArray(rules?.prefetch), file).toBe(true);
    }
  });

  test('P4.2 idle pointer makes no prefetch request', async ({ page, site }) => {
    await openPage(page, 'index.html');
    await sleep(800);
    expect(prefetchPaths(site)).toEqual([]);
  });

  test('P4.3 resting on Examples prefetches and serves the navigation', async ({ page, site }) => {
    await openPage(page, 'index.html');
    const link = page.locator('header').getByRole('link', { name: 'Examples', exact: true });
    expect(prefetchPaths(site)).toEqual([]);
    await link.hover();
    // Wait for arrival and observe the whole rest interval to catch a second request.
    const [atOneSecond] = await Promise.all([
      sleep(1000).then(() => prefetchPaths(site)),
      expect.poll(() => prefetchPaths(site), { intervals: [50] }).toContain('/examples.html'),
    ]);
    expect(atOneSecond).toEqual(['/examples.html']);
    await link.click();
    await expect(page).toHaveURL(site.origin + '/examples.html');
    expect(await page.evaluate(() => performance.getEntriesByType('navigation')[0].deliveryType))
      .toBe('navigational-prefetch');
  });

  test('P4.4 resting on llms.txt makes no prefetch request', async ({ page, site }) => {
    await openPage(page, 'index.html');
    await page.getByRole('link', { name: 'llms.txt', exact: true }).hover();
    await sleep(1000);
    expect(prefetchPaths(site)).toEqual([]);
  });

  test('P4.5 resting on a query link makes no prefetch request', async ({ page, site }) => {
    // Give the query link the same placement and markup as the eligible link, before scripts run.
    const body = await page.evaluate((html) => {
      const doc = new DOMParser().parseFromString(html, 'text/html');
      const examples = doc.querySelector('header a[href$="examples.html"]');
      const link = examples.cloneNode(false);
      link.href = 'search.html?q=cone';
      link.textContent = 'Search for cone';
      examples.after(link);
      return '<!doctype html>' + doc.documentElement.outerHTML;
    }, fs.readFileSync(path.join(site.root, 'index.html'), 'utf8'));
    site.state.overlays.set('/index.html', { body, type: 'text/html; charset=utf-8' });
    await openPage(page, 'index.html');
    await page.getByRole('link', { name: 'Search for cone', exact: true }).hover();
    await sleep(1000);
    expect(prefetchPaths(site)).toEqual([]);
  });

  test('P4.6 page loads when speculation rules are unsupported', async ({ page, site }) => {
    const errors = [];
    page.on('pageerror', (err) => errors.push(err.message));
    await page.addInitScript(() => {
      const supports = HTMLScriptElement.supports.bind(HTMLScriptElement);
      HTMLScriptElement.supports = (type) => type !== 'speculationrules' && supports(type);
    });
    await openPage(page, 'index.html');
    expect(await page.evaluate(() => HTMLScriptElement.supports('speculationrules'))).toBe(false);
    expect(errors).toEqual([]);
  });
});
