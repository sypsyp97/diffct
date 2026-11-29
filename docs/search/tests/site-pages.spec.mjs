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

async function articleImages(page, site, file, { rendered = false } = {}) {
  if (rendered) await openPage(page, file);
  const html = rendered ? null : fs.readFileSync(path.join(site.root, file), 'utf8');
  const images = await page.evaluate(({ html, pageURL }) => {
    const doc = html === null ? document : new DOMParser().parseFromString(html, 'text/html');
    const base = new URL(doc.querySelector('base[href]')?.getAttribute('href') ?? '', pageURL);
    return [...doc.querySelectorAll('article img[src]')].flatMap((img, index) => {
      const url = new URL(img.getAttribute('src'), base);
      if (url.origin !== new URL(pageURL).origin || !url.pathname.startsWith('/_images/')) return [];
      return [{
        index, pathname: decodeURIComponent(url.pathname),
        width: img.getAttribute('width'), height: img.getAttribute('height'),
        priority: img.getAttribute('fetchpriority'), loading: img.getAttribute('loading'),
      }];
    });
  }, { html, pageURL: new URL(file, site.origin).href });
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
  expect(header.subarray(0, 8).toString('hex'), `Unsupported image format (expected PNG): ${pathname}`)
    .toBe('89504e470d0a1a0a');
  expect(header.toString('ascii', 12, 16), pathname).toBe('IHDR');
  return { width: header.readUInt32BE(16), height: header.readUInt32BE(20) };
}

test('P1.1 article image dimensions match PNG headers', async ({ page, site }) => {
  for (const file of imagePages(site.root)) {
    for (const img of await articleImages(page, site, file)) {
      const pixels = pngSize(site.root, img.pathname);
      for (const axis of ['width', 'height']) {
        const label = `${file} ${img.pathname} ${axis}`;
        expect(img[axis] ?? '', label).toMatch(/^\d+$/);
        expect(Number(img[axis]), label).toBe(pixels[axis]);
      }
    }
  }
});

test('P1.2 first image has high priority and later images load lazily', async ({ page, site }) => {
  for (const file of imagePages(site.root)) {
    const images = await articleImages(page, site, file);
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
    const parser = await page.context().newPage();
    for (const file of imagePages(site.root)) {
      const html = fs.readFileSync(path.join(site.root, file), 'utf8');
      const redirects = await parser.evaluate((html) => {
        const doc = new DOMParser().parseFromString(html, 'text/html');
        return [...doc.querySelectorAll('meta[http-equiv="refresh" i]')]
          .some((meta) => /^\s*0\s*;\s*url\s*=/i.test(meta.content));
      }, html);
      if (redirects) {
        expect(namedImagePages, `${file} redirects`).not.toContain(file);
        continue;
      }
      for (const img of await articleImages(page, site, file, { rendered: true })) {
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
  const charts = page.locator('article :is(img.performance-chart, .performance-chart img):visible');
  await expect(charts).toHaveCount(1);
  await expect.poll(() => charts.evaluate((img) => img.complete && img.naturalWidth > 0 && img.naturalHeight > 0))
    .toBe(true);
  const reference = fs.readFileSync(new URL('../../assets/scaling_dark.png', import.meta.url), 'base64');
  const matchesDarkChart = await charts.evaluate(async (chart, reference) => {
    const dark = new Image();
    dark.src = 'data:image/png;base64,' + reference;
    await dark.decode();
    function pixels(img) {
      const canvas = document.createElement('canvas');
      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
      canvas.getContext('2d').drawImage(img, 0, 0);
      return canvas.toDataURL();
    }
    return pixels(chart) === pixels(dark);
  }, reference);
  expect(matchesDarkChart, 'visible performance chart matches the dark artwork').toBe(true);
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
            searchResults: node?.id === 'search-results',
            sourceNode: node,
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
    window.finishLayoutSample = async (footer) => {
      const cutoff = performance.getEntriesByType('navigation')[0].loadEventEnd + 1500;
      await new Promise((resolve) => setTimeout(resolve, Math.max(0, cutoff - performance.now())));
      collect(observer.takeRecords());
      observer.disconnect();
      return shifts.filter((shift) => shift.time <= cutoff).map((shift) => ({
        ...shift,
        sources: shift.sources.map(({ sourceNode, ...source }) =>
          ({ ...source, pageFooter: Boolean(footer) && sourceNode === footer })),
      }));
    };
  });
  await openPage(page, file);
  await page.waitForFunction(() => performance.getEntriesByType('navigation')[0].loadEventEnd > 0);
  const footer = file.startsWith('search.html') ? await page.getByRole('contentinfo').first().elementHandle() : null;
  const shifts = await page.evaluate((footer) => window.finishLayoutSample(footer), footer);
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
  const description = await page.evaluate((html) => new DOMParser().parseFromString(html, 'text/html')
    .querySelector('meta[name="description" i]')?.content, fs.readFileSync(path.join(site.root, 'index.html'), 'utf8'));
  expect(description ?? '', 'published home page description').toMatch(/^diffct provides differentiable projectors/);
});

function prefetchPaths(site, until = Infinity) {
  return site.state.requests.filter(({ headers, receivedAt }) =>
    receivedAt <= until && /prefetch/i.test(headers['sec-purpose'] || ''))
    .map(({ path }) => path);
}

const navRegion = 'header, [role="banner"], nav, [role="navigation"]';

function examplesLink(page) {
  return page.locator(navRegion).getByRole('link', { name: 'Examples', exact: true }).first();
}

async function restOnLink(site, link) {
  // Both processes run on the same host. Express monotonic timestamps relative to the common epoch.
  await link.evaluate((el) => {
    el.addEventListener('pointerenter', (event) => {
      window.restStartedAt = performance.timeOrigin + event.timeStamp;
    }, { once: true });
    window.restStartedAt = null;
  });
  await link.hover();
  const start = await link.evaluate(() => window.restStartedAt);
  expect(start, 'pointer entered the link').toEqual(expect.any(Number));
  expect(prefetchPaths(site, start)).toEqual([]);
  await sleep(1000);
  return prefetchPaths(site, start + 1000);
}

test.describe('Chromium document prefetch', () => {
  test.skip(({ browserName }) => browserName !== 'chromium', 'Speculation rules require Chromium');
  test.use({ viewport: viewports[0] });

  test('P4.1 every page has one valid prefetch rules script', async ({ page, site }) => {
    for (const file of documentPages(site.root)) {
      const scripts = await page.evaluate((html) => {
        const doc = new DOMParser().parseFromString(html, 'text/html');
        return Array.from(doc.querySelectorAll('script[type="speculationrules" i]'), (s) => s.textContent);
      }, fs.readFileSync(path.join(site.root, file), 'utf8'));
      expect(scripts, file).toHaveLength(1);
      const rules = JSON.parse(scripts[0]);
      expect(Array.isArray(rules?.prefetch), file).toBe(true);
    }
  });

  test('P4.2 idle pointer makes no prefetch request', async ({ page, site }) => {
    await openPage(page, 'index.html');
    const loadedAt = await page.evaluate(() =>
      performance.timeOrigin + performance.getEntriesByType('navigation')[0].loadEventEnd);
    await sleep(800);
    expect(prefetchPaths(site, loadedAt + 800)).toEqual([]);
  });

  test('P4.3 resting on Examples prefetches and serves the navigation', async ({ page, site }) => {
    await openPage(page, 'index.html');
    const link = examplesLink(page);
    expect(await restOnLink(site, link)).toEqual(['/examples.html']);
    await link.click();
    await expect(page).toHaveURL(site.origin + '/examples.html');
    expect(await page.evaluate(() => performance.getEntriesByType('navigation')[0].deliveryType))
      .toBe('navigational-prefetch');
  });

  test('P4.4 resting on llms.txt makes no prefetch request', async ({ page, site }) => {
    await openPage(page, 'index.html');
    const link = page.getByRole('link', { name: 'llms.txt', exact: true });
    expect(await link.evaluate((el) => el.href)).toBe(site.origin + '/llms.txt');
    expect(await restOnLink(site, link)).toEqual([]);
    expect(await restOnLink(site, examplesLink(page))).toEqual(['/examples.html']);
  });

  test('P4.5 resting on a query link makes no prefetch request', async ({ page, site }) => {
    // Give the query link the same placement and markup as the eligible link, before scripts run.
    const body = await page.evaluate(({ html, origin, navRegion }) => {
      const doc = new DOMParser().parseFromString(html, 'text/html');
      const pageURL = origin + '/index.html';
      const base = new URL(doc.querySelector('base[href]')?.getAttribute('href') ?? '', pageURL);
      const examples = [...doc.querySelectorAll(`:is(${navRegion}) a[href]`)].find((el) =>
        new URL(el.getAttribute('href'), base).href === origin + '/examples.html');
      if (!examples) throw new Error('No navigation link to examples.html on the home page');
      const link = examples.cloneNode(false);
      link.removeAttribute('id');
      link.removeAttribute('aria-label');
      link.removeAttribute('aria-labelledby');
      const query = 'search.html?q=cone';
      link.setAttribute('href', new URL(query, base).href === origin + '/' + query ? query : origin + '/' + query);
      link.textContent = 'Search for cone';
      examples.after(link);
      return '<!doctype html>' + doc.documentElement.outerHTML;
    }, { html: fs.readFileSync(path.join(site.root, 'index.html'), 'utf8'), origin: site.origin, navRegion });
    site.state.overlays.set('/index.html', { body, type: 'text/html; charset=utf-8' });
    await openPage(page, 'index.html');
    const query = page.getByRole('link', { name: 'Search for cone', exact: true });
    expect(await query.evaluate((el) => el.href)).toBe(site.origin + '/search.html?q=cone');
    expect(await restOnLink(site, query)).toEqual([]);
    expect(await restOnLink(site, examplesLink(page))).toEqual(['/examples.html']);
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

test.describe('First visit with the deferred theme script blocked', () => {
  test.use({ viewport: viewports[0], storageState: { cookies: [], origins: [] } });
  test.beforeEach(async ({ page }) => {
    await page.route((url) => url.pathname.endsWith('/pydata-sphinx-theme.js'), (route) => route.abort());
  });

  for (const file of ['installation.html', 'index.html']) {
    for (const scheme of ['dark', 'light']) {
      test(`P5.1 ${file} selects ${scheme} in auto mode`, async ({ page }) => {
        await page.emulateMedia({ colorScheme: scheme });
        await openPage(page, file);
        expect(await page.locator('html').evaluate((el) => [el.dataset.mode, el.dataset.theme]))
          .toEqual(['auto', scheme]);
      });

      test(`P5.3 ${file} shows one navigation logo in ${scheme}`, async ({ page }) => {
        await page.emulateMedia({ colorScheme: scheme });
        await openPage(page, file);
        expect(await page.locator(navRegion).locator('.navbar-brand img:visible').count()).toBe(1);
      });
    }

    test(`P5.2 ${file} has distinct nontransparent light and dark backgrounds`, async ({ page }) => {
      // Both navigations must start without a stored choice.
      await page.addInitScript(() => localStorage.clear());
      const colors = [];
      for (const scheme of ['dark', 'light']) {
        await page.emulateMedia({ colorScheme: scheme });
        await openPage(page, file);
        const color = await page.evaluate(() => getComputedStyle(document.body).backgroundColor);
        // Chromium serializes zero alpha with rgba(..., 0) or the modern color syntax (... / 0).
        expect.soft(color, `${file} ${scheme} background`)
          .not.toMatch(/^transparent$|^rgba\([^)]*,\s*0\)$|\/\s*0%?\)$/i);
        colors.push(color);
      }
      expect(colors[0]).not.toEqual(colors[1]);
    });

    test(`P5.5 ${file} honors stored light mode under a dark preference`, async ({ page }) => {
      await page.addInitScript(() => {
        localStorage.setItem('mode', 'light');
        localStorage.setItem('theme', 'light');
      });
      await page.emulateMedia({ colorScheme: 'dark' });
      await openPage(page, file);
      expect(await page.locator('html').getAttribute('data-theme')).toBe('light');
    });
  }

  for (const scheme of ['dark', 'light']) {
    for (const blockSearch of [false, true]) {
      test(`P5.4 index.html hides navigation search in ${scheme} with search-ui.js ${blockSearch ? 'blocked' : 'enabled'}`,
        async ({ page }) => {
          if (blockSearch) {
            await page.route((url) => url.pathname.endsWith('/search-ui.js'), (route) => route.abort());
          }
          await page.emulateMedia({ colorScheme: scheme });
          await openPage(page, 'index.html');
          const nav = page.locator(navRegion);
          const buttons = nav.getByRole('button', { name: /search/i, includeHidden: true })
            .or(nav.locator('button.search-button__button'));
          expect(await buttons.and(page.locator(':visible')).count()).toBe(0);
        });
    }
  }
});
