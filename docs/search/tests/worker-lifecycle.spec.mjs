import { test, expect, trackWorkers } from './harness.mjs';

const WORKER_URL = '/_static/search-worker.js';
const MODULE_URL = '/_static/search/transformers.min.js';
const LOAD = {
  type: 'load',
  meta: { model: 'fixture/text-model', revision: 'test-revision', dtype: 'fp32' },
};
const RELEASE = { type: 'fixture:release' };
const embed = (id, text) => ({ type: 'embed', id, text });
const barrier = (id) => ({ type: 'fixture:barrier', id });

function transformersStub(settings) {
  return `
    const { device, failAt, holdAt = failAt, download } = ${JSON.stringify(settings)};
    Object.defineProperty(self.navigator, 'gpu', {
      value: device === 'webgpu' ? { requestAdapter: async () => ({}) } : undefined,
    });
    let release;
    const gate = new Promise((resolve) => { release = resolve; });
    self.addEventListener('message', async ({ data }) => {
      if (data.type === 'fixture:release') release();
      if (data.type !== 'fixture:barrier') return;
      // Join any pending import from an earlier load before acknowledging the queue.
      await import(import.meta.url);
      setTimeout(() => self.postMessage(data), 0);
    });

    function rejectOperation(stage) {
      self.postMessage({ type: 'fixture:secondary-rejection' });
      void Promise.reject(new Error('fixture secondary ' + stage + ' rejection'));
      throw new Error('fixture ' + device + ' ' + stage + ' failed');
    }

    export const env = {
      fetch: async () => new Response('fixture weights'),
      backends: { onnx: { wasm: {} } },
      cacheKey: 'worker-lifecycle-fixture',
    };
    export const AutoConfig = { from_pretrained: () => ({}) };
    export async function pipeline(_task, model, options) {
      self.postMessage({ type: 'fixture:pipeline', device: options.device });
      if (holdAt === 'load') await gate;
      if (failAt === 'load' && options.device === device) rejectOperation('load');
      if (download) await env.fetch('https://huggingface.co/' + model + '/resolve/main/onnx/model.onnx');
      return async (text) => {
        self.postMessage({ type: 'fixture:embed', text });
        if (holdAt === 'embed' && text === 'first') await gate;
        if (failAt === 'embed' && options.device === device) rejectOperation('embed');
        return { dims: [1, 2], data: [text.length, 1] };
      };
    }
  `;
}

async function openWorker(page, site, settings) {
  const workers = trackWorkers(page);
  site.state.overlays.set('/worker-lifecycle.html', {
    type: 'text/html', body: '<!doctype html><title>Worker lifecycle</title>',
  });
  site.state.overlays.set(MODULE_URL, { type: 'text/javascript', body: transformersStub(settings) });
  await page.goto('/worker-lifecycle.html');
  await page.evaluate((url) => {
    const worker = new Worker(url, { type: 'module' });
    const messages = [];
    worker.addEventListener('message', ({ data }) => {
      messages.push(data.type === 'vector'
        ? { ...data, vector: Array.from(data.vector), float32: data.vector instanceof Float32Array }
        : data);
    });
    worker.addEventListener('error', (event) => {
      messages.push({ type: 'fixture:worker-error', message: event.message });
    });
    window.workerFixture = { worker, messages };
  }, WORKER_URL);

  const messages = () => page.evaluate(() => window.workerFixture.messages);
  return {
    messages,
    send: (...requests) => page.evaluate((batch) => {
      for (const request of batch) window.workerFixture.worker.postMessage(request);
    }, requests),
    waitFor: async (message) => {
      await expect.poll(messages).toContainEqual(message);
    },
    waitForClose: async () => {
      await expect.poll(() => workers.map(({ url, closed }) => ({ url, closed }))).toEqual([
        { url: new URL(WORKER_URL, site.origin).href, closed: true },
      ]);
    },
  };
}

const pipeline = (device) => ({ type: 'fixture:pipeline', device });
const extract = (text) => ({ type: 'fixture:embed', text });
const ready = (backend, stored = true) => ({ type: 'ready', backend, stored });
const vector = (id, length) => ({ type: 'vector', id, vector: [length, 1], float32: true });
const fallback = { type: 'fallback' };

async function expectTerminal(worker, before, terminal) {
  const queued = barrier('before-failure');
  const duplicate = { ...LOAD, forceWasm: true };
  await worker.send(embed(2, 'queued'), duplicate, queued);
  await worker.waitFor(queued);
  // Post follow-ups in the same page task that releases the held operation.
  await worker.send(RELEASE, embed(3, 'follow-up'), duplicate);
  await worker.waitFor(terminal);
  await worker.waitForClose();
  expect(await worker.messages()).toEqual([
    ...before, queued, { type: 'fixture:secondary-rejection' }, terminal,
  ]);
}

test('WebGPU load failure emits one fallback and closes the worker', async ({ page, site }) => {
  const worker = await openWorker(page, site, { device: 'webgpu', failAt: 'load' });
  await worker.send(LOAD);
  await worker.waitFor(pipeline('webgpu'));
  await expectTerminal(worker, [pipeline('webgpu')], fallback);
});

test('WebGPU embed failure closes before queued or later queries can run', async ({ page, site }) => {
  const worker = await openWorker(page, site, { device: 'webgpu', failAt: 'embed' });
  await worker.send(LOAD);
  await worker.waitFor(ready('WebGPU'));
  await worker.send(embed(1, 'first'));
  await worker.waitFor(extract('first'));
  await expectTerminal(worker, [pipeline('webgpu'), ready('WebGPU'), extract('first')], fallback);
});

test('duplicate loads during loading and ready start only one pipeline', async ({ page, site }) => {
  const worker = await openWorker(page, site, { device: 'webgpu', holdAt: 'load' });
  await worker.send(LOAD);
  await worker.waitFor(pipeline('webgpu'));
  await worker.send({ ...LOAD, forceWasm: true }, barrier('loading'));
  await worker.waitFor(barrier('loading'));
  expect(await worker.messages()).toEqual([pipeline('webgpu'), barrier('loading')]);

  await worker.send(RELEASE);
  await worker.waitFor(ready('WebGPU'));
  await worker.send({ ...LOAD, forceWasm: true }, barrier('ready'));
  await worker.waitFor(barrier('ready'));
  expect(await worker.messages()).toEqual([
    pipeline('webgpu'), barrier('loading'), ready('WebGPU'), barrier('ready'),
  ]);
});

test('fatal WASM load failure reports one error and closes the worker', async ({ page, site }) => {
  const worker = await openWorker(page, site, { device: 'wasm', failAt: 'load' });
  await worker.send({ ...LOAD, forceWasm: true });
  await worker.waitFor(pipeline('wasm'));
  await expectTerminal(worker, [pipeline('wasm')], {
    type: 'error', message: 'Error: fixture wasm load failed',
  });
});

test('fatal WASM embed failure reports one error despite a late rejection', async ({ page, site }) => {
  const worker = await openWorker(page, site, { device: 'wasm', failAt: 'embed' });
  await worker.send({ ...LOAD, forceWasm: true });
  await worker.waitFor(ready('WASM'));
  await worker.send(embed(1, 'first'));
  await worker.waitFor(extract('first'));
  await expectTerminal(worker, [pipeline('wasm'), ready('WASM'), extract('first')], {
    type: 'error', message: 'Error: fixture wasm embed failed',
  });
});

for (const [device, backend, download] of [['webgpu', 'WebGPU', false], ['wasm', 'WASM', true]]) {
  test(`${backend} ignores a load while draining and embeds only the latest waiting query`, async ({ page, site }) => {
    const worker = await openWorker(page, site, { device, holdAt: 'embed', download });
    await worker.send({ ...LOAD, forceWasm: device === 'wasm' });
    await worker.waitFor(ready(backend, !download));
    await worker.send(embed(1, 'first'));
    await worker.waitFor(extract('first'));
    await worker.send(
      { ...LOAD, forceWasm: true }, embed(2, 'replaced'), embed(3, 'latest'), barrier('draining'),
    );
    await worker.waitFor(barrier('draining'));
    await worker.send(RELEASE);
    await worker.waitFor(vector(3, 6));
    await worker.send(embed(4, 'next'));
    await worker.waitFor(vector(4, 4));
    const loadMessages = [pipeline(device)];
    if (download) loadMessages.push({ type: 'download' });
    expect(await worker.messages()).toEqual([
      ...loadMessages, ready(backend, !download), extract('first'), barrier('draining'),
      vector(1, 5), extract('latest'), vector(3, 6), extract('next'), vector(4, 4),
    ]);
  });
}
