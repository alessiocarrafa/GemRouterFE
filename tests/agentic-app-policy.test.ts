import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { test } from 'node:test';

import { AppStore } from '../src/store/appStore.js';

test('app store persists, updates and removes agentic grants; invalid policies are rejected', async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'gemrouter-agentic-apps-'));
  try {
    const file = path.join(dir, 'apps.json');
    const store = new AppStore(file);
    const base = { name: 'a', allowedOrigins: ['*'], allowedModels: [], sessionNamespace: 'a', rateLimitPerMinute: 0, maxConcurrency: 1 };
    const { record } = store.create({ ...base, agentic: { enabled: true, providers: ['vllm'], toolAllowlist: ['read_*'], codexBridge: false } });
    assert.deepEqual(record.agentic, { enabled: true, providers: ['vllm'], toolAllowlist: ['read_*'], codexBridge: false, messagesSurface: false });
    assert.equal(new AppStore(file).findById(record.id)?.agentic?.providers[0], 'vllm', 'persisted');
    store.update(record.id, { agentic: { enabled: true, providers: ['gemini-api'], messagesSurface: true } });
    assert.deepEqual(store.findById(record.id)?.agentic?.providers, ['gemini-api']);
    store.update(record.id, { name: 'renamed' });
    assert.equal(store.findById(record.id)?.agentic?.messagesSurface, true, 'unrelated updates keep the grant');
    store.update(record.id, { agentic: null });
    assert.equal(store.findById(record.id)?.agentic, undefined);
    assert.throws(() => store.create({ ...base, agentic: { enabled: 1 } }));
    assert.equal(store.create({ ...base, name: 'b' }).record.agentic, undefined, 'no grant by default');
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
