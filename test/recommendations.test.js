import test from 'node:test';
import assert from 'node:assert/strict';
import * as engine from '../src/calculations.js';

const inputs = {
  arch: { params: 8, layers: 32, kvHeads: 8, headDim: 128 },
  bitsPerWeight: 4.85,
  kvBytesPerElement: 2,
  context: 16384,
  batchSize: 1,
  flashAttention: false,
  capacityGB: 24,
  bandwidthGBPerSecond: 1008,
};

test('the recommended 14B minimum plan fits when applied with Flash Attention off', () => {
  const planInputs = {
    ...inputs,
    arch: { ...inputs.arch, params: 14.8, layers: 48 },
    bitsPerWeight: 3.44,
    kvBytesPerElement: 0.5,
    capacityGB: 12,
  };
  const result = engine.largestFittingChoice(planInputs, 'context', [2048, 4096, 8192, 16384, 32768, 65536, 98304, 131072]);
  assert.equal(result.value, 32768);
  assert.ok(Math.abs(result.profile.total - 10.48732424) < 0.000001);
  assert.equal(result.profile.fits, true);
  assert.equal(engine.calculateProfile({ ...planInputs, context: 65536 }).fits, false);
});

test('the concurrency limit includes per-stream attention scratch', () => {
  const choices = Array.from({ length: 64 }, (_, i) => i + 1);
  const result = engine.largestFittingChoice(inputs, 'batchSize', choices);
  assert.equal(result.value, 6);
  assert.equal(engine.calculateProfile({ ...inputs, batchSize: 7 }).fits, false);
  assert.equal(engine.largestFittingChoice({ ...inputs, capacityGB: 4 }, 'batchSize', choices), null);
});

test('concurrent streams must be integers', () => {
  assert.throws(() => engine.calculateProfile({ ...inputs, batchSize: 1.5 }), RangeError);
});

test('spill advice requires a separate host pool and a compatible format and backend', async () => {
  const { spillRestriction } = await import('../src/assumptions.js');
  assert.match(spillRestriction('unified', 'gguf', 'weights-if-kv-fits'), /shared memory/i);
  assert.match(spillRestriction('gpu', 'exl2', 'weights-if-kv-fits'), /EXL2/);
  assert.match(spillRestriction('gpu', 'gguf', 'disabled'), /backend/i);
  assert.equal(spillRestriction('gpu', 'gguf', 'weights-if-kv-fits'), null);
});
