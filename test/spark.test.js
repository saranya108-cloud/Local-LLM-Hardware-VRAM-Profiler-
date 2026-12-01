import assert from 'node:assert/strict';
import test from 'node:test';
import { calculateProfile, CPU_OFFLOAD_DISABLED } from '../src/calculations.js';
import { HARDWARE } from '../src/data/hardware.js';
import { budgetExceedsDecimalReference, calculateSparkPlacement } from '../src/spark.js';

const evenProfile = { weights: 100, kv: 40, attentionScratch: 0, baselineOverheadGB: 2 };
const oddProfile = { weights: 100, kv: 20, attentionScratch: 5, baselineOverheadGB: 2 };

function evaluate(mode, budgets, overrides = {}) {
  return calculateSparkPlacement({
    mode, budgets, profile: evenProfile, layers: 4, batchSize: 3, architecture: 'dense', ...overrides,
  });
}

test('Spark lists published specifications separately from its usable-budget assumption', () => {
  const spark = HARDWARE.find(({ id }) => id === 'dgx-spark');
  assert.equal(spark.physicalMemoryGB, 128);
  assert.equal(spark.bandwidth, 273);
  assert.equal(spark.vram, 100);
  assert.equal(spark.kind, 'unified');
});

test('a split places one instance across two independent memory budgets', () => {
  const even = evaluate('split', [100, 100]);
  assert.equal(even.fits, true);
  assert.deepEqual(even.nodes.map(({ total, layers }) => [total, layers]), [[72, 2], [72, 2]]);
  assert.equal(even.fittingStreams, 3);

  const asymmetric = evaluate('split', [71, 100]);
  assert.equal(asymmetric.fits, false);
  assert.deepEqual(asymmetric.nodes.map(({ remaining, fits }) => [remaining, fits]), [[-1, false], [28, true]]);
  assert.equal(asymmetric.fittingStreams, 0);
});

test('replicas hold full components and serve independent batches on each fitting node', () => {
  for (const [budgets, expectedCount] of [[[100, 100], 0], [[142, 141], 1], [[142, 142], 2]]) {
    const replicated = evaluate('replicas', budgets);
    assert.equal(replicated.fittingReplicas, expectedCount);
    assert.equal(replicated.fittingStreams, expectedCount * 3);
    assert.deepEqual(replicated.nodes.map(({ total }) => total), [142, 142]);
  }
});

test('odd layers scale weights, cache and scratch, with the full baseline per node', () => {
  const odd = evaluate('split', [100, 100], { layers: 5, profile: oddProfile });
  assert.deepEqual(odd.nodes.map(({ layers, weights, kv, attentionScratch, baselineOverheadGB, total }) =>
    [layers, weights, kv, attentionScratch, baselineOverheadGB, total]),
  [[3, 60, 12, 3, 2, 77], [2, 40, 8, 2, 2, 52]]);

  const flash = evaluate('split', [100, 100], { layers: 5, profile: { ...oddProfile, attentionScratch: 0 } });
  assert.deepEqual(flash.nodes.map(({ total }) => total), [74, 50]);

  const replicas = evaluate('replicas', [100, 100], { layers: 5, profile: oddProfile });
  assert.deepEqual(replicas.nodes.map(({ total }) => total), [127, 127]);
});

test('single Spark matches the resident one-device calculation at the usable budget', () => {
  const capacityGB = 100;
  const profile = calculateProfile({
    arch: { params: 70.6, layers: 80, kvHeads: 8, headDim: 128 },
    bitsPerWeight: 4.85, kvBytesPerElement: 2, context: 16384, batchSize: 3,
    flashAttention: false, capacityGB, bandwidthGBPerSecond: 273, cpuOffloadMode: CPU_OFFLOAD_DISABLED,
  });
  const single = evaluate('single', [capacityGB], { profile, layers: 80 });
  assert.equal(single.nodes.length, 1);
  assert.equal(single.nodes[0].total, profile.total);
  assert.equal(single.nodes[0].remaining, profile.remaining);
  assert.equal(single.nodes[0].fits, profile.fits);
});

test('invalid inputs and unsupported splits withhold fit', () => {
  const invalid = evaluate('split', [100, null]);
  const unsupported = evaluate('split', [100, 100], { architecture: 'unsupported' });
  const tooFewLayers = evaluate('split', [100, 100], { layers: 1 });
  for (const result of [invalid, unsupported, tooFewLayers]) {
    assert.equal(result.fits, null);
    assert.equal(result.nodes.length, 0);
    assert.ok(result.reason);
  }
  assert.equal(evaluate('split', [100, 100], { architecture: 'unknown' }).fits, true);
  assert.equal(evaluate('replicas', [150, 150], { architecture: 'unsupported' }).fittingReplicas, 2);
});

test('fit is evaluated before formatting and a single run ignores Node B', () => {
  assert.equal(evaluate('split', [71.9999, 72]).fits, false);
  assert.equal(evaluate('single', [142, null]).fits, true);
});

test('the warning uses an explicitly decimal physical-memory reference without clamping a budget', () => {
  assert.equal(budgetExceedsDecimalReference(119, 128), false);
  assert.equal(budgetExceedsDecimalReference(120, 128), true);
  assert.equal(budgetExceedsDecimalReference(500, 128), true);
  assert.equal(evaluate('single', [120]).nodes[0].budget, 120);
});
