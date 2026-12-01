import { decimalGBToGiB } from './calculations.js';

export function budgetExceedsDecimalReference(budgetGiB, publishedGB) {
  return budgetGiB > decimalGBToGiB(publishedGB);
}

// Place components from calculateProfile in independent node memory pools.
export function calculateSparkPlacement({ mode, budgets, profile, layers, batchSize, architecture }) {
  const unavailable = (reason) => ({ fits: null, nodes: [], reason });
  const nodeBudgets = mode === 'single' ? budgets.slice(0, 1) : budgets.slice(0, 2);
  const expectedNodes = mode === 'single' ? 1 : 2;

  if (nodeBudgets.length !== expectedNodes || nodeBudgets.some((budget) => !Number.isFinite(budget) || budget <= 0)) {
    return unavailable('Enter a positive, finite usable budget for each node.');
  }

  const split = mode === 'split';
  if (split && architecture === 'unsupported') {
    return unavailable('This architecture is outside the uniform dense-layer approximation. Split fit is unavailable.');
  }
  if (split && (!Number.isInteger(layers) || layers < 2)) {
    return unavailable('A two-node split requires at least two whole layers.');
  }

  const firstLayers = Math.ceil(layers / 2);
  const nodes = nodeBudgets.map((budget, index) => {
    const placedLayers = split ? (index === 0 ? firstLayers : layers - firstLayers) : layers;
    const share = split ? placedLayers / layers : 1;
    const weights = profile.weights * share;
    const kv = profile.kv * share;
    const attentionScratch = profile.attentionScratch * share;
    const baselineOverheadGB = profile.baselineOverheadGB;
    const total = weights + kv + (baselineOverheadGB + attentionScratch);

    return {
      name: index === 0 ? 'Node A' : 'Node B',
      layers: placedLayers,
      weights,
      kv,
      attentionScratch,
      baselineOverheadGB,
      budget,
      total,
      remaining: budget - total,
      fits: total <= budget,
    };
  });
  const fittingNodes = nodes.filter((node) => node.fits).length;
  const fits = fittingNodes === nodes.length;

  return {
    nodes,
    fits,
    fittingReplicas: mode === 'replicas' ? fittingNodes : null,
    fittingStreams: (mode === 'replicas' ? fittingNodes : Number(fits)) * batchSize,
  };
}
