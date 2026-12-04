import React from 'react';
import { calculateProfile, decimalGBToGiB } from './calculations.js';
import { budgetExceedsDecimalReference, calculateSparkPlacement } from './spark.js';

const memory = (value) => {
  const magnitude = Math.abs(value);
  if (magnitude !== 0 && magnitude < 0.01) return `${value.toExponential(2)} GiB`;
  return `${value.toFixed(2)} GiB`;
};

const components = [
  ['Model weights', 'weights'],
  ['KV cache', 'kv'],
  ['Attention scratch', 'attentionScratch'],
  ['Fixed runtime baseline', 'baselineOverheadGB'],
  ['Total required', 'total'],
  ['Usable budget', 'budget'],
];

export function SparkBudgetInput({ id, value, onChange, physicalMemoryGB }) {
  const budget = Number(value);
  const invalid = !Number.isFinite(budget) || budget <= 0;
  const aboveReference = budgetExceedsDecimalReference(budget, physicalMemoryGB);
  const message = invalid
    ? 'Enter a positive, finite budget.'
    : aboveReference
      ? `Hypothetical under the decimal interpretation. If the published ${physicalMemoryGB} GB is interpreted as decimal, it equals ${decimalGBToGiB(physicalMemoryGB).toFixed(2)} GiB. Verify your measured usable budget.`
      : null;

  return (
    <>
      <input
        id={id}
        type="number"
        step="any"
        value={value}
        onChange={(event) => onChange(event.target.value)}
        aria-invalid={invalid}
        aria-describedby={message ? `${id}-message` : undefined}
        className="w-full rounded-lg border border-white/10 bg-[#101017] px-3 py-2.5 font-mono text-sm text-[#f2f2f5] outline-none focus:border-[#3987e5]"
      />
      {message && <p id={`${id}-message`} className="pt-1 text-[11px] text-[#fab219]">{message}</p>}
    </>
  );
}

function SparkNode({ node }) {
  return (
    <section className="rounded-lg border border-white/10 bg-[#101017] p-4" aria-label={node.name}>
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h3 className="font-mono text-sm font-semibold text-[#f2f2f5]">{node.name}</h3>
        <span className={`font-mono text-xs ${node.fits ? 'text-[#62ce62]' : 'text-[#ff8a84]'}`}>
          {node.fits ? 'Fits' : 'Over budget'}
        </span>
      </div>
      <p className="mt-1 text-xs text-[#b4b4c2]">{node.layers} layers</p>
      <dl className="mt-4 space-y-3 text-sm">
        {components.map(([label, key]) => (
          <div key={key} className="flex flex-wrap justify-between gap-x-4 gap-y-1">
            <dt className="text-[#b4b4c2]">{label}</dt>
            <dd className="font-mono tabular-nums">{memory(node[key])}</dd>
          </div>
        ))}
        <div className="flex flex-wrap justify-between gap-x-4 gap-y-1 border-t border-white/10 pt-3">
          <dt className="text-[#b4b4c2]">{node.fits ? 'Headroom' : 'Shortfall'}</dt>
          <dd className={`font-mono tabular-nums ${node.fits ? 'text-[#62ce62]' : 'text-[#ff8a84]'}`}>
            {node.fits ? '+' : ''}{memory(node.remaining)}
          </dd>
        </div>
      </dl>
    </section>
  );
}

export default function SparkResults({ mode, budgets, profileInputs, architecture }) {
  const single = mode === 'single';
  const split = mode === 'split';
  const budgetA = budgets[0];
  const profile = calculateProfile({
    ...profileInputs,
    capacityGB: single && Number.isFinite(budgetA) && budgetA > 0 ? budgetA : profileInputs.capacityGB,
  });
  const { arch, batchSize } = profileInputs;
  const result = calculateSparkPlacement({ mode, budgets, profile, layers: arch.layers, batchSize, architecture });
  const heading = single ? 'Single Spark' : split ? 'One split model' : 'Independent replicas';
  const batchLabel = `${batchSize} concurrent stream${batchSize === 1 ? '' : 's'}`;
  let summary = result.fits ? 'Fits within the usable budget' : 'Exceeds the usable budget';
  if (split) summary = result.fits ? 'Split fits on both nodes' : 'Split exceeds a node budget';
  if (mode === 'replicas') summary = `${result.fittingReplicas} of 2 replicas fit`;

  return (
    <section className="rounded-xl border border-white/10 bg-[#14141a] p-4 sm:p-5" aria-labelledby="spark-results">
      <h2 id="spark-results" className="font-mono text-sm font-semibold text-[#f2f2f5]">{heading}</h2>
      <p className="mt-2 text-sm leading-relaxed text-[#b4b4c2]">
        {single && `One full model serves ${batchLabel} on Node A.`}
        {split && `One shared model serves ${batchLabel}. Each stream traverses both nodes.`}
        {mode === 'replicas' && `Each node holds a full model with its own cache for ${batchLabel} per replica.`}
      </p>

      <div className="my-4 rounded-lg border border-white/10 bg-[#1c1c24] px-4 py-3" role="status">
        {result.reason ? <p className="text-sm text-[#fab219]">{result.reason}</p> : (
          <>
            <p className="font-mono text-sm font-semibold">{summary}</p>
            {mode === 'replicas' && (
              <p className="mt-1 text-sm text-[#b4b4c2]">
                {result.fittingStreams} independent stream{result.fittingStreams === 1 ? '' : 's'} across the pair at the selected batch size.
              </p>
            )}
          </>
        )}
      </div>

      <div className={`grid gap-3 ${single ? '' : 'sm:grid-cols-2'}`}>
        {result.nodes.map((node) => <SparkNode key={node.name} node={node} />)}
      </div>

      {single && result.fits !== null && (
        <p className="mt-4 text-sm leading-relaxed text-[#b4b4c2]">
          {result.fits
            ? `Bandwidth-model decode estimate ≈${profile.tps.toFixed(1)} tok/s${batchSize > 1 ? ` at batch one, or ≈${profile.aggregateTps.toFixed(1)} tok/s aggregate at the selected batch size` : ''}. Actual rates depend on workload and backend.`
            : 'CPU and GPU share one memory pool. A separate host-memory spill estimate is unavailable.'}
        </p>
      )}
      {split && (
        <p className="mt-4 text-sm leading-relaxed text-[#b4b4c2]">
          {arch.derived && 'Custom model geometry is estimated. '}
          {architecture === 'unknown' && 'Dense layers are assumed because architecture metadata is unavailable. '}
          Balanced placement approximates uniform dense layers. Embeddings, output heads and uneven layers can shift actual placement.
        </p>
      )}
      <p className="mt-4 text-sm leading-relaxed text-[#b4b4c2]">
        Memory fit estimates capacity only. Verify backend support for the model, quantization and placement.
        {split && (
          <>
            {' '}NVIDIA documents one two-node configuration for its vLLM stack.{' '}
            <a className="text-[#8bbdff] underline" href="https://build.nvidia.com/spark/vllm-cluster/overview">
              NVIDIA vLLM cluster guide
            </a>
          </>
        )}
      </p>
    </section>
  );
}
