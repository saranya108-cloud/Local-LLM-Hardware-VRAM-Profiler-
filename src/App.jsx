import React, { useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Boxes,
  CheckCircle2,
  ChevronDown,
  Cpu,
  Database,
  Gauge,
  HardDrive,
  Info,
  Layers,
  Lightbulb,
  MemoryStick,
  Rows3,
  Server,
  SlidersHorizontal,
  Terminal,
  TrendingUp,
  XCircle,
  Zap,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ReferenceDot,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { profileInputsFromAssumptions, resolveAssumptions, spillRestriction } from './assumptions.js';
import {
  CPU_OFFLOAD_DISABLED,
  calculateProfile,
  largestFittingChoice,
  selectMinimumViablePlan,
  selectQuantDowngrade,
} from './calculations.js';
import { BACKENDS, DEFAULT_BACKEND_ID, quantsForBackend, resolveBackendQuantId } from './data/backends.js';
import { DEFAULT_HARDWARE_ID, HARDWARE, SPARK_ID } from './data/hardware.js';
import { DEFAULT_MEMORY_ID, selectableMemoryProfiles } from './data/memory.js';
import { CONTEXT_STEPS, MODELS } from './data/models.js';
import { KV_PRECISIONS, QUANTS } from './data/quantization.js';
import SparkResults, { SparkBudgetInput } from './SparkResults.jsx';

/* ------------------------------------------------------------------ *
 * Design tokens — dark terminal theme.
 * Series slots 1-3 are the validated categorical order for a dark
 * surface (CVD-safe, all >= 3:1 against #14141a).
 * ------------------------------------------------------------------ */
const T = {
  page: '#0a0a0c',
  surface: '#14141a',
  surfaceRaised: '#1c1c24',
  surfaceInput: '#101017',
  border: 'rgba(255,255,255,0.08)',
  borderStrong: 'rgba(255,255,255,0.14)',
  ink: '#f2f2f5',
  inkSecondary: '#b4b4c2',
  inkMuted: '#8a8a99',
  grid: '#23232c',
  axis: '#33333f',
  weights: '#3987e5',
  kv: '#d95926',
  overhead: '#199e70',
  good: '#0ca30c',
  warning: '#fab219',
  critical: '#d03b3b',
};

const recommendationHardware = HARDWARE.filter(({ id }) => id !== 'custom' && id !== SPARK_ID);
const sparkPreset = HARDWARE.find(({ id }) => id === SPARK_ID);
const sparkPlacements = [
  { value: 'single', label: 'Single Spark' },
  { value: 'split', label: 'One split model' },
  { value: 'replicas', label: 'Independent replicas' },
];

/* ------------------------------------------------------------------ *
 * Formatting helpers
 * ------------------------------------------------------------------ */
const fmtGB = (v) => `${v < 10 ? v.toFixed(2) : v.toFixed(1)} GB`;
const fmtCtx = (n) => (n >= 1024 ? `${Math.round(n / 1024)}k` : `${n}`);
const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
const fmtTps = (n) => (n >= 100 ? Math.round(n).toString() : n.toFixed(1));

/* Round axis ticks to clean numbers so the scale reads at a glance
 * instead of landing on whatever the data max happens to be. */
function niceTicks(max, target = 5) {
  if (!(max > 0)) return [0];
  const raw = max / target;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const norm = raw / mag;
  const step = (norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10) * mag;
  const out = [];
  for (let v = 0; v <= max + 1e-9; v += step) out.push(Number(v.toFixed(4)));
  return out;
}

/* Derive plausible layer/hidden geometry for a custom parameter count.
 * Transformer params ~= 12 * layers * hidden^2, and production models
 * hold hidden/layers near 110, which pins both dimensions. */
function deriveGeometry(params) {
  const layers = Math.max(4, Math.round(Math.cbrt((params * 1e9) / 145200)));
  const hidden = Math.max(512, Math.round((110 * layers) / 128) * 128);
  return { layers, hidden, heads: Math.max(8, Math.round(hidden / 128)), kvHeads: 8, headDim: 128 };
}

/* ------------------------------------------------------------------ *
 * UI primitives
 * ------------------------------------------------------------------ */
function Panel({ title, icon: Icon, action, children, className = '' }) {
  return (
    <section
      className={`rounded-xl border bg-[#14141a] ${className}`}
      style={{ borderColor: T.border }}
    >
      {title && (
        <header
          className="flex items-center justify-between gap-3 border-b px-4 py-3"
          style={{ borderColor: T.border }}
        >
          <h2 className="flex items-center gap-2 font-mono text-[11px] font-semibold uppercase tracking-[0.14em] text-[#b4b4c2]">
            {Icon && <Icon size={14} strokeWidth={2} className="text-[#8a8a99]" aria-hidden="true" />}
            {title}
          </h2>
          {action}
        </header>
      )}
      <div className="p-4">{children}</div>
    </section>
  );
}

function Field({ label, hint, children, htmlFor, labelId }) {
  const labelClass = 'font-mono text-[11px] uppercase tracking-[0.12em] text-[#8a8a99]';
  return (
    <div className="space-y-2">
      <div className="flex items-baseline justify-between gap-3">
        {htmlFor ? (
          <label htmlFor={htmlFor} className={labelClass}>
            {label}
          </label>
        ) : (
          <span id={labelId} className={labelClass}>
            {label}
          </span>
        )}
        {hint && <span className="font-mono text-[11px] text-[#b4b4c2] tabular-nums">{hint}</span>}
      </div>
      {children}
    </div>
  );
}

function Select({ id, value, onChange, options }) {
  return (
    <div className="relative">
      <select
        id={id}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="w-full appearance-none rounded-lg border bg-[#101017] px-3 py-2.5 pr-9 text-sm text-[#f2f2f5] outline-none transition focus:border-[#3987e5] focus:ring-1 focus:ring-[#3987e5]"
        style={{ borderColor: T.border }}
      >
        {options.map((o) => (
          <option key={o.value} value={o.value} className="bg-[#14141a]">
            {o.label}
          </option>
        ))}
      </select>
      <ChevronDown
        size={15}
        aria-hidden="true"
        className="pointer-events-none absolute right-3 top-1/2 -translate-y-1/2 text-[#8a8a99]"
      />
    </div>
  );
}

function Segmented({ options, value, onChange, columns = 3, ariaLabel }) {
  return (
    <div
      role="radiogroup"
      aria-label={ariaLabel}
      className="grid gap-1.5"
      style={{ gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))` }}
    >
      {options.map((o) => {
        const active = o.value === value;
        return (
          <button
            key={o.value}
            type="button"
            role="radio"
            aria-checked={active}
            aria-disabled={o.disabled || undefined}
            disabled={o.disabled}
            onClick={() => {
              if (!o.disabled) onChange(o.value);
            }}
            className={`rounded-lg border px-2 py-2 font-mono text-xs transition focus:outline-none focus-visible:ring-1 focus-visible:ring-[#3987e5] disabled:cursor-not-allowed ${
              active
                ? 'border-[#3987e5] bg-[#3987e5]/15 text-[#f2f2f5]'
                : 'bg-[#101017] text-[#b4b4c2] hover:border-[rgba(255,255,255,0.2)] hover:text-[#f2f2f5] disabled:hover:border-[rgba(255,255,255,0.08)] disabled:hover:text-[#8a8a99]'
            }`}
            style={{
              ...(active ? {} : { borderColor: T.border }),
              opacity: o.disabled ? 0.45 : 1,
            }}
          >
            {o.label}
          </button>
        );
      })}
    </div>
  );
}

function Slider({ id, min, max, step = 1, value, onChange }) {
  return (
    <input
      id={id}
      type="range"
      min={min}
      max={max}
      step={step}
      value={value}
      onChange={(e) => onChange(Number(e.target.value))}
      className="mt-1"
    />
  );
}

function NumberInput({ id, value, onChange, min, max, step = 1, suffix, ariaLabel }) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(String(value));

  function commit(raw) {
    if (raw.trim() !== '') {
      const n = Number(raw);
      if (Number.isFinite(n)) {
        onChange(Math.min(max, Math.max(min, n)));
      }
    }
    setEditing(false);
  }

  return (
    <div
      className="flex items-center rounded-lg border bg-[#101017] focus-within:border-[#3987e5] focus-within:ring-1 focus-within:ring-[#3987e5]"
      style={{ borderColor: T.border }}
    >
      <input
        id={id}
        type="number"
        aria-label={ariaLabel}
        value={editing ? draft : String(value)}
        min={min}
        max={max}
        step={step}
        onFocus={() => {
          setDraft(String(value));
          setEditing(true);
        }}
        onChange={(e) => {
          const raw = e.target.value;
          setDraft(raw);
          if (raw.trim() === '') return;
          const n = Number(raw);
          if (Number.isFinite(n) && n >= min && n <= max) onChange(n);
        }}
        onBlur={() => commit(draft)}
        onKeyDown={(e) => {
          if (e.key === 'Enter') e.currentTarget.blur();
        }}
        className="w-full bg-transparent px-3 py-2.5 font-mono text-sm text-[#f2f2f5] outline-none tabular-nums"
      />
      {suffix && <span className="pr-3 font-mono text-xs text-[#8a8a99]">{suffix}</span>}
    </div>
  );
}

function Toggle({ id, checked, onChange, label, description }) {
  return (
    <button
      id={id}
      type="button"
      role="switch"
      aria-checked={checked}
      onClick={() => onChange(!checked)}
      className="flex w-full items-start gap-3 rounded-lg border bg-[#101017] p-3 text-left transition hover:border-[rgba(255,255,255,0.2)] focus:outline-none focus-visible:ring-1 focus-visible:ring-[#3987e5]"
      style={{ borderColor: checked ? T.weights : T.border }}
    >
      <span
        className="mt-0.5 flex h-4 w-7 shrink-0 items-center rounded-full p-0.5 transition"
        style={{ background: checked ? T.weights : '#2a2a34' }}
      >
        <span
          className="h-3 w-3 rounded-full bg-white transition"
          style={{ transform: checked ? 'translateX(12px)' : 'translateX(0)' }}
        />
      </span>
      <span className="min-w-0">
        <span className="block font-mono text-xs text-[#f2f2f5]">{label}</span>
        <span className="mt-0.5 block text-[11px] leading-snug text-[#8a8a99]">{description}</span>
      </span>
    </button>
  );
}

function MetricCard({ icon: Icon, label, value, unit, sub, tone = 'neutral', hero = false }) {
  const toneColor =
    tone === 'good' ? T.good : tone === 'warning' ? T.warning : tone === 'critical' ? T.critical : T.ink;
  return (
    <div className="rounded-xl border bg-[#14141a] p-4" style={{ borderColor: T.border }}>
      <div className="flex items-center gap-2">
        <Icon size={14} strokeWidth={2} aria-hidden="true" style={{ color: T.inkMuted }} />
        <span className="font-mono text-[11px] uppercase tracking-[0.12em] text-[#8a8a99]">{label}</span>
      </div>
      <div className="mt-2 flex items-baseline gap-1.5">
        <span
          className={`font-semibold leading-none ${hero ? 'text-[44px] sm:text-5xl' : 'text-3xl'}`}
          style={{ color: toneColor }}
        >
          {value}
        </span>
        {unit && <span className="text-sm font-medium text-[#8a8a99]">{unit}</span>}
      </div>
      {sub && <p className="mt-2 text-[11px] leading-snug text-[#b4b4c2]">{sub}</p>}
    </div>
  );
}

function LegendSwatch({ color, label, value }) {
  return (
    <div className="flex items-center gap-2">
      <span className="h-2.5 w-2.5 shrink-0 rounded-sm" style={{ background: color }} aria-hidden="true" />
      <span className="font-mono text-[11px] text-[#b4b4c2]">{label}</span>
      {value && <span className="font-mono text-[11px] text-[#8a8a99] tabular-nums">{value}</span>}
    </div>
  );
}

function ChartTooltip({ active, payload, labelText }) {
  if (!active || !payload?.length) return null;
  return (
    <div
      className="rounded-lg border bg-[#1c1c24] px-3 py-2 shadow-xl"
      style={{ borderColor: T.borderStrong }}
    >
      {labelText && (
        <p className="mb-1 font-mono text-[10px] uppercase tracking-[0.1em] text-[#8a8a99]">{labelText}</p>
      )}
      {payload.map((p) => (
        <div key={p.dataKey} className="flex items-center gap-2 py-0.5">
          <span className="h-2 w-2 rounded-sm" style={{ background: p.color || p.stroke }} aria-hidden="true" />
          <span className="font-mono text-[11px] text-[#b4b4c2]">{p.name}</span>
          <span className="ml-auto pl-3 font-mono text-[11px] text-[#f2f2f5] tabular-nums">
            {fmtGB(p.value)}
          </span>
        </div>
      ))}
    </div>
  );
}

/* ------------------------------------------------------------------ *
 * App
 * ------------------------------------------------------------------ */
const STREAM_CHOICES = Array.from({ length: 64 }, (_, index) => index + 1);

export default function App() {
  const [modelId, setModelId] = useState('7b');
  const [customParams, setCustomParams] = useState(24);
  const [quantId, setQuantId] = useState('q4_k_m');
  const [kvPrecisionId, setKvPrecisionId] = useState('fp16');
  const [ctxIndex, setCtxIndex] = useState(3); // 16k
  const [batchSize, setBatchSize] = useState(1);
  const [hardwareId, setHardwareId] = useState(DEFAULT_HARDWARE_ID);
  const [sparkMode, setSparkMode] = useState('single');
  const [sparkBudgetA, setSparkBudgetA] = useState(String(sparkPreset.vram));
  const [sparkBudgetB, setSparkBudgetB] = useState(String(sparkPreset.vram));
  const [customArchitecture, setCustomArchitecture] = useState('unknown');
  const [customVram, setCustomVram] = useState(24);
  const [customBandwidth, setCustomBandwidth] = useState(900);
  const [memoryId, setMemoryId] = useState(DEFAULT_MEMORY_ID);
  const [customSystemBandwidth, setCustomSystemBandwidth] = useState(60);
  const [backendId, setBackendId] = useState(DEFAULT_BACKEND_ID);
  const [flashAttention, setFlashAttention] = useState(true);

  /* ---------------- resolved configuration ---------------- */
  const model = MODELS.find((m) => m.id === modelId);
  const quant = QUANTS.find((q) => q.id === quantId);
  const kvPrecision = KV_PRECISIONS.find((k) => k.id === kvPrecisionId);
  const hardwarePreset = HARDWARE.find((h) => h.id === hardwareId);
  const isSpark = hardwareId === SPARK_ID;
  const sparkArchitecture = modelId === 'custom' ? customArchitecture : (model.architecture ?? 'unknown');
  const backend = BACKENDS.find((item) => item.id === backendId);
  const memoryChoices = selectableMemoryProfiles();
  const memoryProfile = memoryChoices.find((item) => item.id === memoryId);
  const supportedQuants = useMemo(() => quantsForBackend(backend), [backend]);
  const unavailableQuants = QUANTS.filter((item) => !supportedQuants.some((q) => q.id === item.id));
  const context = CONTEXT_STEPS[ctxIndex];

  function onBackendChange(id) {
    const next = BACKENDS.find((item) => item.id === id);
    setBackendId(id);
    const nextQuantId = resolveBackendQuantId(next, quantId);
    if (nextQuantId && nextQuantId !== quantId) setQuantId(nextQuantId);
  }

  const arch = useMemo(() => {
    if (modelId === 'custom') {
      const geo = deriveGeometry(customParams);
      return { params: customParams, ...geo, derived: true };
    }
    return {
      params: model.params,
      layers: model.layers,
      hidden: model.hidden,
      heads: model.heads,
      kvHeads: model.kvHeads,
      headDim: model.headDim,
      derived: false,
    };
  }, [modelId, customParams, model]);

  const capacityGB = hardwareId === 'custom' ? customVram : hardwarePreset.vram;
  const bandwidthGBPerSecond = hardwareId === 'custom' ? customBandwidth : hardwarePreset.bandwidth;
  const capacityLabel =
    hardwareId === 'gb10'
      ? 'Modeled unified capacity'
      : hardwarePreset.kind === 'unified'
        ? 'Usable unified memory'
        : 'Modeled VRAM';

  /* ---------------- resolved assumptions, then the numeric engine ---------------- */
  const assumptions = useMemo(
    () =>
      resolveAssumptions({
        memoryId,
        systemBandwidthGBPerSecond: customSystemBandwidth,
        backendId,
      }),
    [memoryId, customSystemBandwidth, backendId],
  );

  const spillReason = spillRestriction(hardwarePreset.kind, quant.family, assumptions.cpuOffloadMode);
  const profileInputs = useMemo(
    () => ({
      arch,
      bitsPerWeight: quant.bpw,
      kvBytesPerElement: kvPrecision.bytes,
      context,
      batchSize,
      flashAttention,
      capacityGB,
      bandwidthGBPerSecond,
      ...profileInputsFromAssumptions(assumptions),
      cpuOffloadMode: spillReason ? CPU_OFFLOAD_DISABLED : assumptions.cpuOffloadMode,
    }),
    [arch, quant, kvPrecision, context, batchSize, flashAttention, capacityGB, bandwidthGBPerSecond, assumptions, spillReason],
  );

  const calc = useMemo(() => calculateProfile(profileInputs), [profileInputs]);

  /* ---------------- chart data ---------------- */
  const stackData = [
    {
      name: 'VRAM',
      weights: Number(calc.weights.toFixed(3)),
      kv: Number(calc.kv.toFixed(3)),
      overhead: Number(calc.overhead.toFixed(3)),
    },
  ];
  const axisMax = Math.max(calc.total, capacityGB) * 1.12;

  const contextCurve = useMemo(() => {
    const slope = calc.kvPerTokenGB * batchSize * (flashAttention ? 1 : 1 + calc.attentionScratchFactor);
    return CONTEXT_STEPS.map((c) => ({
      context: c,
      label: fmtCtx(c),
      total: Number((calc.weights + calc.baselineOverheadGB + slope * c).toFixed(3)),
    }));
  }, [calc.kvPerTokenGB, calc.weights, calc.baselineOverheadGB, calc.attentionScratchFactor, batchSize, flashAttention]);

  // Keep the capacity reference line inside the plot even when the curve
  // never reaches it, so the pass/fail margin stays visible.
  const curveMax = Math.max(...contextCurve.map((d) => d.total), capacityGB) * 1.08;

  /* ---------------- recommendations ---------------- */
  const recommendations = useMemo(() => {
    if (isSpark) return [];
    const out = [];
    const evaluate = (changes) => calculateProfile({ ...profileInputs, ...changes });

    if (!calc.fits) {
      // Cheaper quantization formats, ranked by how much they recover.
      // Prefer the highest-quality format that closes the gap on its own;
      // if none does, still surface the biggest saving available and say
      // plainly how much is left over.
      const quantDowngrade = selectQuantDowngrade(profileInputs, quant.bpw, supportedQuants);
      if (quantDowngrade) {
        const { quant: pick, profile: pickProfile, closesGap } = quantDowngrade;
        const saved = calc.weights - pickProfile.weights;
        const remainder = Math.max(0, pickProfile.total - capacityGB);
        out.push({
          tone: 'critical',
          icon: Boxes,
          title: `Switch ${quant.label} → ${pick.label}`,
          detail: closesGap
            ? `Recovers ${fmtGB(saved)} (${Math.round((saved / calc.weights) * 100)}% of weight memory) and brings the total to ${fmtGB(pickProfile.total)} — inside ${fmtGB(capacityGB)}. Quality index ${quant.quality} → ${pick.quality}.`
            : `The largest single saving available: ${fmtGB(saved)} (${Math.round((saved / calc.weights) * 100)}% of weight memory), quality index ${quant.quality} → ${pick.quality}. Still ${fmtGB(remainder)} over — combine it with the steps below.`,
          action: () => setQuantId(pick.id),
          actionLabel: `Apply ${pick.label}`,
        });
      }

      // Quantized KV cache.
      const kvTarget = kvPrecisionId === 'fp16' ? KV_PRECISIONS[1] : kvPrecisionId === 'q8' ? KV_PRECISIONS[2] : null;
      const kvProfile = kvTarget && calc.kv > 0.5 ? evaluate({ kvBytesPerElement: kvTarget.bytes }) : null;
      if (kvProfile) {
        const savedMemory = calc.total - kvProfile.total;
        out.push({
          tone: 'warning',
          icon: Database,
          title: `Quantize the KV cache to ${kvTarget.label}`,
          detail: `The cache is ${fmtGB(calc.kv)} at ${kvPrecision.label}. Dropping to ${kvTarget.label} frees ${fmtGB(savedMemory)} while keeping the full ${fmtCtx(context)} window.`,
          action: () => setKvPrecisionId(kvTarget.id),
          actionLabel: `Use ${kvTarget.label} cache`,
        });
      }

      // Reduce context to the largest step that fits.
      const fittingContext = largestFittingChoice(
        profileInputs,
        'context',
        CONTEXT_STEPS.filter((c) => c < context),
      );
      if (fittingContext) {
        const fittingStep = fittingContext.value;
        out.push({
          tone: 'warning',
          icon: Rows3,
          title: `Reduce context to ${fmtCtx(fittingStep)}`,
          detail: `${fmtCtx(context)} needs ${fmtGB(calc.kv)} of cache. ${fmtCtx(fittingStep)} is the largest window that fits in ${fmtGB(capacityGB)} with this model and quantization.`,
          action: () => setCtxIndex(CONTEXT_STEPS.indexOf(fittingStep)),
          actionLabel: `Set ${fmtCtx(fittingStep)}`,
        });
      }

      const flashProfile = !flashAttention ? evaluate({ flashAttention: true }) : null;
      if (flashProfile) {
        out.push({
          tone: 'warning',
          icon: Zap,
          title: 'Enable Flash Attention',
          detail: `Fused attention removes the ${fmtGB(calc.attentionScratch)} modeled scratch allowance. Check fused-attention support for your runtime and hardware.`,
          action: () => setFlashAttention(true),
          actionLabel: 'Enable',
        });
      }

      const batchProfile = batchSize > 1 ? evaluate({ batchSize: 1 }) : null;
      if (batchProfile) {
        const perStream = calc.kv / batchSize;
        out.push({
          tone: 'warning',
          icon: Layers,
          title: 'Lower the batch size',
          detail: `Each concurrent sequence carries its own ${fmtGB(perStream)} cache. Serving 1 stream instead of ${batchSize} frees ${fmtGB(calc.total - batchProfile.total)}.`,
          action: () => setBatchSize(1),
          actionLabel: 'Set batch 1',
        });
      }

      // When no single change is enough, show the most aggressive
      // configuration that would actually fit on this hardware.
      const anySingleChangeFits = Boolean(
        quantDowngrade?.closesGap ||
          kvProfile?.fits ||
          fittingContext ||
          flashProfile?.fits ||
          batchProfile?.fits,
      );
      const q4Cache = KV_PRECISIONS.find((item) => item.id === 'q4');
      const minimumPlan = selectMinimumViablePlan(
        profileInputs,
        supportedQuants,
        q4Cache.bytes,
        CONTEXT_STEPS,
        { singleChangeFits: anySingleChangeFits },
      );
      if (minimumPlan) {
        const smallest = minimumPlan.quant;
        if (minimumPlan.fit) {
          const bestCtx = minimumPlan.fit.value;
          const planTotal = minimumPlan.fit.profile.total;
          out.push({
            tone: 'critical',
            icon: SlidersHorizontal,
            title: `Minimum viable config: ${smallest.label} + Q4 cache + ${fmtCtx(bestCtx)}`,
            detail:
              smallest.id === quant.id
                ? `The most aggressive combination that fits ${fmtGB(capacityGB)} — ${fmtGB(planTotal)} total, one stream at ${smallest.label} (quality index ${smallest.quality}).`
                : `The most aggressive combination that fits ${fmtGB(capacityGB)} — ${fmtGB(planTotal)} total, one stream. Quality index drops from ${quant.quality} to ${smallest.quality}, so weigh this against a smaller model at better precision.`,
            action: () => {
              setQuantId(smallest.id);
              setKvPrecisionId('q4');
              setCtxIndex(CONTEXT_STEPS.indexOf(bestCtx));
              setBatchSize(1);
            },
            actionLabel: 'Apply plan',
          });
        } else {
          out.push({
            tone: 'critical',
            icon: Server,
            title: `${arch.params}B exceeds modeled capacity with these attention settings`,
            detail: `Even ${smallest.label} weights with a Q4 cache at 2k context need more than ${fmtGB(capacityGB)}. Try a smaller model or enter a larger usable capacity.`,
          });
        }
      }

      // Hardware that would take this configuration as-is.
      const fitting = recommendationHardware.filter((h) => h.vram >= calc.total).sort(
        (a, b) => a.vram - b.vram
      );
      const largest = [...recommendationHardware].sort((a, b) => b.vram - a.vram)[0];
      if (fitting.length > 0) {
        const upgrade = fitting[0];
        out.push({
          tone: 'info',
          icon: Server,
          title: `Smallest listed capacity match: ${upgrade.label}`,
          detail:
            upgrade.id === 'gb10'
              ? `${fmtGB(upgrade.vram)} modeled unified memory at ${fmtInt(upgrade.bandwidth)} GB/s is estimated to fit this configuration with ${fmtGB(upgrade.vram - calc.total)} to spare; actual allocatable memory may be lower.`
              : `${fmtGB(upgrade.vram)} modeled capacity leaves ${fmtGB(upgrade.vram - calc.total)} headroom. Verify backend support and device placement.`,
          action: () => setHardwareId(upgrade.id),
          actionLabel: 'Select',
        });
      } else {
        out.push({
          tone: 'info',
          icon: Server,
          title: 'No listed preset holds this configuration',
          detail: `The largest option here is ${largest.label} at ${fmtGB(largest.vram)}, still ${fmtGB(calc.total - largest.vram)} short. Compare a custom usable capacity or reduce the modeled footprint.`,
        });
      }

      if (spillReason) {
        out.push({
          tone: 'info',
          icon: HardDrive,
          title: `CPU weight offload estimate unavailable`,
          detail: `${spillReason} Overhead stays ${fmtGB(calc.baselineOverheadGB)} plus attention scratch, and device bandwidth stays ${fmtInt(bandwidthGBPerSecond)} GB/s.`,
        });
      } else if (calc.cpuOffloadPossible) {
        out.push({
          tone: 'info',
          icon: HardDrive,
          title: `Estimated host weight share: ~${Math.ceil(calc.offloadFraction * 100)}% of weights to CPU`,
          detail: `With sufficient host RAM and runtime support, spilled weights use ${assumptions.memory.label} at ${fmtInt(assumptions.systemRamBandwidthGBPerSecond)} GB/s. The modeled decode rate is about ${fmtTps(calc.tps)} tok/s, versus a resident estimate of ${fmtTps(calc.idealTps)} tok/s. Actual performance depends on compute, placement and transfer costs.`,
        });
      } else {
        out.push({
          tone: 'critical',
          icon: HardDrive,
          title: 'CPU offload cannot make this configuration fit',
          detail: `KV cache plus runtime memory require ${fmtGB(calc.nonWeightMemory)}, exceeding ${fmtGB(capacityGB)} before model weights are loaded. Reduce context, batch size, or KV precision, or select a larger device.`,
        });
      }
    } else {
      const headroom = calc.remaining;

      const biggerContext = largestFittingChoice(
        profileInputs,
        'context',
        CONTEXT_STEPS.filter((c) => c > context),
      );
      if (biggerContext) {
        const biggerStep = biggerContext.value;
        out.push({
          tone: 'good',
          icon: Rows3,
          title: `Room for a ${fmtCtx(biggerStep)} context window`,
          detail: `${fmtGB(headroom)} is free. Extending from ${fmtCtx(context)} to ${fmtCtx(biggerStep)} still fits inside ${fmtGB(capacityGB)}.`,
          action: () => setCtxIndex(CONTEXT_STEPS.indexOf(biggerStep)),
          actionLabel: `Set ${fmtCtx(biggerStep)}`,
        });
      }

      const better = supportedQuants.filter((q) => q.bpw > quant.bpw).sort((a, b) => a.bpw - b.bpw);
      for (const q of better) {
        const next = evaluate({ bitsPerWeight: q.bpw });
        const newWeights = next.weights;
        if (next.fits) {
          out.push({
            tone: 'good',
            icon: Boxes,
            title: `Upgrade quality: ${quant.label} → ${q.label}`,
            detail: `${fmtGB(newWeights)} of weights still fits. Quality index ${quant.quality} → ${q.quality} at a cost of ${fmtGB(newWeights - calc.weights)}.`,
            action: () => setQuantId(q.id),
            actionLabel: `Apply ${q.label}`,
          });
          break;
        }
      }

      if (headroom > 2 && batchSize === 1) {
        const limit = largestFittingChoice(profileInputs, 'batchSize', STREAM_CHOICES);
        if (limit && limit.value > 1) {
          const capped =
            limit.value === STREAM_CHOICES[STREAM_CHOICES.length - 1] &&
            evaluate({ batchSize: limit.value + 1 }).fits;
          out.push({
            tone: 'good',
            icon: Layers,
            title: capped
              ? `Serve ${limit.value}+ concurrent streams`
              : `Serve up to ${limit.value} concurrent streams`,
            detail: capped
              ? `At ${fmtCtx(context)} per stream, ${limit.value} streams (the batch-control max) use ${fmtGB(limit.profile.total)}, including runtime memory and attention scratch, with headroom for more.`
              : `At ${fmtCtx(context)} per stream, the modeled total for ${limit.value} streams is ${fmtGB(limit.profile.total)}, including runtime memory and attention scratch.`,
          });
        }
      }

      if (!flashAttention) {
        out.push({
          tone: 'info',
          icon: Zap,
          title: 'Enable Flash Attention anyway',
          detail: 'Fused attention removes the modeled scratch allowance when supported by your runtime.',
          action: () => setFlashAttention(true),
          actionLabel: 'Enable',
        });
      }

      if (headroom < capacityGB * 0.08) {
        out.push({
          tone: 'warning',
          icon: AlertTriangle,
          title: 'Headroom is thin',
          detail: `Only ${fmtGB(headroom)} spare. A desktop compositor, a second CUDA process, or a long prompt burst can push this configuration into an out-of-memory error.`,
        });
      }
    }

    return out;
  }, [
    isSpark,
    calc,
    quant,
    arch,
    kvPrecision,
    kvPrecisionId,
    context,
    batchSize,
    flashAttention,
    capacityGB,
    bandwidthGBPerSecond,
    supportedQuants,
    profileInputs,
    spillReason,
    assumptions,
  ]);

  /* ---------------- feasibility table ---------------- */
  const tableRows = [
    {
      component: 'Model weights',
      color: T.weights,
      detail: `${arch.params}B @ ${quant.label} (${quant.bpw} bpw) × 1.2 overhead`,
      size: calc.weights,
    },
    {
      component: 'KV cache',
      color: T.kv,
      detail: `${fmtCtx(context)} ctx × ${batchSize} seq × ${arch.layers} layers @ ${kvPrecision.label}`,
      size: calc.kv,
    },
    {
      component: 'Runtime overhead',
      color: T.overhead,
      detail: flashAttention
        ? `${fmtGB(calc.baselineOverheadGB)} unallocated baseline · OS, driver, framework, and peaks not modeled`
        : `${fmtGB(calc.baselineOverheadGB)} unallocated baseline + ${fmtGB(calc.attentionScratch)} attention scratch · OS, driver, framework, and peaks not modeled`,
      size: calc.overhead,
    },
  ];

  const statusTone = !calc.fits ? 'critical' : calc.utilisation > 92 ? 'warning' : 'good';
  const statusColor =
    statusTone === 'critical' ? T.critical : statusTone === 'warning' ? T.warning : T.good;
  const StatusIcon = statusTone === 'critical' ? XCircle : statusTone === 'warning' ? AlertTriangle : CheckCircle2;
  const statusLabel = !calc.fits ? 'Over modeled capacity' : calc.utilisation > 92 ? 'Tight modeled fit' : 'Within modeled capacity';

  const toneStyles = {
    critical: { color: T.critical, bg: 'rgba(208,59,59,0.12)' },
    warning: { color: T.warning, bg: 'rgba(250,178,25,0.12)' },
    good: { color: T.good, bg: 'rgba(12,163,12,0.12)' },
    info: { color: T.weights, bg: 'rgba(57,135,229,0.12)' },
  };

  return (
    <div className="min-h-screen bg-[#0a0a0c] text-[#f2f2f5]">
      {/* ---------------- header ---------------- */}
      <header className="border-b" style={{ borderColor: T.border }}>
        <div className="mx-auto flex max-w-[1400px] flex-col gap-3 px-4 py-4 sm:flex-row sm:items-center sm:justify-between sm:px-6">
          <div className="flex items-center gap-3">
            <span
              className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border"
              style={{ borderColor: T.border, background: T.surface }}
            >
              <Terminal size={17} strokeWidth={2} style={{ color: T.weights }} aria-hidden="true" />
            </span>
            <div>
              <h1 className="font-mono text-sm font-semibold tracking-tight text-[#f2f2f5] sm:text-base">
                VRAM Calc <span className="text-[#8a8a99]">&amp;</span> Local LLM Profiler
              </h1>
              <p className="mt-0.5 text-[11px] text-[#8a8a99]">
                Hardware feasibility for local Llama · Qwen · DeepSeek · Mistral
              </p>
            </div>
          </div>
          {!isSpark && (
            <div
              className="flex items-center gap-2 self-start rounded-lg px-3 py-2 sm:self-auto"
              style={{ background: toneStyles[statusTone].bg }}
            >
              <StatusIcon size={15} strokeWidth={2.2} style={{ color: statusColor }} aria-hidden="true" />
              <span className="font-mono text-xs font-semibold" style={{ color: statusColor }}>
                {statusLabel}
              </span>
              <span className="font-mono text-xs text-[#b4b4c2] tabular-nums">
                {calc.utilisation.toFixed(0)}%
              </span>
            </div>
          )}
        </div>
      </header>

      <main className="mx-auto max-w-[1400px] px-4 py-5 sm:px-6 sm:py-6">
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-[360px_minmax(0,1fr)] xl:grid-cols-[380px_minmax(0,1fr)]">
          {/* ============ configuration column ============ */}
          <div className="space-y-5">
            <Panel title="Model" icon={Cpu}>
              <div className="space-y-4">
                <Field label="Parameters" hint={`${arch.params}B`} labelId="model-size-label">
                  <Segmented
                    ariaLabel="Model parameter size"
                    columns={3}
                    value={modelId}
                    onChange={setModelId}
                    options={MODELS.map((m) => ({ value: m.id, label: m.label }))}
                  />
                  <p className="pt-1 text-[11px] leading-snug text-[#8a8a99]">{model.example}</p>
                </Field>

                {modelId === 'custom' && (
                  <Field label="Custom parameter count" hint="billions" htmlFor="custom-params">
                    <NumberInput
                      id="custom-params"
                      value={customParams}
                      onChange={setCustomParams}
                      min={0.5}
                      max={1000}
                      step={0.5}
                      suffix="B"
                    />
                  </Field>
                )}

                <Field label="Quantization" hint={`${quant.bpw} bits/weight`} labelId="quant-label">
                  <Segmented
                    ariaLabel="Quantization format"
                    columns={3}
                    value={quantId}
                    onChange={setQuantId}
                    options={QUANTS.map((q) => ({
                      value: q.id,
                      label: q.label,
                      disabled: !supportedQuants.some((item) => item.id === q.id),
                    }))}
                  />
                  <p className="pt-1 text-[11px] leading-snug text-[#8a8a99]">{quant.note}</p>
                  {unavailableQuants.length > 0 && (
                    <p className="text-[11px] leading-snug text-[#8a8a99]">
                      {supportedQuants.length === 0
                        ? `${backend.label} has no tagged quantization formats yet. This estimate keeps the generic formulas for ${quant.label}.`
                        : `${backend.label} leaves ${unavailableQuants.map((item) => item.label).join(', ')} unavailable. Those formats stay in the catalog.`}
                    </p>
                  )}
                </Field>

                <div
                  className="flex items-center justify-between rounded-lg border px-3 py-2"
                  style={{ borderColor: T.border, background: T.surfaceInput }}
                >
                  <span className="font-mono text-[11px] uppercase tracking-[0.12em] text-[#8a8a99]">
                    Architecture
                  </span>
                  <span className="font-mono text-[11px] text-[#b4b4c2] tabular-nums">
                    {arch.layers}L · {arch.hidden}d · {arch.kvHeads} KV heads
                    {arch.derived && <span className="text-[#8a8a99]"> (est.)</span>}
                  </span>
                </div>
              </div>
            </Panel>

            <Panel title="Inference" icon={SlidersHorizontal}>
              <div className="space-y-4">
                <Field label="Backend" htmlFor="backend">
                  <Select
                    id="backend"
                    value={backendId}
                    onChange={onBackendChange}
                    options={BACKENDS.map((item) => ({ value: item.id, label: item.label }))}
                  />
                  <p className="pt-1 text-[11px] leading-snug text-[#8a8a99]">{backend.note}</p>
                </Field>

                <Field label="Context window" hint={`${fmtCtx(context)} · ${fmtInt(context)} tokens`} htmlFor="ctx">
                  <Slider
                    id="ctx"
                    min={0}
                    max={CONTEXT_STEPS.length - 1}
                    value={ctxIndex}
                    onChange={setCtxIndex}
                  />
                  <div className="relative h-4 pt-1 font-mono text-[10px] text-[#8a8a99]">
                    <span className="absolute left-0">2k</span>
                    <span
                      className="absolute -translate-x-1/2"
                      style={{ left: `${(4 / (CONTEXT_STEPS.length - 1)) * 100}%` }}
                    >
                      32k
                    </span>
                    <span className="absolute right-0">128k</span>
                  </div>
                </Field>

                <Field
                  label="Batch size"
                  hint={`${batchSize} concurrent${isSpark && sparkMode === 'replicas' ? ' per replica' : ''}`}
                  htmlFor="batch"
                >
                  <div className="flex items-center gap-3">
                    <Slider id="batch" min={1} max={64} value={batchSize} onChange={setBatchSize} />
                    <div className="w-20 shrink-0">
                      <NumberInput
                        id="batch-value"
                        ariaLabel="Batch size value"
                        value={batchSize}
                        onChange={(value) => setBatchSize(Math.trunc(value))}
                        min={1}
                        max={64}
                      />
                    </div>
                  </div>
                </Field>

                <Field label="KV cache precision" hint={`${kvPrecision.bytes} B/element`} labelId="kvp-label">
                  <Segmented
                    ariaLabel="KV cache precision"
                    columns={3}
                    value={kvPrecisionId}
                    onChange={setKvPrecisionId}
                    options={KV_PRECISIONS.map((k) => ({ value: k.id, label: k.label }))}
                  />
                </Field>

                <Toggle
                  id="flash-attention"
                  checked={flashAttention}
                  onChange={setFlashAttention}
                  label="Flash Attention"
                  description="Fused attention kernel — removes the materialised score buffer."
                />
              </div>
            </Panel>

            <Panel title="Hardware" icon={Server}>
              <div className="space-y-4">
                <Field label="Preset" htmlFor="hardware">
                  <Select
                    id="hardware"
                    value={hardwareId}
                    onChange={setHardwareId}
                    options={HARDWARE.map((h) => ({ value: h.id, label: h.label }))}
                  />
                  <p className="pt-1 text-[11px] leading-snug text-[#8a8a99]">{hardwarePreset.note}</p>
                </Field>

                {isSpark ? (
                  <>
                    <div className="grid grid-cols-2 gap-2 rounded-lg border border-white/10 bg-[#101017] p-3">
                      <div>
                        <p className="text-[11px] text-[#b4b4c2]">Published unified memory</p>
                        <p className="mt-1 font-mono text-sm">{sparkPreset.physicalMemoryGB} GB per node</p>
                      </div>
                      <div>
                        <p className="text-[11px] text-[#b4b4c2]">Local memory bandwidth</p>
                        <p className="mt-1 font-mono text-sm">{sparkPreset.bandwidth} GB/s per node</p>
                      </div>
                    </div>
                    <Field label="Spark placement" htmlFor="spark-placement">
                      <Select id="spark-placement" value={sparkMode} onChange={setSparkMode} options={sparkPlacements} />
                    </Field>
                    <Field label="Node A usable budget (GiB)" htmlFor="spark-budget-a">
                      <SparkBudgetInput
                        id="spark-budget-a"
                        value={sparkBudgetA}
                        onChange={setSparkBudgetA}
                        physicalMemoryGB={sparkPreset.physicalMemoryGB}
                      />
                    </Field>
                    {sparkMode !== 'single' && (
                      <Field label="Node B usable budget (GiB)" htmlFor="spark-budget-b">
                        <SparkBudgetInput
                          id="spark-budget-b"
                          value={sparkBudgetB}
                          onChange={setSparkBudgetB}
                          physicalMemoryGB={sparkPreset.physicalMemoryGB}
                        />
                      </Field>
                    )}
                    <p className="text-[11px] leading-snug text-[#b4b4c2]">
                      {sparkPreset.vram} GiB is an illustrative starting budget per node. Enter the memory available to the workload after host reservations.
                    </p>
                    {sparkMode === 'split' && modelId === 'custom' && (
                      <Field label="Custom model architecture" htmlFor="spark-architecture">
                        <Select
                          id="spark-architecture"
                          value={customArchitecture}
                          onChange={setCustomArchitecture}
                          options={[
                            { value: 'unknown', label: 'Unknown (assume dense)' },
                            { value: 'dense', label: 'Dense layers' },
                            { value: 'unsupported', label: 'Mixture of experts or other non-uniform architecture' },
                          ]}
                        />
                      </Field>
                    )}
                  </>
                ) : hardwareId === 'custom' ? (
                  <>
                    <Field label="Usable VRAM" hint={fmtGB(customVram)} htmlFor="cvram">
                      <Slider id="cvram" min={4} max={256} step={2} value={customVram} onChange={setCustomVram} />
                    </Field>
                    <Field label="Device bandwidth" hint={`${fmtInt(customBandwidth)} GB/s`} htmlFor="cbw">
                      <Slider
                        id="cbw"
                        min={50}
                        max={4000}
                        step={25}
                        value={customBandwidth}
                        onChange={setCustomBandwidth}
                      />
                    </Field>
                  </>
                ) : (
                  <div className="grid grid-cols-2 gap-2">
                    <div
                      className="rounded-lg border px-3 py-2.5"
                      style={{ borderColor: T.border, background: T.surfaceInput }}
                    >
                      <div className="font-mono text-[10px] uppercase tracking-[0.1em] text-[#8a8a99]">
                        {capacityLabel}
                      </div>
                      <div className="mt-1 font-mono text-sm text-[#f2f2f5] tabular-nums">
                        {fmtGB(capacityGB)}
                      </div>
                    </div>
                    <div
                      className="rounded-lg border px-3 py-2.5"
                      style={{ borderColor: T.border, background: T.surfaceInput }}
                    >
                      <div className="font-mono text-[10px] uppercase tracking-[0.1em] text-[#8a8a99]">
                        Device bandwidth
                      </div>
                      <div className="mt-1 font-mono text-sm text-[#f2f2f5] tabular-nums">
                        {fmtInt(bandwidthGBPerSecond)} GB/s
                      </div>
                    </div>
                  </div>
                )}

                {!isSpark && (
                  <Field
                    label="System memory"
                    hint={
                      memoryId === 'custom'
                        ? `${fmtInt(customSystemBandwidth)} GB/s`
                        : `${memoryProfile.bandwidthGBPerSecond} GB/s`
                    }
                    htmlFor="system-memory"
                  >
                    <Select
                      id="system-memory"
                      value={memoryId}
                      onChange={setMemoryId}
                      options={memoryChoices.map((profile) => ({
                        value: profile.id,
                        label:
                          profile.bandwidthGBPerSecond == null
                            ? profile.label
                            : `${profile.label} · ${profile.bandwidthGBPerSecond} GB/s`,
                      }))}
                    />
                    <p className="pt-1 text-[11px] leading-snug text-[#8a8a99]">{memoryProfile.note}</p>
                    {spillReason && (
                      <p className="text-[11px] leading-snug text-[#fab219]">
                        Spill bandwidth inactive: {spillReason}
                      </p>
                    )}
                  </Field>
                )}

                {!isSpark && memoryId === 'custom' && (
                  <Field label="Spill bandwidth" hint={`${fmtInt(customSystemBandwidth)} GB/s`} htmlFor="system-bw">
                    <div className="flex items-center gap-3">
                      <Slider
                        id="system-bw"
                        min={1}
                        max={2000}
                        step={1}
                        value={customSystemBandwidth}
                        onChange={setCustomSystemBandwidth}
                      />
                      <div className="w-28 shrink-0">
                        <NumberInput
                          id="system-bw-value"
                          ariaLabel="Spill bandwidth in GB/s"
                          value={customSystemBandwidth}
                          onChange={setCustomSystemBandwidth}
                          min={1}
                          max={2000}
                          step={1}
                          suffix="GB/s"
                        />
                      </div>
                    </div>
                  </Field>
                )}
              </div>
            </Panel>
          </div>

          {/* ============ dashboard column ============ */}
          {isSpark ? (
            <div>
              <SparkResults
                mode={sparkMode}
                budgets={[Number(sparkBudgetA), Number(sparkBudgetB)]}
                profileInputs={profileInputs}
                architecture={sparkArchitecture}
              />
            </div>
          ) : (
          <div className="space-y-5">
            {/* metric cards */}
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
              <MetricCard
                hero
                icon={MemoryStick}
                label="Total VRAM required"
                value={calc.total.toFixed(1)}
                unit="GB"
                tone={statusTone}
                sub={`${fmtGB(capacityGB)} modeled capacity · ${calc.utilisation.toFixed(0)}% utilised`}
              />
              <MetricCard
                icon={Gauge}
                label={calc.remaining >= 0 ? 'Free VRAM' : 'VRAM deficit'}
                value={Math.abs(calc.remaining).toFixed(1)}
                unit="GB"
                tone={calc.remaining < 0 ? 'critical' : calc.remaining < capacityGB * 0.08 ? 'warning' : 'good'}
                sub={
                  calc.remaining >= 0
                    ? `Modeled headroom. Actual usable memory depends on the runtime and other processes.`
                    : spillReason
                      ? spillReason
                      : calc.cpuOffloadPossible
                        ? `Over budget — at least ~${Math.ceil(calc.offloadFraction * 100)}% of weights would need host RAM`
                        : `KV cache + runtime use ${fmtGB(calc.nonWeightMemory)} — CPU offload cannot make it fit`
                }
              />
              <MetricCard
                icon={TrendingUp}
                label="Bandwidth-model decode estimate"
                value={calc.tps === null ? 'N/A' : `≈${fmtTps(calc.tps)}`}
                unit={calc.tps === null ? undefined : 'tok/s'}
                tone={calc.tps === null ? 'critical' : calc.fits ? 'neutral' : 'warning'}
                sub={
                  calc.fits
                    ? batchSize > 1
                      ? `Modeled aggregate rate ≈${fmtTps(calc.aggregateTps)} tok/s across ${batchSize} streams. Not expected benchmark performance.`
                      : `${fmtInt(bandwidthGBPerSecond)} decimal GB/s converts to ${calc.bandwidthGiBPerSecond.toFixed(1)} GiB/s. Actual decode speed depends on the backend and workload.`
                    : spillReason
                      ? spillReason
                      : calc.cpuOffloadPossible
                        ? `With sufficient host RAM, modeled spill rate at ${fmtInt(assumptions.systemRamBandwidthGBPerSecond)} GB/s system memory; resident estimate ≈${fmtTps(calc.idealTps)} tok/s. Not expected benchmark performance.`
                        : `KV cache plus runtime memory exceed device capacity before weights are loaded.`
                }
              />
            </div>

            {/* capacity meter + stacked breakdown */}
            <Panel
              title="VRAM allocation"
              icon={Activity}
              action={
                <span className="font-mono text-[11px] text-[#8a8a99] tabular-nums">
                  {fmtGB(calc.total)} / {fmtGB(capacityGB)}
                </span>
              }
            >
              {/* pass/fail meter */}
              <div className="mb-5">
                <div className="mb-2 flex items-center justify-between">
                  <span className="font-mono text-[11px] uppercase tracking-[0.12em] text-[#8a8a99]">
                    Capacity
                  </span>
                  <span className="font-mono text-[11px] tabular-nums" style={{ color: statusColor }}>
                    {calc.utilisation.toFixed(1)}% of {hardwarePreset.label}
                  </span>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-full" style={{ background: '#23232c' }}>
                  <div
                    className="h-full rounded-full transition-all duration-300"
                    style={{
                      width: `${Math.min(100, calc.utilisation)}%`,
                      background: statusColor,
                    }}
                  />
                </div>
              </div>

              {/* stacked bar */}
              <div className="h-[128px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    layout="vertical"
                    data={stackData}
                    margin={{ top: 24, right: 16, bottom: 4, left: 14 }}
                    barCategoryGap="30%"
                  >
                    <CartesianGrid horizontal={false} stroke={T.grid} strokeWidth={1} />
                    <XAxis
                      type="number"
                      domain={[0, axisMax]}
                      ticks={niceTicks(axisMax)}
                      tickFormatter={(v) => `${Math.round(v)} GB`}
                      stroke={T.axis}
                      tickLine={false}
                      tick={{ fill: T.inkMuted, fontSize: 11 }}
                      interval={0}
                    />
                    <YAxis type="category" dataKey="name" hide />
                    <Tooltip
                      cursor={{ fill: 'rgba(255,255,255,0.03)' }}
                      content={<ChartTooltip labelText="Allocation" />}
                    />
                    {/* 2px stroke in the surface colour is the gap between
                        touching segments, not a border on the mark. */}
                    <Bar
                      dataKey="weights"
                      name="Model weights"
                      stackId="vram"
                      fill={T.weights}
                      stroke={T.surface}
                      strokeWidth={2}
                      barSize={24}
                      isAnimationActive={false}
                    />
                    <Bar
                      dataKey="kv"
                      name="KV cache"
                      stackId="vram"
                      fill={T.kv}
                      stroke={T.surface}
                      strokeWidth={2}
                      barSize={24}
                      isAnimationActive={false}
                    />
                    <Bar
                      dataKey="overhead"
                      name="Runtime overhead"
                      stackId="vram"
                      fill={T.overhead}
                      stroke={T.surface}
                      strokeWidth={2}
                      barSize={24}
                      radius={[0, 4, 4, 0]}
                      isAnimationActive={false}
                    />
                    <ReferenceLine
                      x={capacityGB}
                      stroke={statusColor}
                      strokeWidth={2}
                      /* Short label so it never runs off the plot when the
                         line sits near the right edge on narrow screens —
                         the meter above names the device in full. */
                      label={{
                        value: fmtGB(capacityGB),
                        position: 'top',
                        fill: statusColor,
                        fontSize: 11,
                        offset: 10,
                      }}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>

              <div className="mt-3 flex flex-wrap gap-x-5 gap-y-2 border-t pt-3" style={{ borderColor: T.border }}>
                <LegendSwatch color={T.weights} label="Model weights" value={fmtGB(calc.weights)} />
                <LegendSwatch color={T.kv} label="KV cache" value={fmtGB(calc.kv)} />
                <LegendSwatch color={T.overhead} label="Runtime overhead" value={fmtGB(calc.overhead)} />
              </div>
            </Panel>

            {/* context scaling */}
            <Panel
              title="Total VRAM vs. context length"
              icon={Rows3}
              action={
                <span className="font-mono text-[11px] text-[#8a8a99] tabular-nums">
                  {calc.maxContext >= 1
                    ? `max ${fmtInt(Math.floor(calc.maxContext))} tok`
                    : 'insufficient memory for weights, runtime and one token'}
                </span>
              }
            >
              <div className="h-[190px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={contextCurve} margin={{ top: 20, right: 16, bottom: 0, left: -8 }}>
                    <defs>
                      <linearGradient id="ctxFill" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="0%" stopColor={T.weights} stopOpacity={0.18} />
                        <stop offset="100%" stopColor={T.weights} stopOpacity={0.02} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid stroke={T.grid} strokeWidth={1} vertical={false} />
                    <XAxis
                      dataKey="label"
                      stroke={T.axis}
                      tickLine={false}
                      tick={{ fill: T.inkMuted, fontSize: 11 }}
                    />
                    <YAxis
                      stroke={T.axis}
                      tickLine={false}
                      axisLine={false}
                      width={68}
                      tick={{ fill: T.inkMuted, fontSize: 11 }}
                      ticks={niceTicks(curveMax)}
                      domain={[0, curveMax]}
                      tickFormatter={(v) => `${Math.round(v)} GB`}
                    />
                    <Tooltip
                      cursor={{ stroke: T.axis, strokeWidth: 1 }}
                      content={({ active, payload, label }) => (
                        <ChartTooltip active={active} payload={payload} labelText={`${label} context`} />
                      )}
                    />
                    <Area
                      type="monotone"
                      dataKey="total"
                      name="Total required"
                      stroke={T.weights}
                      strokeWidth={2}
                      fill="url(#ctxFill)"
                      dot={false}
                      activeDot={{ r: 4, fill: T.weights, stroke: T.surface, strokeWidth: 2 }}
                      isAnimationActive={false}
                    />
                    <ReferenceLine
                      y={capacityGB}
                      stroke={statusColor}
                      strokeWidth={2}
                      strokeDasharray="0"
                      label={{
                        value: `capacity ${fmtGB(capacityGB)}`,
                        position: 'insideTopLeft',
                        fill: statusColor,
                        fontSize: 11,
                      }}
                    />
                    <ReferenceDot
                      x={fmtCtx(context)}
                      y={Number(calc.total.toFixed(3))}
                      r={5}
                      fill={T.weights}
                      stroke={T.surface}
                      strokeWidth={2}
                      isFront
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
              <p className="mt-2 text-[11px] leading-snug text-[#8a8a99]">
                Weights are fixed. The curve includes KV cache and modeled attention scratch at {batchSize} concurrent sequence
                {batchSize === 1 ? '' : 's'}. The marked point is the current {fmtCtx(context)} configuration.
              </p>
            </Panel>

            {/* recommendations */}
            <Panel
              title={calc.fits ? 'Headroom & tuning' : 'Fix this configuration'}
              icon={calc.fits ? Lightbulb : AlertTriangle}
              action={
                <span className="font-mono text-[11px] text-[#8a8a99] tabular-nums">
                  {recommendations.length} suggestion{recommendations.length === 1 ? '' : 's'}
                </span>
              }
            >
              {recommendations.length === 0 ? (
                <p className="text-sm text-[#b4b4c2]">
                  This configuration is balanced — nothing worth changing at these settings.
                </p>
              ) : (
                <ul className="space-y-2.5">
                  {recommendations.map((rec, i) => {
                    const style = toneStyles[rec.tone];
                    const Icon = rec.icon;
                    return (
                      <li
                        key={i}
                        className="flex flex-col gap-3 rounded-lg border p-3 sm:flex-row sm:items-start"
                        style={{ borderColor: T.border, background: T.surfaceInput }}
                      >
                        <span
                          className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md"
                          style={{ background: style.bg }}
                        >
                          <Icon size={14} strokeWidth={2.2} style={{ color: style.color }} aria-hidden="true" />
                        </span>
                        <div className="min-w-0 flex-1">
                          <p className="font-mono text-xs font-semibold text-[#f2f2f5]">{rec.title}</p>
                          <p className="mt-1 text-[12px] leading-relaxed text-[#b4b4c2]">{rec.detail}</p>
                        </div>
                        {rec.action && (
                          <button
                            type="button"
                            onClick={rec.action}
                            className="shrink-0 self-start rounded-md border px-2.5 py-1.5 font-mono text-[11px] text-[#f2f2f5] transition hover:border-[rgba(255,255,255,0.28)] hover:bg-[#1c1c24] focus:outline-none focus-visible:ring-1 focus-visible:ring-[#3987e5]"
                            style={{ borderColor: T.borderStrong }}
                          >
                            {rec.actionLabel}
                          </button>
                        )}
                      </li>
                    );
                  })}
                </ul>
              )}
            </Panel>

            {/* feasibility table */}
            <Panel title="Feasibility breakdown" icon={Rows3}>
              <div className="-mx-4 overflow-x-auto px-4">
                <table className="w-full min-w-[560px] border-collapse text-left">
                  <thead>
                    <tr className="border-b" style={{ borderColor: T.border }}>
                      {['Component', 'Derivation', 'Size', 'Share'].map((h, i) => (
                        <th
                          key={h}
                          className={`pb-2 font-mono text-[10px] uppercase tracking-[0.12em] text-[#8a8a99] ${
                            i >= 2 ? 'text-right' : ''
                          }`}
                        >
                          {h}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {tableRows.map((row) => (
                      <tr key={row.component} className="border-b" style={{ borderColor: T.border }}>
                        <td className="py-2.5 pr-4">
                          <span className="flex items-center gap-2">
                            <span
                              className="h-2.5 w-2.5 shrink-0 rounded-sm"
                              style={{ background: row.color }}
                              aria-hidden="true"
                            />
                            <span className="font-mono text-xs text-[#f2f2f5]">{row.component}</span>
                          </span>
                        </td>
                        <td className="py-2.5 pr-4 text-[11px] text-[#8a8a99]">{row.detail}</td>
                        <td className="py-2.5 pr-4 text-right font-mono text-xs text-[#f2f2f5] tabular-nums">
                          {fmtGB(row.size)}
                        </td>
                        <td className="py-2.5 text-right font-mono text-xs text-[#b4b4c2] tabular-nums">
                          {((row.size / calc.total) * 100).toFixed(0)}%
                        </td>
                      </tr>
                    ))}
                    <tr className="border-b" style={{ borderColor: T.borderStrong }}>
                      <td className="py-2.5 pr-4 font-mono text-xs font-semibold text-[#f2f2f5]">
                        Total required
                      </td>
                      <td className="py-2.5 pr-4 text-[11px] text-[#8a8a99]">
                        weights + KV cache + runtime overhead
                      </td>
                      <td className="py-2.5 pr-4 text-right font-mono text-xs font-semibold text-[#f2f2f5] tabular-nums">
                        {fmtGB(calc.total)}
                      </td>
                      <td className="py-2.5 text-right font-mono text-xs text-[#b4b4c2] tabular-nums">100%</td>
                    </tr>
                    <tr className="border-b" style={{ borderColor: T.border }}>
                      <td className="py-2.5 pr-4 font-mono text-xs text-[#f2f2f5]">Hardware capacity</td>
                      <td className="py-2.5 pr-4 text-[11px] text-[#8a8a99]">
                        {hardwarePreset.label} @ {fmtInt(bandwidthGBPerSecond)} GB/s
                      </td>
                      <td className="py-2.5 pr-4 text-right font-mono text-xs text-[#f2f2f5] tabular-nums">
                        {fmtGB(capacityGB)}
                      </td>
                      <td className="py-2.5 text-right font-mono text-xs text-[#b4b4c2] tabular-nums">
                        {calc.utilisation.toFixed(0)}% used
                      </td>
                    </tr>
                    <tr>
                      <td className="py-2.5 pr-4 font-mono text-xs text-[#f2f2f5]">Verdict</td>
                      <td className="py-2.5 pr-4 text-[11px] text-[#8a8a99]">
                        {calc.fits
                          ? `Within modeled capacity · estimated decode ≈${fmtTps(calc.tps)} tok/s`
                          : spillReason
                            ? `Short by ${fmtGB(Math.abs(calc.remaining))} · ${spillReason}`
                            : calc.cpuOffloadPossible
                              ? `Short by ${fmtGB(Math.abs(calc.remaining))} · estimated host weight share ~${Math.ceil(calc.offloadFraction * 100)}% of weights at ${fmtInt(assumptions.systemRamBandwidthGBPerSecond)} GB/s · estimated rate ≈${fmtTps(calc.tps)} tok/s`
                              : `KV cache + runtime require ${fmtGB(calc.nonWeightMemory)} · CPU offload cannot make this configuration fit`}
                      </td>
                      <td colSpan={2} className="py-2.5 text-right">
                        <span
                          className="inline-flex items-center gap-1.5 rounded-md px-2 py-1 font-mono text-[11px] font-semibold"
                          style={{ background: toneStyles[statusTone].bg, color: statusColor }}
                        >
                          <StatusIcon size={12} strokeWidth={2.4} aria-hidden="true" />
                          {calc.fits ? 'Modeled fit' : 'Over capacity'}
                        </span>
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </Panel>

            {/* assumptions */}
            <div
              className="rounded-xl border p-4"
              style={{ borderColor: T.border, background: T.surface }}
            >
              <div className="flex items-center gap-2">
                <Info size={14} strokeWidth={2} style={{ color: T.inkMuted }} aria-hidden="true" />
                <h2 className="font-mono text-[11px] uppercase tracking-[0.14em] text-[#b4b4c2]">
                  Model assumptions
                </h2>
              </div>
              <ul className="mt-3 grid gap-2 text-[11px] leading-relaxed text-[#8a8a99] sm:grid-cols-2">
                <li>
                  <span className="text-[#b4b4c2]">Weights</span> = params × (bpw ÷ 8) × 1.2, where 1.2 covers
                  allocator padding and fragmentation on load.
                </li>
                <li>
                  <span className="text-[#b4b4c2]">KV cache</span> = 2 × layers × kv-heads × head-dim × context ×
                  batch × bytes-per-element. Grouped-query attention is assumed (8 KV heads).
                </li>
                <li>
                  <span className="text-[#b4b4c2]">Overhead</span> ={' '}
                  {assumptions.marginBuckets
                    .map((bucket) =>
                      bucket.modeled
                        ? `${fmtGB(bucket.gb)} ${bucket.label.toLowerCase()}`
                        : `${bucket.label.toLowerCase()} ${fmtGB(bucket.gb)} (not modeled yet)`,
                    )
                    .join('; ')}
                  . Attention scratch is{' '}
                  {flashAttention
                    ? '0 while Flash Attention is on'
                    : `${fmtGB(calc.attentionScratch)} (${Math.round(calc.attentionScratchFactor * 100)}% of the KV cache) while Flash Attention is off`}
                  . The 1.2× weight factor stays on the weight term. The runtime overhead line totals {fmtGB(calc.overhead)}.
                </li>
                <li>
                  <span className="text-[#b4b4c2]">Bandwidth-model decode estimate</span> = bandwidth in GiB/s ÷ weight
                  footprint in GiB. Manufacturer decimal GB/s is converted to GiB/s first. This model assumes a full padded weight read per step. Actual traffic and compute costs vary.
                </li>
                <li>
                  <span className="text-[#b4b4c2]">CPU weight offload</span>{' · '}
                  {spillReason || `The estimate uses ${assumptions.memory.label} at ${fmtInt(assumptions.systemRamBandwidthGBPerSecond)} GB/s and assumes sufficient host RAM and runtime support.`}
                </li>
                <li>
                  <span className="text-[#b4b4c2]">Backend</span> = {assumptions.backend.label}. {assumptions.backend.note}
                </li>
                <li>
                  Calculated footprints use GiB (2<sup>30</sup> bytes), while hardware preset capacities are compared as
                  listed; the interface labels both as GB. Apple unified-memory presets list practical allocatable shares,
                  while GB10 models published physical unified memory.
                </li>
              </ul>
            </div>
          </div>
          )}
        </div>
      </main>
    </div>
  );
}
