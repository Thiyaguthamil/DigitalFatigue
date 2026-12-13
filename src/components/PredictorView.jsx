import { useEffect, useState } from 'react';
import { RotateCcw, Sparkles } from 'lucide-react';
import { fetchPrediction } from '../api';

export const PredictorView = ({ analysis, mode, onModeChange }) => {
  const activeSpecs = mode === 'model7_5tier' ? analysis.features9 : analysis.features12;

  const buildDefaults = (preset) => {
    const out = {};
    for (const spec of analysis.features12) {
      const bound = analysis.bounds12[spec.key];
      const mid = (bound.min + bound.max) * 0.5;
      if (preset === 'mean') {
        out[spec.key] = spec.defaultValue;
      } else if (preset === 'low') {
        out[spec.key] =
          spec.direction === 'strain'
            ? Number((bound.min + (bound.max - bound.min) * 0.2).toFixed(1))
            : Number((bound.min + (bound.max - bound.min) * 0.85).toFixed(1));
      } else if (preset === 'moderate') {
        out[spec.key] = Number(mid.toFixed(1));
      } else {
        out[spec.key] =
          spec.direction === 'strain'
            ? Number((bound.min + (bound.max - bound.min) * 0.85).toFixed(1))
            : Number((bound.min + (bound.max - bound.min) * 0.2).toFixed(1));
      }
    }
    return out;
  };

  const [values, setValues] = useState(() => buildDefaults('mean'));
  const [prediction, setPrediction] = useState(null);
  const [predLoading, setPredLoading] = useState(true);
  const [predError, setPredError] = useState(null);

  // Reset defaults cleanly if dataset switches
  useEffect(() => {
    setValues(buildDefaults('mean'));
    setPrediction(null);
  }, [analysis.datasetId]);

  // Debounced server-side inference
  useEffect(() => {
    let cancelled = false;
    setPredLoading(true);
    setPredError(null);

    const handle = setTimeout(async () => {
      try {
        const result = await fetchPrediction(analysis.datasetId, mode, values);
        if (!cancelled) {
          setPrediction(result);
          setPredError(null);
        }
      } catch (err) {
        if (!cancelled) {
          setPredError(err instanceof Error ? err.message : 'Prediction failed.');
        }
      } finally {
        if (!cancelled) setPredLoading(false);
      }
    }, 120);

    return () => {
      cancelled = true;
      clearTimeout(handle);
    };
  }, [analysis.datasetId, mode, values]);

  const tierColor = prediction
    ? prediction.probabilities.find((p) => p.tier === prediction.predictedTier)?.color ?? '#2563EB'
    : '#2563EB';

  const handleChange = (key, nextVal) => {
    setValues((prev) => ({ ...prev, [key]: nextVal }));
  };

  return (
    <div className="space-y-6">
      {/* Top Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-200 bg-white px-4 py-3 dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-medium text-slate-500 dark:text-slate-400">
            Load Scenario:
          </span>
          <button
            type="button"
            onClick={() => setValues(buildDefaults('low'))}
            className="rounded border border-slate-200 px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50 whitespace-nowrap shrink-0 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
          >
            Well-Rested Baseline
          </button>
          <button
            type="button"
            onClick={() => setValues(buildDefaults('moderate'))}
            className="rounded border border-slate-200 px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50 whitespace-nowrap shrink-0 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
          >
            Moderate Screen Load
          </button>
          <button
            type="button"
            onClick={() => setValues(buildDefaults('high'))}
            className="rounded border border-slate-200 px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50 whitespace-nowrap shrink-0 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
          >
            High Late-Night Strain
          </button>
          <button
            type="button"
            onClick={() => setValues(buildDefaults('mean'))}
            className="inline-flex items-center gap-1 rounded px-2.5 py-1 text-xs font-medium text-slate-500 hover:text-slate-900 whitespace-nowrap shrink-0 dark:text-slate-400 dark:hover:text-white"
          >
            <RotateCcw className="h-3 w-3" />
            Reset
          </button>
        </div>

        <div className="inline-flex rounded-md border border-slate-200 bg-slate-50 p-0.5 dark:border-slate-700 dark:bg-slate-800">
          <button
            type="button"
            onClick={() => onModeChange('model7_5tier')}
            className={`rounded px-2.5 py-1 text-xs font-medium whitespace-nowrap shrink-0 transition ${
              mode === 'model7_5tier'
                ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-700 dark:text-white'
                : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-white'
            }`}
          >
            5-Tier (9 Features)
          </button>
          <button
            type="button"
            onClick={() => onModeChange('model6_3tier')}
            className={`rounded px-2.5 py-1 text-xs font-medium whitespace-nowrap shrink-0 transition ${
              mode === 'model6_3tier'
                ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-700 dark:text-white'
                : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-white'
            }`}
          >
            3-Tier (12 Features)
          </button>
        </div>
      </div>

      {/* Main Split Workspace */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left: Input Sliders */}
        <section className="rounded-lg border border-slate-200 bg-white p-5 lg:col-span-7 dark:border-slate-800 dark:bg-slate-900">
          <div className="mb-4">
            <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
              Behavioral & Wellness Profile Inputs
            </h3>
            <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
              Adjust daily usage, sleep recovery, and psychological ratings to evaluate fatigue
              classification in real time
            </p>
          </div>

          <div className="grid grid-cols-1 gap-x-6 gap-y-4 sm:grid-cols-2">
            {activeSpecs.map((spec) => {
              const current = values[spec.key] ?? spec.defaultValue;
              return (
                <div key={spec.key} className="space-y-1.5">
                  <div className="flex items-baseline justify-between gap-2">
                    <label
                      htmlFor={`input-${spec.key}`}
                      className="text-xs font-medium text-slate-800 dark:text-slate-200"
                    >
                      {spec.label}
                    </label>
                    <div className="flex items-center gap-1.5">
                      <input
                        id={`input-${spec.key}`}
                        type="number"
                        min={spec.min}
                        max={spec.max}
                        step={spec.step}
                        value={current}
                        onChange={(e) => {
                          const parsed = parseFloat(e.target.value);
                          if (Number.isFinite(parsed)) {
                            handleChange(
                              spec.key,
                              Math.min(spec.max, Math.max(spec.min, parsed))
                            );
                          }
                        }}
                        className="w-16 rounded border border-slate-200 bg-slate-50 px-1.5 py-0.5 text-right font-mono text-xs tabular-nums text-slate-900 focus:border-blue-500 focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
                      />
                      <span className="text-[11px] text-slate-400">{spec.unit}</span>
                    </div>
                  </div>
                  <input
                    type="range"
                    min={spec.min}
                    max={spec.max}
                    step={spec.step}
                    value={current}
                    onChange={(e) => handleChange(spec.key, parseFloat(e.target.value))}
                    className="h-1.5 w-full cursor-pointer accent-blue-600"
                  />
                  <div className="flex justify-between text-[10px] text-slate-400">
                    <span>{spec.direction === 'protective' ? 'Protective factor' : 'Strain factor'}</span>
                    <span className="font-mono tabular-nums">
                      {spec.min} – {spec.max}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        </section>

        {/* Right: Live Random Forest Inference & Attribution */}
        <section className="space-y-6 rounded-lg border border-slate-200 bg-white p-5 lg:col-span-5 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-500 dark:text-slate-400">
              Predicted Digital Fatigue Level
            </span>
            <span className="inline-flex items-center gap-1 font-mono text-xs text-blue-600 dark:text-blue-400">
              <Sparkles className="h-3.5 w-3.5" />
              Random Forest Inference
            </span>
          </div>

          {!prediction ? (
            <div className="flex min-h-[220px] items-center justify-center px-4 text-center text-xs text-slate-500 dark:text-slate-400">
              {predError
                ? `Prediction unavailable: ${predError}`
                : predLoading
                  ? 'Computing fatigue prediction…'
                  : 'Adjust inputs to generate a prediction.'}
            </div>
          ) : (
            <>
              <div>
                <div className="mt-2 flex items-baseline gap-3">
                  <div
                    className="font-display text-3xl font-bold tracking-tight"
                    style={{ color: tierColor }}
                  >
                    {prediction.predictedTier}
                  </div>
                  <div className="text-sm font-medium text-slate-700 dark:text-slate-300">
                    {prediction.description}
                  </div>
                </div>

                {/* Continuum Gauge */}
                <div className="mt-4 space-y-1.5">
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-500 dark:text-slate-400">Computed Fatigue Index</span>
                    <span className="font-mono font-semibold tabular-nums text-slate-900 dark:text-slate-100">
                      {prediction.fatigueIndex.toFixed(2)} ({prediction.normalizedRiskPct.toFixed(0)}th
                      pct span)
                    </span>
                  </div>
                  <div className="h-2.5 w-full overflow-hidden rounded-xs bg-slate-100 dark:bg-slate-800">
                    <div
                      className="h-full transition-all duration-300"
                      style={{
                        width: `${Math.max(4, prediction.normalizedRiskPct)}%`,
                        backgroundColor: tierColor,
                      }}
                    />
                  </div>
                </div>
              </div>

              {/* Probability Distribution */}
              <div className="border-t border-slate-200 pt-4 dark:border-slate-800">
                <h4 className="mb-3 text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
                  Class Probability Distribution
                </h4>
                <div className="space-y-2.5">
                  {prediction.probabilities.map((p) => (
                    <div key={p.tier} className="space-y-1">
                      <div className="flex justify-between text-xs">
                        <span className="font-medium text-slate-800 dark:text-slate-200">{p.tier}</span>
                        <span className="font-mono tabular-nums text-slate-700 dark:text-slate-300">
                          {(p.probability * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="h-2 w-full overflow-hidden rounded-xs bg-slate-100 dark:bg-slate-800">
                        <div
                          className="h-full transition-all duration-300"
                          style={{
                            width: `${Math.max(1.5, p.probability * 100)}%`,
                            backgroundColor: p.color,
                          }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Driver Attribution */}
              <div className="border-t border-slate-200 pt-4 dark:border-slate-800">
                <h4 className="mb-3 text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
                  Normalized Factor Attribution
                </h4>
                <div className="divide-y divide-slate-100 dark:divide-slate-800/70">
                  {prediction.contributions.slice(0, 6).map((c) => {
                    const isStrain = c.scaledContribution >= 0;
                    return (
                      <div key={c.key} className="flex items-center justify-between py-2 text-xs">
                        <div>
                          <span className="font-medium text-slate-800 dark:text-slate-200">
                            {c.label}
                          </span>
                          <span className="ml-2 font-mono text-[11px] tabular-nums text-slate-400">
                            {c.rawValue} {c.unit}
                          </span>
                        </div>
                        <span
                          className={`font-mono font-semibold tabular-nums ${
                            isStrain
                              ? 'text-red-600 dark:text-red-400'
                              : 'text-green-600 dark:text-green-400'
                          }`}
                        >
                          {isStrain ? '+' : ''}
                          {c.scaledContribution.toFixed(2)} {isStrain ? 'strain' : 'buffer'}
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>
            </>
          )}
        </section>
      </div>
    </div>
  );
};
