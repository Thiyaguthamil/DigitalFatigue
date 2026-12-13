import React, { useMemo, useState } from 'react';
import { PipelineMode, TrainedPipelineBundle } from '../types/fatigue';
import { ConfusionMatrixView, MultiClassCurveChart } from './Charts';

interface EvaluationViewProps {
  pipeline5: TrainedPipelineBundle;
  pipeline3: TrainedPipelineBundle;
  mode: PipelineMode;
  onModeChange: (mode: PipelineMode) => void;
}

export const EvaluationView: React.FC<EvaluationViewProps> = ({
  pipeline5,
  pipeline3,
  mode,
  onModeChange,
}) => {
  const activePipeline = mode === 'model7_5tier' ? pipeline5 : pipeline3;
  const [selectedAlgo, setSelectedAlgo] = useState<string>('random_forest');
  const [errorFilter, setErrorFilter] = useState<'all' | 'mismatch' | 'match'>('all');

  const selectedBenchmark = useMemo(() => {
    return (
      activePipeline.benchmarks.find((b) => b.algorithmKey === selectedAlgo) ??
      activePipeline.benchmarks[0]
    );
  }, [activePipeline, selectedAlgo]);

  const maxImportance = Math.max(
    0.01,
    ...activePipeline.featureImportances.map((f) => f.importance)
  );

  const filteredErrors = useMemo(() => {
    return activePipeline.errorSamples.filter((row) => {
      if (errorFilter === 'mismatch') return !row.isMatch;
      if (errorFilter === 'match') return row.isMatch;
      return true;
    });
  }, [activePipeline.errorSamples, errorFilter]);

  const mismatchCount = activePipeline.errorSamples.filter((r) => !r.isMatch).length;

  return (
    <div className="space-y-6">
      {/* Mode Switcher Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-200 bg-white px-4 py-3 dark:border-slate-800 dark:bg-slate-900">
        <div className="text-xs text-slate-600 dark:text-slate-300">
          80/20 deterministic split (seed 42):{' '}
          <span className="font-mono font-semibold tabular-nums text-slate-900 dark:text-slate-100">
            {activePipeline.trainCount.toLocaleString()}
          </span>{' '}
          train /{' '}
          <span className="font-mono font-semibold tabular-nums text-slate-900 dark:text-slate-100">
            {activePipeline.testCount.toLocaleString()}
          </span>{' '}
          holdout test samples
        </div>

        <div className="inline-flex rounded-md border border-slate-200 bg-slate-50 p-0.5 dark:border-slate-700 dark:bg-slate-800">
          <button
            type="button"
            onClick={() => onModeChange('model7_5tier')}
            className={`rounded px-3 py-1.5 text-xs font-medium whitespace-nowrap shrink-0 transition ${
              mode === 'model7_5tier'
                ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-700 dark:text-white'
                : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-white'
            }`}
          >
            5-Tier Pipeline (9 Features · model7)
          </button>
          <button
            type="button"
            onClick={() => onModeChange('model6_3tier')}
            className={`rounded px-3 py-1.5 text-xs font-medium whitespace-nowrap shrink-0 transition ${
              mode === 'model6_3tier'
                ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-700 dark:text-white'
                : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-white'
            }`}
          >
            3-Tier Benchmark (12 Features · model6)
          </button>
        </div>
      </div>

      {/* Multi-Model Comparison Table */}
      <section className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
        <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
          <div>
            <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
              Multi-Model Benchmark Comparison
            </h3>
            <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
              Select any classifier row to inspect its holdout confusion matrix below
            </p>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500 dark:border-slate-800 dark:text-slate-400">
                <th className="py-2.5 pr-4 font-medium">Classifier</th>
                <th className="py-2.5 px-3 font-medium">Accuracy</th>
                <th className="py-2.5 px-3 text-right font-medium">Macro F1</th>
                <th className="py-2.5 px-3 text-right font-medium">Precision</th>
                <th className="py-2.5 px-3 text-right font-medium">Recall</th>
                <th className="py-2.5 px-3 text-right font-medium">Fit Time</th>
                <th className="py-2.5 pl-3 font-medium">Configuration</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
              {activePipeline.benchmarks.map((b) => {
                const isSelected = selectedBenchmark.algorithmKey === b.algorithmKey;
                return (
                  <tr
                    key={b.algorithmKey}
                    onClick={() => setSelectedAlgo(b.algorithmKey)}
                    className={`cursor-pointer transition ${
                      isSelected
                        ? 'bg-blue-50/70 dark:bg-blue-950/30'
                        : 'hover:bg-slate-50 dark:hover:bg-slate-800/50'
                    }`}
                  >
                    <td className="py-3 pr-4 font-medium text-slate-900 dark:text-slate-100 whitespace-nowrap">
                      {b.modelName}
                    </td>
                    <td className="py-3 px-3">
                      <div className="flex items-center gap-2.5">
                        <div className="h-2 w-24 overflow-hidden rounded-xs bg-slate-100 dark:bg-slate-800">
                          <div
                            className="h-full bg-blue-600 dark:bg-blue-500"
                            style={{ width: `${(b.accuracy * 100).toFixed(1)}%` }}
                          />
                        </div>
                        <span className="font-mono font-semibold tabular-nums text-slate-900 dark:text-slate-100">
                          {(b.accuracy * 100).toFixed(2)}%
                        </span>
                      </div>
                    </td>
                    <td className="py-3 px-3 text-right font-mono tabular-nums text-slate-700 dark:text-slate-300">
                      {(b.macroF1 * 100).toFixed(1)}%
                    </td>
                    <td className="py-3 px-3 text-right font-mono tabular-nums text-slate-700 dark:text-slate-300">
                      {(b.macroPrecision * 100).toFixed(1)}%
                    </td>
                    <td className="py-3 px-3 text-right font-mono tabular-nums text-slate-700 dark:text-slate-300">
                      {(b.macroRecall * 100).toFixed(1)}%
                    </td>
                    <td className="py-3 px-3 text-right font-mono tabular-nums text-slate-500 dark:text-slate-400">
                      {b.trainTimeMs} ms
                    </td>
                    <td className="py-3 pl-3 text-slate-500 dark:text-slate-400">{b.notes}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Feature Importance + Confusion Matrix */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <section className="rounded-lg border border-slate-200 bg-white p-5 lg:col-span-5 dark:border-slate-800 dark:bg-slate-900">
          <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
            Feature Importance (Random Forest)
          </h3>
          <p className="mt-0.5 mb-4 text-xs text-slate-500 dark:text-slate-400">
            Normalized Gini impurity reduction across all ensemble splits
          </p>

          <div className="space-y-2.5">
            {activePipeline.featureImportances.map((feat) => {
              const pct = (feat.importance / maxImportance) * 100;
              return (
                <div key={feat.key} className="space-y-1">
                  <div className="flex items-baseline justify-between text-xs">
                    <span className="font-medium text-slate-800 dark:text-slate-200">
                      {feat.label}
                    </span>
                    <span className="font-mono tabular-nums text-slate-600 dark:text-slate-400">
                      {(feat.importance * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="h-2 w-full overflow-hidden rounded-xs bg-slate-100 dark:bg-slate-800">
                    <div
                      className="h-full bg-blue-600 dark:bg-blue-500"
                      style={{ width: `${Math.max(2, pct)}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </section>

        <div className="lg:col-span-7">
          <ConfusionMatrixView
            cm={selectedBenchmark.confusionMatrix}
            modelName={selectedBenchmark.modelName}
          />
        </div>
      </div>

      {/* Multi-Class ROC & Precision-Recall Curves */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <MultiClassCurveChart
          kind="roc"
          title="Multi-Class ROC Curves (Random Forest)"
          subtitle="One-vs-Rest sensitivity vs. false positive rate across holdout tiers"
          rocSeries={activePipeline.rocCurves}
        />
        <MultiClassCurveChart
          kind="pr"
          title="Multi-Class Precision-Recall Curves (Random Forest)"
          subtitle="Trade-off between positive predictive precision and class recall"
          prSeries={activePipeline.prCurves}
        />
      </div>

      {/* Error Analysis Table */}
      <section className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
              Holdout Error Analysis (Random Forest)
            </h3>
            <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
              First 120 holdout samples · {mismatchCount} boundary mismatches detected
            </p>
          </div>

          <div className="inline-flex rounded-md border border-slate-200 bg-slate-50 p-0.5 dark:border-slate-700 dark:bg-slate-800">
            {[
              { key: 'all', label: 'All Samples' },
              { key: 'mismatch', label: `Mismatches (${mismatchCount})` },
              { key: 'match', label: 'Correct' },
            ].map((opt) => (
              <button
                key={opt.key}
                type="button"
                onClick={() => setErrorFilter(opt.key as 'all' | 'mismatch' | 'match')}
                className={`rounded px-2.5 py-1 text-xs font-medium whitespace-nowrap shrink-0 transition ${
                  errorFilter === opt.key
                    ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-700 dark:text-white'
                    : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-white'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        <div className="max-h-[380px] overflow-auto">
          <table className="w-full text-left text-xs">
            <thead className="sticky top-0 bg-white dark:bg-slate-900">
              <tr className="border-b border-slate-200 text-slate-500 dark:border-slate-800 dark:text-slate-400">
                <th className="py-2 pr-3 font-medium">ID</th>
                <th className="py-2 pr-3 font-medium">Subject</th>
                <th className="py-2 pr-3 font-medium">Actual Tier</th>
                <th className="py-2 pr-3 font-medium">Predicted Tier</th>
                <th className="py-2 px-2 text-right font-medium">Confidence</th>
                <th className="py-2 px-2 text-right font-medium">Index</th>
                <th className="py-2 px-2 text-right font-medium">Screen hrs</th>
                <th className="py-2 pl-2 text-right font-medium">Sleep hrs</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
              {filteredErrors.slice(0, 40).map((row) => (
                <tr key={row.recordId} className="hover:bg-slate-50 dark:hover:bg-slate-800/50">
                  <td className="py-2 pr-3 font-mono tabular-nums text-slate-500 dark:text-slate-400">
                    #{row.recordId}
                  </td>
                  <td className="py-2 pr-3 font-medium text-slate-900 dark:text-slate-100">
                    {row.subjectName}
                  </td>
                  <td className="py-2 pr-3 text-slate-700 dark:text-slate-300">
                    {row.actual} ·{' '}
                    <span className="text-slate-500 dark:text-slate-400">
                      {row.actualDescription}
                    </span>
                  </td>
                  <td
                    className={`py-2 pr-3 font-medium ${
                      row.isMatch
                        ? 'text-green-600 dark:text-green-400'
                        : 'text-red-600 dark:text-red-400'
                    }`}
                  >
                    {row.predicted}
                    {!row.isMatch && ' (Mismatch)'}
                  </td>
                  <td className="py-2 px-2 text-right font-mono tabular-nums text-slate-700 dark:text-slate-300">
                    {(row.confidence * 100).toFixed(0)}%
                  </td>
                  <td className="py-2 px-2 text-right font-mono tabular-nums text-slate-700 dark:text-slate-300">
                    {row.fatigueIndex.toFixed(2)}
                  </td>
                  <td className="py-2 px-2 text-right font-mono tabular-nums text-slate-700 dark:text-slate-300">
                    {row.dailyUsage.toFixed(1)}
                  </td>
                  <td className="py-2 pl-2 text-right font-mono tabular-nums text-slate-700 dark:text-slate-300">
                    {row.sleepHours.toFixed(1)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
