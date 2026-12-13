import React, { useMemo, useState } from 'react';
import { DatasetAnalysisBundle } from '../types/fatigue';
import { BoxPlotChart, CorrelationHeatmap, TierDistributionChart } from './Charts';

interface EdaViewProps {
  analysis: DatasetAnalysisBundle;
}

export const EdaView: React.FC<EdaViewProps> = ({ analysis }) => {
  const [featureScope, setFeatureScope] = useState<'9' | '12'>('9');
  const [tierView, setTierView] = useState<'5tier' | '3tier'>('5tier');

  const correlationData = featureScope === '9' ? analysis.correlation9 : analysis.correlation12;

  const topCorrelations = useMemo(() => {
    const pairs: { a: string; b: string; r: number }[] = [];
    const { featureLabels, matrix } = correlationData;
    for (let i = 0; i < matrix.length; i++) {
      for (let j = i + 1; j < matrix.length; j++) {
        pairs.push({
          a: featureLabels[i],
          b: featureLabels[j],
          r: matrix[i][j],
        });
      }
    }
    return pairs.sort((x, y) => Math.abs(y.r) - Math.abs(x.r)).slice(0, 6);
  }, [correlationData]);

  const boxFormula =
    analysis.datasetId === 'data2'
      ? '(Daily Usage + Screen Before Bed + Social Media) × 60'
      : '(Device Hours × 60) + Social Media Mins';

  return (
    <div className="space-y-6">
      {/* Controls bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-200 bg-white px-4 py-3 dark:border-slate-800 dark:bg-slate-900">
        <div className="text-xs text-slate-600 dark:text-slate-300">
          Exploratory statistics computed live over{' '}
          <span className="font-mono font-semibold tabular-nums text-slate-900 dark:text-slate-100">
            {analysis.records.length.toLocaleString()}
          </span>{' '}
          cleaned records from <span className="font-mono">{analysis.sourceFile}</span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-md border border-slate-200 bg-slate-50 p-0.5 dark:border-slate-700 dark:bg-slate-800">
            <button
              type="button"
              onClick={() => setTierView('5tier')}
              className={`rounded px-2.5 py-1 text-xs font-medium whitespace-nowrap shrink-0 transition ${
                tierView === '5tier'
                  ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-700 dark:text-white'
                  : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-white'
              }`}
            >
              5-Tier Target (model7)
            </button>
            <button
              type="button"
              onClick={() => setTierView('3tier')}
              className={`rounded px-2.5 py-1 text-xs font-medium whitespace-nowrap shrink-0 transition ${
                tierView === '3tier'
                  ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-700 dark:text-white'
                  : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-white'
              }`}
            >
              3-Tier Target (model6)
            </button>
          </div>

          <div className="inline-flex rounded-md border border-slate-200 bg-slate-50 p-0.5 dark:border-slate-700 dark:bg-slate-800">
            <button
              type="button"
              onClick={() => setFeatureScope('9')}
              className={`rounded px-2.5 py-1 text-xs font-medium whitespace-nowrap shrink-0 transition ${
                featureScope === '9'
                  ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-700 dark:text-white'
                  : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-white'
              }`}
            >
              9 Core Features
            </button>
            <button
              type="button"
              onClick={() => setFeatureScope('12')}
              className={`rounded px-2.5 py-1 text-xs font-medium whitespace-nowrap shrink-0 transition ${
                featureScope === '12'
                  ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-700 dark:text-white'
                  : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-white'
              }`}
            >
              12 Extended Features
            </button>
          </div>
        </div>
      </div>

      {/* Box Plot + Target Distribution */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="lg:col-span-7">
          <BoxPlotChart stats={analysis.boxPlotMinutes} formulaCaption={boxFormula} />
        </div>
        <div className="lg:col-span-5">
          <TierDistributionChart
            tiers={tierView === '5tier' ? analysis.tierCounts5 : analysis.tierCounts3}
            title={
              tierView === '5tier'
                ? 'Target Distribution (5-Tier Descriptive)'
                : 'Target Distribution (3-Tier Fixed Bins)'
            }
            subtitle={
              tierView === '5tier'
                ? 'Equal-width binning on 9-feature fatigue index'
                : 'Equal-width binning on 12-feature fatigue index'
            }
          />
        </div>
      </div>

      {/* Correlation Heatmap + Strongest Feature Pairs */}
      <CorrelationHeatmap data={correlationData} />

      <section className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
        <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
          Strongest Feature Associations
        </h3>
        <p className="mt-0.5 mb-3 text-xs text-slate-500 dark:text-slate-400">
          Top pairwise Pearson correlation magnitudes across the selected {featureScope}-feature set
        </p>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {topCorrelations.map((pair) => {
            const isPositive = pair.r >= 0;
            return (
              <div
                key={`${pair.a}-${pair.b}`}
                className="flex items-center justify-between rounded-md border border-slate-200 px-3.5 py-2.5 dark:border-slate-800"
              >
                <div className="text-xs font-medium text-slate-800 dark:text-slate-200">
                  {pair.a} <span className="text-slate-400">×</span> {pair.b}
                </div>
                <div
                  className={`font-mono text-xs font-semibold tabular-nums ${
                    isPositive
                      ? 'text-blue-600 dark:text-blue-400'
                      : 'text-red-600 dark:text-red-400'
                  }`}
                >
                  {isPositive ? '+' : ''}
                  {pair.r.toFixed(3)}
                </div>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
};
