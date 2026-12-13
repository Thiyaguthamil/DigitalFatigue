import React from 'react';
import { ArrowRight, SlidersHorizontal, BarChart3 } from 'lucide-react';
import { DatasetAnalysisBundle, TrainedPipelineBundle } from '../types/fatigue';
import { TierDistributionChart } from './Charts';

interface OverviewViewProps {
  analysis: DatasetAnalysisBundle;
  pipeline5: TrainedPipelineBundle;
  pipeline3: TrainedPipelineBundle;
  onNavigate: (tab: 'overview' | 'eda' | 'evaluation' | 'predictor' | 'dataset') => void;
}

export const OverviewView: React.FC<OverviewViewProps> = ({
  analysis,
  pipeline5,
  pipeline3,
  onNavigate,
}) => {
  const best3Model = [...pipeline3.benchmarks].sort((a, b) => b.accuracy - a.accuracy)[0];

  return (
    <div className="space-y-6">
      {/* Top KPI Strip (single hairline surface, no nested cards) */}
      <section className="grid grid-cols-1 divide-y divide-slate-200 rounded-lg border border-slate-200 bg-white sm:grid-cols-2 sm:divide-y-0 sm:divide-x lg:grid-cols-4 dark:divide-slate-800 dark:border-slate-800 dark:bg-slate-900">
        <div className="p-5">
          <div className="text-xs font-medium text-slate-500 dark:text-slate-400">
            Validated Cohort Size
          </div>
          <div className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-slate-900 dark:text-slate-100">
            {analysis.summaryStats.totalRows.toLocaleString()}
          </div>
          <div className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            {analysis.sourceFile} · {pipeline5.trainCount.toLocaleString()} train /{' '}
            {pipeline5.testCount.toLocaleString()} test
          </div>
        </div>

        <div className="p-5">
          <div className="text-xs font-medium text-slate-500 dark:text-slate-400">
            Mean Screen Exposure
          </div>
          <div className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-slate-900 dark:text-slate-100">
            {analysis.summaryStats.meanScreenHours.toFixed(2)} hrs/day
          </div>
          <div className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Mean sleep {analysis.summaryStats.meanSleepHours.toFixed(2)} hrs/night
          </div>
        </div>

        <div className="p-5">
          <div className="text-xs font-medium text-slate-500 dark:text-slate-400">
            Elevated Risk Share (High / Very High)
          </div>
          <div className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-amber-600 dark:text-amber-500">
            {analysis.summaryStats.highRiskSharePct.toFixed(1)}%
          </div>
          <div className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Mean fatigue index {analysis.summaryStats.meanFatigueIndex.toFixed(2)}
          </div>
        </div>

        <div className="p-5">
          <div className="text-xs font-medium text-slate-500 dark:text-slate-400">
            Holdout Classification Accuracy
          </div>
          <div className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-blue-600 dark:text-blue-400">
            {(pipeline5.primaryAccuracy * 100).toFixed(1)}%
          </div>
          <div className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            5-Tier RF · {(best3Model.accuracy * 100).toFixed(1)}% on 3-Tier ({best3Model.modelName})
          </div>
        </div>
      </section>

      {/* Distribution + Quick Actions */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="lg:col-span-7">
          <TierDistributionChart
            tiers={analysis.tierCounts5}
            title="5-Tier Digital Fatigue Distribution"
            subtitle="Equal-width classification across MinMax-normalized strain and recovery predictors"
          />
        </div>

        <section className="flex flex-col justify-between rounded-lg border border-slate-200 bg-white p-5 lg:col-span-5 dark:border-slate-800 dark:bg-slate-900">
          <div>
            <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
              Analytical Workflows
            </h3>
            <p className="mt-1 text-xs leading-relaxed text-slate-500 dark:text-slate-400">
              {analysis.datasetSubtitle}. Explore behavioral correlations, benchmark 4 classifiers
              simultaneously, or score an individual profile.
            </p>

            <div className="mt-4 divide-y divide-slate-200 border-t border-slate-200 dark:divide-slate-800 dark:border-slate-800">
              <div className="flex items-center justify-between py-2.5 text-xs">
                <span className="text-slate-600 dark:text-slate-300">Primary Model (model7)</span>
                <span className="font-mono font-medium text-slate-900 dark:text-slate-100">
                  Random Forest · 50 trees · 5 tiers
                </span>
              </div>
              <div className="flex items-center justify-between py-2.5 text-xs">
                <span className="text-slate-600 dark:text-slate-300">Top Driver Feature</span>
                <span className="font-mono font-medium text-slate-900 dark:text-slate-100">
                  {pipeline5.featureImportances[0]?.label} (
                  {((pipeline5.featureImportances[0]?.importance ?? 0) * 100).toFixed(1)}%)
                </span>
              </div>
              <div className="flex items-center justify-between py-2.5 text-xs">
                <span className="text-slate-600 dark:text-slate-300">Median Screen Load</span>
                <span className="font-mono font-medium text-slate-900 dark:text-slate-100">
                  {analysis.boxPlotMinutes.median.toFixed(0)} min/day
                </span>
              </div>
            </div>
          </div>

          <div className="mt-5 flex flex-wrap gap-2.5">
            <button
              type="button"
              onClick={() => onNavigate('predictor')}
              className="inline-flex items-center gap-2 rounded-md bg-blue-600 px-3.5 py-2 text-xs font-medium text-white transition hover:bg-blue-700 whitespace-nowrap shrink-0"
            >
              <SlidersHorizontal className="h-3.5 w-3.5" />
              Open Fatigue Predictor
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => onNavigate('evaluation')}
              className="inline-flex items-center gap-2 rounded-md border border-slate-300 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 transition hover:bg-slate-50 whitespace-nowrap shrink-0 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
            >
              <BarChart3 className="h-3.5 w-3.5" />
              Model Diagnostics
            </button>
          </div>
        </section>
      </div>

      {/* Cohort Segment Tables */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <section className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
          <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
            Fatigue by Cohort Group
          </h3>
          <p className="mt-0.5 mb-3 text-xs text-slate-500 dark:text-slate-400">
            Mean fatigue index and high-risk share across primary demographic groups
          </p>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500 dark:border-slate-800 dark:text-slate-400">
                  <th className="py-2 font-medium">Group</th>
                  <th className="py-2 text-right font-medium">Records</th>
                  <th className="py-2 text-right font-medium">Mean Index</th>
                  <th className="py-2 text-right font-medium">High / Very High</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                {analysis.demographicByGroup.map((row) => (
                  <tr key={row.label} className="hover:bg-slate-50 dark:hover:bg-slate-800/50">
                    <td className="py-2 font-medium text-slate-900 dark:text-slate-100">
                      {row.label}
                    </td>
                    <td className="py-2 text-right font-mono tabular-nums text-slate-600 dark:text-slate-300">
                      {row.count.toLocaleString()}
                    </td>
                    <td className="py-2 text-right font-mono tabular-nums text-slate-900 dark:text-slate-100">
                      {row.avgFatigueIndex.toFixed(2)}
                    </td>
                    <td className="py-2 text-right font-mono tabular-nums text-slate-700 dark:text-slate-300">
                      {row.highRiskPct.toFixed(1)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
          <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
            Fatigue by Primary Usage Context
          </h3>
          <p className="mt-0.5 mb-3 text-xs text-slate-500 dark:text-slate-400">
            Comparison across primary usage purposes or hardware modalities
          </p>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500 dark:border-slate-800 dark:text-slate-400">
                  <th className="py-2 font-medium">Category</th>
                  <th className="py-2 text-right font-medium">Records</th>
                  <th className="py-2 text-right font-medium">Mean Index</th>
                  <th className="py-2 text-right font-medium">High / Very High</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                {analysis.demographicByCategory.map((row) => (
                  <tr key={row.label} className="hover:bg-slate-50 dark:hover:bg-slate-800/50">
                    <td className="py-2 font-medium text-slate-900 dark:text-slate-100">
                      {row.label}
                    </td>
                    <td className="py-2 text-right font-mono tabular-nums text-slate-600 dark:text-slate-300">
                      {row.count.toLocaleString()}
                    </td>
                    <td className="py-2 text-right font-mono tabular-nums text-slate-900 dark:text-slate-100">
                      {row.avgFatigueIndex.toFixed(2)}
                    </td>
                    <td className="py-2 text-right font-mono tabular-nums text-slate-700 dark:text-slate-300">
                      {row.highRiskPct.toFixed(1)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  );
};
