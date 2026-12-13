import React, { useState } from 'react';
import {
  BoxPlotStats,
  ConfusionMatrixResult,
  CorrelationMatrixData,
  PrCurveSeries,
  RocCurveSeries,
  TierCount,
} from '../types/fatigue';

export const TierDistributionChart: React.FC<{
  tiers: TierCount[];
  title: string;
  subtitle?: string;
}> = ({ tiers, title, subtitle }) => {
  const maxCount = Math.max(1, ...tiers.map((t) => t.count));

  return (
    <section className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
      <div className="mb-4 flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
            {title}
          </h3>
          {subtitle && (
            <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">{subtitle}</p>
          )}
        </div>
      </div>

      <div className="space-y-3">
        {tiers.map((item) => {
          const widthPct = (item.count / maxCount) * 100;
          return (
            <div key={item.tier} className="space-y-1">
              <div className="flex items-baseline justify-between gap-3 text-xs">
                <div className="flex items-baseline gap-2 min-w-0">
                  <span
                    className="inline-block h-2.5 w-2.5 shrink-0 rounded-xs"
                    style={{ backgroundColor: item.color }}
                  />
                  <span className="font-medium text-slate-900 dark:text-slate-100 whitespace-nowrap">
                    {item.tier}
                  </span>
                  <span className="truncate text-slate-500 dark:text-slate-400">
                    {item.description}
                  </span>
                </div>
                <div className="font-mono tabular-nums text-slate-700 dark:text-slate-300 whitespace-nowrap shrink-0">
                  {item.count.toLocaleString()} · {item.percentage.toFixed(1)}%
                </div>
              </div>
              <div className="h-2.5 w-full overflow-hidden rounded-xs bg-slate-100 dark:bg-slate-800">
                <div
                  className="h-full transition-all duration-300"
                  style={{
                    width: `${Math.max(2, widthPct)}%`,
                    backgroundColor: item.color,
                  }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
};

export const BoxPlotChart: React.FC<{
  stats: BoxPlotStats;
  unitLabel?: string;
  formulaCaption?: string;
}> = ({
  stats,
  unitLabel = 'minutes/day',
  formulaCaption = '(Daily Usage + Screen Before Bed + Social Media) × 60',
}) => {
  const padLeft = 28;
  const padRight = 28;
  const width = 640;
  const height = 148;
  const plotW = width - padLeft - padRight;

  const minBound = Math.max(0, Math.floor(stats.min * 0.9));
  const maxBound = Math.max(minBound + 1, Math.ceil(stats.max * 1.05));
  const toX = (val: number) => padLeft + ((val - minBound) / (maxBound - minBound)) * plotW;

  const ticks = 6;
  const tickValues = Array.from({ length: ticks + 1 }, (_, i) =>
    Math.round(minBound + ((maxBound - minBound) * i) / ticks)
  );

  // Sample outliers cleanly so dense datasets render crisply
  const visibleOutliers =
    stats.outliers.length > 80
      ? stats.outliers.filter((_, idx) => idx % Math.ceil(stats.outliers.length / 80) === 0)
      : stats.outliers;

  return (
    <section className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
      <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
            Total Screen Exposure Distribution ({unitLabel})
          </h3>
          <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
            Tukey box-and-whisker distribution across {stats.count.toLocaleString()} records ·{' '}
            <span className="font-mono">{formulaCaption}</span>
          </p>
        </div>
        <div className="font-mono text-xs tabular-nums text-slate-500 dark:text-slate-400">
          IQR: {stats.iqr.toFixed(0)} min · Outliers: {stats.outliers.length}
        </div>
      </div>

      <div className="w-full overflow-x-auto">
        <svg viewBox={`0 0 ${width} ${height}`} className="w-full min-w-[460px]">
          {/* Grid lines & ticks */}
          {tickValues.map((tv) => {
            const x = toX(tv);
            return (
              <g key={tv}>
                <line
                  x1={x}
                  y1={20}
                  x2={x}
                  y2={110}
                  stroke="currentColor"
                  className="text-slate-200 dark:text-slate-800"
                  strokeDasharray="3 3"
                />
                <text
                  x={x}
                  y={132}
                  textAnchor="middle"
                  className="fill-slate-500 font-mono text-[10px] dark:fill-slate-400"
                >
                  {tv}
                </text>
              </g>
            );
          })}

          {/* Axis line */}
          <line
            x1={padLeft}
            y1={110}
            x2={width - padRight}
            y2={110}
            stroke="currentColor"
            className="text-slate-300 dark:text-slate-700"
          />

          {/* Whisker horizontal line */}
          <line
            x1={toX(stats.whiskerLow)}
            y1={64}
            x2={toX(stats.whiskerHigh)}
            y2={64}
            stroke="#3B82F6"
            strokeWidth={2}
          />
          {/* Whisker caps */}
          <line
            x1={toX(stats.whiskerLow)}
            y1={48}
            x2={toX(stats.whiskerLow)}
            y2={80}
            stroke="#3B82F6"
            strokeWidth={2}
          />
          <line
            x1={toX(stats.whiskerHigh)}
            y1={48}
            x2={toX(stats.whiskerHigh)}
            y2={80}
            stroke="#3B82F6"
            strokeWidth={2}
          />

          {/* IQR Box */}
          <rect
            x={toX(stats.q1)}
            y={38}
            width={Math.max(2, toX(stats.q3) - toX(stats.q1))}
            height={52}
            rx={3}
            fill="#2563EB"
            fillOpacity={0.16}
            stroke="#2563EB"
            strokeWidth={2}
          />

          {/* Median line */}
          <line
            x1={toX(stats.median)}
            y1={36}
            x2={toX(stats.median)}
            y2={92}
            stroke="#0F172A"
            className="dark:stroke-white"
            strokeWidth={2.5}
          />

          {/* Mean diamond */}
          <polygon
            points={`${toX(stats.mean)},56 ${toX(stats.mean) + 6},64 ${toX(stats.mean)},72 ${
              toX(stats.mean) - 6
            },64`}
            fill="#D97706"
          />

          {/* Outliers */}
          {visibleOutliers.map((val, i) => (
            <circle
              key={`${val}-${i}`}
              cx={toX(val)}
              cy={64 + ((i % 5) - 2) * 3}
              r={2.5}
              fill="#DC2626"
              fillOpacity={0.75}
            />
          ))}
        </svg>
      </div>

      {/* 6-cell summary bar */}
      <div className="mt-3 grid grid-cols-3 gap-3 border-t border-slate-200 pt-3 sm:grid-cols-6 dark:border-slate-800">
        {[
          { label: 'Min', value: `${stats.min.toFixed(0)}m` },
          { label: 'Q1 (25%)', value: `${stats.q1.toFixed(0)}m` },
          { label: 'Median', value: `${stats.median.toFixed(0)}m` },
          { label: 'Mean', value: `${stats.mean.toFixed(0)}m` },
          { label: 'Q3 (75%)', value: `${stats.q3.toFixed(0)}m` },
          { label: 'Max', value: `${stats.max.toFixed(0)}m` },
        ].map((stat) => (
          <div key={stat.label}>
            <div className="text-[11px] text-slate-500 dark:text-slate-400">{stat.label}</div>
            <div className="font-mono text-sm font-semibold tabular-nums text-slate-900 dark:text-slate-100">
              {stat.value}
            </div>
          </div>
        ))}
      </div>
    </section>
  );
};

export const CorrelationHeatmap: React.FC<{
  data: CorrelationMatrixData;
}> = ({ data }) => {
  const [hovered, setHovered] = useState<{ row: number; col: number } | null>(null);
  const { featureLabels, matrix } = data;
  const n = featureLabels.length;

  const getCellStyle = (r: number): React.CSSProperties => {
    const abs = Math.min(1, Math.abs(r));
    if (r >= 0) {
      const alpha = 0.08 + abs * 0.72;
      return { backgroundColor: `rgba(37, 99, 235, ${alpha.toFixed(2)})` };
    }
    const alpha = 0.08 + abs * 0.72;
    return { backgroundColor: `rgba(220, 38, 38, ${alpha.toFixed(2)})` };
  };

  const describeStrength = (r: number) => {
    const abs = Math.abs(r);
    const dir = r >= 0 ? 'Positive' : 'Negative';
    if (abs >= 0.99) return 'Identity';
    if (abs >= 0.6) return `Strong ${dir}`;
    if (abs >= 0.3) return `Moderate ${dir}`;
    if (abs >= 0.1) return `Weak ${dir}`;
    return 'Negligible';
  };

  return (
    <section className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
            Feature Correlation Matrix (Pearson r)
          </h3>
          <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
            Linear associations across {n} normalized behavioral and psychological features
          </p>
        </div>

        <div className="font-mono text-xs tabular-nums text-slate-600 dark:text-slate-300">
          {hovered ? (
            <span>
              {featureLabels[hovered.row]} × {featureLabels[hovered.col]}:{' '}
              <strong className="text-slate-900 dark:text-white">
                r = {matrix[hovered.row][hovered.col] >= 0 ? '+' : ''}
                {matrix[hovered.row][hovered.col].toFixed(3)}
              </strong>{' '}
              ({describeStrength(matrix[hovered.row][hovered.col])})
            </span>
          ) : (
            <span>Hover any cell to inspect Pearson correlation</span>
          )}
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-center">
          <thead>
            <tr>
              <th className="p-1.5 text-left text-[11px] font-medium text-slate-500 dark:text-slate-400">
                Feature
              </th>
              {featureLabels.map((lbl, cIdx) => (
                <th
                  key={lbl}
                  className="min-w-[52px] p-1.5 text-[10px] font-medium text-slate-600 dark:text-slate-300"
                >
                  {lbl}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, rIdx) => (
              <tr key={featureLabels[rIdx]}>
                <td className="whitespace-nowrap pr-2 text-left text-[11px] font-medium text-slate-700 dark:text-slate-300">
                  {featureLabels[rIdx]}
                </td>
                {row.map((val, cIdx) => {
                  const isHighContrast = Math.abs(val) > 0.45;
                  return (
                    <td
                      key={`${rIdx}-${cIdx}`}
                      onMouseEnter={() => setHovered({ row: rIdx, col: cIdx })}
                      onMouseLeave={() => setHovered(null)}
                      style={getCellStyle(val)}
                      className={`border border-white/60 p-1.5 font-mono text-[10px] tabular-nums transition-opacity dark:border-slate-900/70 ${
                        isHighContrast
                          ? 'font-semibold text-white'
                          : 'text-slate-800 dark:text-slate-200'
                      }`}
                    >
                      {val.toFixed(2)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500 dark:text-slate-400">
        <div className="flex items-center gap-4">
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-xs bg-red-600/80" />
            Inverse (-1.0)
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-xs bg-slate-200 dark:bg-slate-700" />
            Uncorrelated (0.0)
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-xs bg-blue-600/80" />
            Direct (+1.0)
          </span>
        </div>
      </div>
    </section>
  );
};

export const MultiClassCurveChart: React.FC<{
  kind: 'roc' | 'pr';
  title: string;
  subtitle: string;
  rocSeries?: RocCurveSeries[];
  prSeries?: PrCurveSeries[];
}> = ({ kind, title, subtitle, rocSeries = [], prSeries = [] }) => {
  const [activeLabel, setActiveLabel] = useState<string | null>(null);
  const w = 440;
  const h = 300;
  const padL = 42;
  const padR = 16;
  const padT = 14;
  const padB = 34;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const toX = (x: number) => padL + x * plotW;
  const toY = (y: number) => padT + (1 - y) * plotH;

  const ticks = [0, 0.25, 0.5, 0.75, 1];

  return (
    <section className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
      <div className="mb-3">
        <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
          {title}
        </h3>
        <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">{subtitle}</p>
      </div>

      <svg viewBox={`0 0 ${w} ${h}`} className="w-full">
        {ticks.map((t) => (
          <g key={t}>
            <line
              x1={padL}
              y1={toY(t)}
              x2={w - padR}
              y2={toY(t)}
              stroke="currentColor"
              className="text-slate-200 dark:text-slate-800"
              strokeDasharray="3 3"
            />
            <line
              x1={toX(t)}
              y1={padT}
              x2={toX(t)}
              y2={h - padB}
              stroke="currentColor"
              className="text-slate-200 dark:text-slate-800"
              strokeDasharray="3 3"
            />
            <text
              x={padL - 8}
              y={toY(t) + 3}
              textAnchor="end"
              className="fill-slate-500 font-mono text-[10px] dark:fill-slate-400"
            >
              {t.toFixed(2)}
            </text>
            <text
              x={toX(t)}
              y={h - padB + 14}
              textAnchor="middle"
              className="fill-slate-500 font-mono text-[10px] dark:fill-slate-400"
            >
              {t.toFixed(2)}
            </text>
          </g>
        ))}

        {/* Axes */}
        <line
          x1={padL}
          y1={padT}
          x2={padL}
          y2={h - padB}
          stroke="currentColor"
          className="text-slate-300 dark:text-slate-700"
        />
        <line
          x1={padL}
          y1={h - padB}
          x2={w - padR}
          y2={h - padB}
          stroke="currentColor"
          className="text-slate-300 dark:text-slate-700"
        />

        {/* Diagonal baseline for ROC */}
        {kind === 'roc' && (
          <line
            x1={toX(0)}
            y1={toY(0)}
            x2={toX(1)}
            y2={toY(1)}
            stroke="currentColor"
            className="text-slate-400 dark:text-slate-600"
            strokeDasharray="5 4"
            strokeWidth={1.25}
          />
        )}

        {/* Curves */}
        {kind === 'roc'
          ? rocSeries.map((s) => {
              const d = s.points
                .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${toX(p.fpr).toFixed(1)} ${toY(p.tpr).toFixed(1)}`)
                .join(' ');
              const isDimmed = activeLabel !== null && activeLabel !== s.label;
              return (
                <path
                  key={s.label}
                  d={d}
                  fill="none"
                  stroke={s.color}
                  strokeWidth={activeLabel === s.label ? 3 : 2}
                  strokeOpacity={isDimmed ? 0.22 : 0.95}
                />
              );
            })
          : prSeries.map((s) => {
              const d = s.points
                .map(
                  (p, idx) =>
                    `${idx === 0 ? 'M' : 'L'} ${toX(p.recall).toFixed(1)} ${toY(p.precision).toFixed(1)}`
                )
                .join(' ');
              const isDimmed = activeLabel !== null && activeLabel !== s.label;
              return (
                <path
                  key={s.label}
                  d={d}
                  fill="none"
                  stroke={s.color}
                  strokeWidth={activeLabel === s.label ? 3 : 2}
                  strokeOpacity={isDimmed ? 0.22 : 0.95}
                />
              );
            })}

        {/* Axis Titles */}
        <text
          x={padL + plotW / 2}
          y={h - 4}
          textAnchor="middle"
          className="fill-slate-600 text-[10px] font-medium dark:fill-slate-400"
        >
          {kind === 'roc' ? 'False Positive Rate' : 'Recall'}
        </text>
        <text
          x={12}
          y={padT + plotH / 2}
          textAnchor="middle"
          transform={`rotate(-90 12 ${padT + plotH / 2})`}
          className="fill-slate-600 text-[10px] font-medium dark:fill-slate-400"
        >
          {kind === 'roc' ? 'True Positive Rate' : 'Precision'}
        </text>
      </svg>

      {/* Interactive legend */}
      <div className="mt-3 grid grid-cols-1 gap-1.5 border-t border-slate-200 pt-3 sm:grid-cols-2 dark:border-slate-800">
        {kind === 'roc'
          ? rocSeries.map((s) => (
              <button
                key={s.label}
                type="button"
                onMouseEnter={() => setActiveLabel(s.label)}
                onMouseLeave={() => setActiveLabel(null)}
                className="flex items-center justify-between rounded px-2 py-1 text-left text-xs hover:bg-slate-100 dark:hover:bg-slate-800"
              >
                <span className="flex items-center gap-2 text-slate-700 dark:text-slate-300">
                  <span
                    className="inline-block h-2.5 w-2.5 shrink-0 rounded-xs"
                    style={{ backgroundColor: s.color }}
                  />
                  {s.label}
                </span>
                <span className="font-mono font-medium tabular-nums text-slate-900 dark:text-slate-100">
                  AUC {s.auc.toFixed(3)}
                </span>
              </button>
            ))
          : prSeries.map((s) => (
              <button
                key={s.label}
                type="button"
                onMouseEnter={() => setActiveLabel(s.label)}
                onMouseLeave={() => setActiveLabel(null)}
                className="flex items-center justify-between rounded px-2 py-1 text-left text-xs hover:bg-slate-100 dark:hover:bg-slate-800"
              >
                <span className="flex items-center gap-2 text-slate-700 dark:text-slate-300">
                  <span
                    className="inline-block h-2.5 w-2.5 shrink-0 rounded-xs"
                    style={{ backgroundColor: s.color }}
                  />
                  {s.label}
                </span>
                <span className="font-mono font-medium tabular-nums text-slate-900 dark:text-slate-100">
                  AP {s.averagePrecision.toFixed(3)}
                </span>
              </button>
            ))}
      </div>
    </section>
  );
};

export const ConfusionMatrixView: React.FC<{
  cm: ConfusionMatrixResult;
  modelName: string;
}> = ({ cm, modelName }) => {
  const maxCell = Math.max(1, ...cm.matrix.flat());

  return (
    <section className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
      <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <h3 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
            Confusion Matrix ({modelName})
          </h3>
          <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
            Rows represent ground-truth tiers; columns represent holdout predictions (n ={' '}
            {cm.total.toLocaleString()})
          </p>
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-center">
          <thead>
            <tr>
              <th className="p-2 text-left text-[11px] font-medium text-slate-500 dark:text-slate-400">
                Actual \ Predicted
              </th>
              {cm.labels.map((lbl) => (
                <th
                  key={lbl}
                  className="p-2 text-xs font-medium text-slate-700 dark:text-slate-300 whitespace-nowrap"
                >
                  {lbl}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {cm.matrix.map((row, rIdx) => {
              const rowTotal = Math.max(
                1,
                row.reduce((a, b) => a + b, 0)
              );
              return (
                <tr key={cm.labels[rIdx]}>
                  <td className="whitespace-nowrap py-2 pr-3 text-left text-xs font-medium text-slate-700 dark:text-slate-300">
                    {cm.labels[rIdx]}
                  </td>
                  {row.map((count, cIdx) => {
                    const isDiag = rIdx === cIdx;
                    const intensity = count / maxCell;
                    const rowShare = (count / rowTotal) * 100;
                    const bg = isDiag
                      ? `rgba(37, 99, 235, ${(0.12 + intensity * 0.72).toFixed(2)})`
                      : count > 0
                        ? `rgba(217, 119, 6, ${(0.08 + intensity * 0.45).toFixed(2)})`
                        : 'transparent';
                    const darkText = isDiag && intensity > 0.45;
                    return (
                      <td
                        key={`${rIdx}-${cIdx}`}
                        style={{ backgroundColor: bg }}
                        className={`border border-slate-200 px-3 py-2.5 font-mono tabular-nums dark:border-slate-800 ${
                          darkText
                            ? 'text-white'
                            : 'text-slate-900 dark:text-slate-100'
                        }`}
                      >
                        <div className="text-sm font-semibold">{count}</div>
                        <div
                          className={`text-[10px] ${
                            darkText ? 'text-blue-100' : 'text-slate-500 dark:text-slate-400'
                          }`}
                        >
                          {rowShare.toFixed(0)}%
                        </div>
                      </td>
                    );
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
};
