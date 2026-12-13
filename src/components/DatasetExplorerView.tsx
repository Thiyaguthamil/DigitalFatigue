import React, { useMemo, useState } from 'react';
import { Download, Search, ChevronLeft, ChevronRight } from 'lucide-react';
import { DatasetAnalysisBundle, TIER5_LABELS } from '../types/fatigue';

interface DatasetExplorerViewProps {
  analysis: DatasetAnalysisBundle;
}

export const DatasetExplorerView: React.FC<DatasetExplorerViewProps> = ({ analysis }) => {
  const [query, setQuery] = useState('');
  const [tierFilter, setTierFilter] = useState<string>('ALL');
  const [page, setPage] = useState(1);
  const pageSize = 25;

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return analysis.records.filter((r) => {
      if (tierFilter !== 'ALL' && r.fatigueTier5 !== tierFilter) return false;
      if (!q) return true;
      return (
        String(r.id).includes(q) ||
        r.name.toLowerCase().includes(q) ||
        r.groupLabel.toLowerCase().includes(q) ||
        r.categoryLabel.toLowerCase().includes(q) ||
        r.fatigueTier5.toLowerCase().includes(q)
      );
    });
  }, [analysis.records, query, tierFilter]);

  const totalPages = Math.max(1, Math.ceil(filtered.length / pageSize));
  const safePage = Math.min(page, totalPages);
  const pageRows = filtered.slice((safePage - 1) * pageSize, safePage * pageSize);

  const handleExportCsv = () => {
    const featureKeys = analysis.features9.map((f) => f.key);
    const header = [
      'id',
      'subject',
      'age',
      'gender',
      'group',
      'category',
      ...featureKeys,
      'total_spent_minutes',
      'fatigue_index',
      'fatigue_level',
      'fatigue_description',
    ].join(',');

    const lines = filtered.map((r) =>
      [
        r.id,
        `"${r.name.replace(/"/g, '""')}"`,
        r.age,
        `"${r.gender}"`,
        `"${r.groupLabel}"`,
        `"${r.categoryLabel}"`,
        ...featureKeys.map((k) => r.features[k]),
        r.totalSpentMinutes.toFixed(1),
        r.fatigueIndex5.toFixed(4),
        r.fatigueTier5,
        `"${r.fatigueDescription5}"`,
      ].join(',')
    );

    const blob = new Blob([[header, ...lines].join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `enriched_${analysis.datasetId}_fatigue_scores.csv`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-4">
      {/* Filter & Search Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-200 bg-white px-4 py-3 dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-center gap-3">
          <div className="relative">
            <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
            <input
              type="text"
              value={query}
              onChange={(e) => {
                setQuery(e.target.value);
                setPage(1);
              }}
              placeholder="Search ID, name, group..."
              className="w-56 rounded-md border border-slate-200 bg-slate-50 py-1.5 pl-8 pr-3 text-xs text-slate-900 placeholder:text-slate-400 focus:border-blue-500 focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
            />
          </div>

          <div className="inline-flex flex-wrap rounded-md border border-slate-200 bg-slate-50 p-0.5 dark:border-slate-700 dark:bg-slate-800">
            {['ALL', ...TIER5_LABELS].map((tier) => (
              <button
                key={tier}
                type="button"
                onClick={() => {
                  setTierFilter(tier);
                  setPage(1);
                }}
                className={`rounded px-2.5 py-1 text-xs font-medium whitespace-nowrap shrink-0 transition ${
                  tierFilter === tier
                    ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-700 dark:text-white'
                    : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-white'
                }`}
              >
                {tier === 'ALL' ? 'All Tiers' : tier}
              </button>
            ))}
          </div>
        </div>

        <button
          type="button"
          onClick={handleExportCsv}
          className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 whitespace-nowrap shrink-0 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
        >
          <Download className="h-3.5 w-3.5" />
          Export CSV ({filtered.length.toLocaleString()})
        </button>
      </div>

      {/* Data Grid */}
      <section className="overflow-hidden rounded-lg border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50/80 text-slate-500 dark:border-slate-800 dark:bg-slate-800/40 dark:text-slate-400">
                <th className="py-2.5 pl-4 pr-2 font-medium">ID</th>
                <th className="py-2.5 px-2 font-medium">Subject</th>
                <th className="py-2.5 px-2 font-medium">Group</th>
                <th className="py-2.5 px-2 font-medium">Category</th>
                {analysis.features9.slice(0, 5).map((f) => (
                  <th key={f.key} className="py-2.5 px-2 text-right font-medium whitespace-nowrap">
                    {f.shortLabel}
                  </th>
                ))}
                <th className="py-2.5 px-2 text-right font-medium whitespace-nowrap">Screen Mins</th>
                <th className="py-2.5 px-2 text-right font-medium whitespace-nowrap">Fatigue Index</th>
                <th className="py-2.5 pl-2 pr-4 font-medium whitespace-nowrap">Classification</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
              {pageRows.length === 0 ? (
                <tr>
                  <td
                    colSpan={12}
                    className="py-10 text-center text-xs text-slate-500 dark:text-slate-400"
                  >
                    No records match your current search or fatigue tier filter.
                  </td>
                </tr>
              ) : (
                pageRows.map((r) => (
                  <tr key={r.id} className="hover:bg-slate-50 dark:hover:bg-slate-800/50">
                    <td className="py-2.5 pl-4 pr-2 font-mono tabular-nums text-slate-500 dark:text-slate-400">
                      #{r.id}
                    </td>
                    <td className="py-2.5 px-2 font-medium text-slate-900 dark:text-slate-100 whitespace-nowrap">
                      {r.name}
                    </td>
                    <td className="py-2.5 px-2 text-slate-600 dark:text-slate-300 whitespace-nowrap">
                      {r.groupLabel}
                    </td>
                    <td className="py-2.5 px-2 text-slate-600 dark:text-slate-300 whitespace-nowrap">
                      {r.categoryLabel}
                    </td>
                    {analysis.features9.slice(0, 5).map((f) => (
                      <td
                        key={f.key}
                        className="py-2.5 px-2 text-right font-mono tabular-nums text-slate-700 dark:text-slate-300"
                      >
                        {r.features[f.key].toFixed(1)}
                      </td>
                    ))}
                    <td className="py-2.5 px-2 text-right font-mono tabular-nums text-slate-700 dark:text-slate-300">
                      {r.totalSpentMinutes.toFixed(0)}
                    </td>
                    <td className="py-2.5 px-2 text-right font-mono font-semibold tabular-nums text-slate-900 dark:text-slate-100">
                      {r.fatigueIndex5.toFixed(2)}
                    </td>
                    <td className="py-2.5 pl-2 pr-4 whitespace-nowrap">
                      <span className="font-medium text-slate-900 dark:text-slate-100">
                        {r.fatigueTier5}
                      </span>
                      <span className="ml-1.5 text-slate-500 dark:text-slate-400">
                        · {r.fatigueDescription5}
                      </span>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination Footer */}
        <div className="flex items-center justify-between border-t border-slate-200 px-4 py-2.5 text-xs text-slate-500 dark:border-slate-800 dark:text-slate-400">
          <div className="font-mono tabular-nums">
            Showing {(safePage - 1) * pageSize + (pageRows.length > 0 ? 1 : 0)}–
            {(safePage - 1) * pageSize + pageRows.length} of {filtered.length.toLocaleString()}
          </div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={safePage <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="inline-flex items-center gap-1 rounded border border-slate-200 px-2 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
              Prev
            </button>
            <span className="px-2 font-mono tabular-nums">
              {safePage} / {totalPages}
            </span>
            <button
              type="button"
              disabled={safePage >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              className="inline-flex items-center gap-1 rounded border border-slate-200 px-2 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              Next
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </section>
    </div>
  );
};
