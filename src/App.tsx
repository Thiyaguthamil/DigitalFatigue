/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { useEffect, useRef, useState } from 'react';
import {
  Activity,
  BarChart3,
  Database,
  LayoutDashboard,
  Menu,
  Moon,
  SlidersHorizontal,
  Sun,
  TrendingUp,
  X,
} from 'lucide-react';
import { fetchCsvDataset } from './ml/csvParser';
import { analyzeRawDataset } from './ml/statistics';
import { trainEvaluationPipeline } from './ml/models';
import {
  DatasetAnalysisBundle,
  DatasetId,
  PipelineMode,
  TrainedPipelineBundle,
} from './types/fatigue';
import { OverviewView } from './components/OverviewView';
import { EdaView } from './components/EdaView';
import { EvaluationView } from './components/EvaluationView';
import { PredictorView } from './components/PredictorView';
import { DatasetExplorerView } from './components/DatasetExplorerView';

type TabKey = 'overview' | 'eda' | 'evaluation' | 'predictor' | 'dataset';

interface WorkspaceCacheEntry {
  analysis: DatasetAnalysisBundle;
  pipeline5: TrainedPipelineBundle;
  pipeline3: TrainedPipelineBundle;
}

const NAV_ITEMS: { key: TabKey; label: string; icon: typeof LayoutDashboard }[] = [
  { key: 'overview', label: 'Overview', icon: LayoutDashboard },
  { key: 'eda', label: 'Exploratory Analysis', icon: TrendingUp },
  { key: 'evaluation', label: 'Model Evaluation', icon: BarChart3 },
  { key: 'predictor', label: 'Fatigue Predictor', icon: SlidersHorizontal },
  { key: 'dataset', label: 'Dataset Explorer', icon: Database },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<TabKey>('overview');
  const [datasetId, setDatasetId] = useState<DatasetId>('data2');
  const [pipelineMode, setPipelineMode] = useState<PipelineMode>('model7_5tier');
  const [darkMode, setDarkMode] = useState<boolean>(false);
  const [mobileNavOpen, setMobileNavOpen] = useState<boolean>(false);

  const [workspace, setWorkspace] = useState<WorkspaceCacheEntry | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const cacheRef = useRef<Partial<Record<DatasetId, WorkspaceCacheEntry>>>({});

  useEffect(() => {
    const root = document.documentElement;
    if (darkMode) root.classList.add('dark');
    else root.classList.remove('dark');
  }, [darkMode]);

  const loadWorkspace = async (targetDataset: DatasetId) => {
    const cached = cacheRef.current[targetDataset];
    if (cached) {
      setWorkspace(cached);
      setLoading(false);
      setErrorMsg(null);
      return;
    }

    setLoading(true);
    setErrorMsg(null);

    try {
      const raw = await fetchCsvDataset(targetDataset);
      // Yield one frame so skeleton state paints smoothly before synchronous ML fit
      await new Promise((resolve) => setTimeout(resolve, 20));
      const analysis = analyzeRawDataset(raw);
      const pipeline5 = trainEvaluationPipeline(analysis, 'model7_5tier');
      const pipeline3 = trainEvaluationPipeline(analysis, 'model6_3tier');
      const entry: WorkspaceCacheEntry = { analysis, pipeline5, pipeline3 };
      cacheRef.current[targetDataset] = entry;
      setWorkspace(entry);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Unable to load dataset.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadWorkspace(datasetId);
  }, [datasetId]);

  const currentNavLabel = NAV_ITEMS.find((n) => n.key === activeTab)?.label ?? 'Overview';

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-100">
      <div className="flex min-h-screen">
        {/* Desktop Sidebar */}
        <aside className="hidden w-60 shrink-0 flex-col border-r border-slate-200 bg-white lg:flex dark:border-slate-800 dark:bg-slate-900">
          <div className="flex h-14 items-center gap-2.5 border-b border-slate-200 px-5 dark:border-slate-800">
            <div className="flex h-7 w-7 items-center justify-center rounded-md bg-blue-600 text-white">
              <Activity className="h-4 w-4" />
            </div>
            <div className="font-display text-sm font-bold tracking-tight text-slate-900 dark:text-white">
              Digital Fatigue Analytics
            </div>
          </div>

          <nav className="flex-1 space-y-1 p-3">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const isActive = activeTab === item.key;
              return (
                <button
                  key={item.key}
                  type="button"
                  onClick={() => setActiveTab(item.key)}
                  className={`flex w-full items-center gap-2.5 rounded-md px-3 py-2 text-xs font-medium transition whitespace-nowrap shrink-0 ${
                    isActive
                      ? 'bg-blue-50 text-blue-700 dark:bg-blue-950/60 dark:text-blue-300'
                      : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900 dark:text-slate-400 dark:hover:bg-slate-800 dark:hover:text-slate-100'
                  }`}
                >
                  <Icon className="h-4 w-4 shrink-0" />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>

          {/* Cohort Source Summary */}
          <div className="border-t border-slate-200 p-4 text-xs dark:border-slate-800">
            <div className="font-medium text-slate-700 dark:text-slate-300">Active Dataset</div>
            <div className="mt-1 text-slate-500 dark:text-slate-400">
              {datasetId === 'data2'
                ? 'Student Cohort (Data2.csv)'
                : 'General Cohort (Data1.csv)'}
            </div>
            {workspace && (
              <div className="mt-2 font-mono text-[11px] tabular-nums text-slate-500 dark:text-slate-400">
                {workspace.analysis.records.length.toLocaleString()} rows · 80/20 split
              </div>
            )}
          </div>
        </aside>

        {/* Mobile Drawer */}
        {mobileNavOpen && (
          <div className="fixed inset-0 z-50 flex lg:hidden">
            <div
              className="fixed inset-0 bg-slate-900/40"
              onClick={() => setMobileNavOpen(false)}
            />
            <aside className="relative z-10 flex w-64 flex-col bg-white dark:bg-slate-900">
              <div className="flex h-14 items-center justify-between border-b border-slate-200 px-4 dark:border-slate-800">
                <div className="flex items-center gap-2 font-display text-sm font-bold text-slate-900 dark:text-white">
                  <Activity className="h-4 w-4 text-blue-600" />
                  Digital Fatigue Analytics
                </div>
                <button
                  type="button"
                  onClick={() => setMobileNavOpen(false)}
                  className="rounded p-1 text-slate-500 hover:bg-slate-100 dark:hover:bg-slate-800"
                  aria-label="Close navigation"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
              <nav className="space-y-1 p-3">
                {NAV_ITEMS.map((item) => {
                  const Icon = item.icon;
                  const isActive = activeTab === item.key;
                  return (
                    <button
                      key={item.key}
                      type="button"
                      onClick={() => {
                        setActiveTab(item.key);
                        setMobileNavOpen(false);
                      }}
                      className={`flex w-full items-center gap-2.5 rounded-md px-3 py-2 text-xs font-medium whitespace-nowrap shrink-0 ${
                        isActive
                          ? 'bg-blue-50 text-blue-700 dark:bg-blue-950/60 dark:text-blue-300'
                          : 'text-slate-600 hover:bg-slate-100 dark:text-slate-400 dark:hover:bg-slate-800'
                      }`}
                    >
                      <Icon className="h-4 w-4 shrink-0" />
                      <span>{item.label}</span>
                    </button>
                  );
                })}
              </nav>
            </aside>
          </div>
        )}

        {/* Main Viewport */}
        <div className="flex min-w-0 flex-1 flex-col">
          {/* Top Bar Contract: Breadcrumb on Left, Controls on Right */}
          <header className="sticky top-0 z-30 flex h-14 items-center justify-between gap-4 border-b border-slate-200 bg-white/95 px-4 backdrop-blur-sm sm:px-6 dark:border-slate-800 dark:bg-slate-900/95">
            <div className="flex min-w-0 items-center gap-3">
              <button
                type="button"
                onClick={() => setMobileNavOpen(true)}
                className="rounded p-1.5 text-slate-600 hover:bg-slate-100 lg:hidden dark:text-slate-300 dark:hover:bg-slate-800"
                aria-label="Open navigation"
              >
                <Menu className="h-4 w-4" />
              </button>
              <div className="flex items-center gap-2 truncate text-xs sm:text-sm">
                <span className="hidden text-slate-400 sm:inline">Digital Fatigue</span>
                <span className="hidden text-slate-300 sm:inline dark:text-slate-700">/</span>
                <h1 className="font-display truncate font-semibold text-slate-900 dark:text-slate-100">
                  {currentNavLabel}
                </h1>
              </div>
            </div>

            <div className="flex items-center gap-2.5 shrink-0">
              {/* Dataset Toggle */}
              <div className="inline-flex rounded-md border border-slate-200 bg-slate-50 p-0.5 dark:border-slate-700 dark:bg-slate-800">
                <button
                  type="button"
                  onClick={() => setDatasetId('data2')}
                  className={`rounded px-2.5 py-1 text-xs font-medium whitespace-nowrap shrink-0 transition ${
                    datasetId === 'data2'
                      ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-700 dark:text-white'
                      : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-white'
                  }`}
                >
                  Student (Data2)
                </button>
                <button
                  type="button"
                  onClick={() => setDatasetId('data1')}
                  className={`rounded px-2.5 py-1 text-xs font-medium whitespace-nowrap shrink-0 transition ${
                    datasetId === 'data1'
                      ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-700 dark:text-white'
                      : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-white'
                  }`}
                >
                  General (Data1)
                </button>
              </div>

              {/* Theme Toggle */}
              <button
                type="button"
                onClick={() => setDarkMode((prev) => !prev)}
                className="flex h-8 w-8 items-center justify-center rounded-md border border-slate-200 bg-white text-slate-600 hover:bg-slate-50 hover:text-slate-900 shrink-0 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700"
                aria-label="Toggle color theme"
              >
                {darkMode ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
              </button>

              {/* Primary CTA */}
              {activeTab !== 'predictor' && (
                <button
                  type="button"
                  onClick={() => setActiveTab('predictor')}
                  className="hidden items-center gap-1.5 rounded-md bg-blue-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-blue-700 sm:inline-flex whitespace-nowrap shrink-0"
                >
                  <SlidersHorizontal className="h-3.5 w-3.5" />
                  Assess Fatigue
                </button>
              )}
            </div>
          </header>

          {/* Content Container */}
          <main className="mx-auto w-full max-w-[1400px] flex-1 p-4 sm:p-6">
            {loading ? (
              <div className="space-y-6">
                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
                  {[0, 1, 2, 3].map((k) => (
                    <div
                      key={k}
                      className="h-24 rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900"
                    >
                      <div className="h-3 w-24 rounded bg-slate-200 dark:bg-slate-800" />
                      <div className="mt-3 h-7 w-20 rounded bg-slate-200 dark:bg-slate-800" />
                    </div>
                  ))}
                </div>
                <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
                  <div className="h-72 rounded-lg border border-slate-200 bg-white lg:col-span-7 dark:border-slate-800 dark:bg-slate-900" />
                  <div className="h-72 rounded-lg border border-slate-200 bg-white lg:col-span-5 dark:border-slate-800 dark:bg-slate-900" />
                </div>
              </div>
            ) : errorMsg ? (
              <div className="rounded-lg border border-red-200 bg-white p-6 text-sm dark:border-red-900/60 dark:bg-slate-900">
                <div className="font-display font-semibold text-red-600 dark:text-red-400">
                  Dataset Loading Error
                </div>
                <p className="mt-1 text-xs text-slate-600 dark:text-slate-300">{errorMsg}</p>
                <button
                  type="button"
                  onClick={() => void loadWorkspace(datasetId)}
                  className="mt-4 rounded-md bg-blue-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-blue-700"
                >
                  Retry Loading
                </button>
              </div>
            ) : workspace ? (
              <>
                {activeTab === 'overview' && (
                  <OverviewView
                    analysis={workspace.analysis}
                    pipeline5={workspace.pipeline5}
                    pipeline3={workspace.pipeline3}
                    onNavigate={setActiveTab}
                  />
                )}
                {activeTab === 'eda' && <EdaView analysis={workspace.analysis} />}
                {activeTab === 'evaluation' && (
                  <EvaluationView
                    pipeline5={workspace.pipeline5}
                    pipeline3={workspace.pipeline3}
                    mode={pipelineMode}
                    onModeChange={setPipelineMode}
                  />
                )}
                {activeTab === 'predictor' && (
                  <PredictorView
                    analysis={workspace.analysis}
                    pipeline5={workspace.pipeline5}
                    pipeline3={workspace.pipeline3}
                    mode={pipelineMode}
                    onModeChange={setPipelineMode}
                  />
                )}
                {activeTab === 'dataset' && (
                  <DatasetExplorerView analysis={workspace.analysis} />
                )}
              </>
            ) : null}
          </main>
        </div>
      </div>
    </div>
  );
}
