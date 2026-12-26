import { useEffect, useState } from 'react';
import { TopBar } from './components/TopBar';
import { Sidebar, WorkbenchRoute } from './components/Sidebar';
import { HomeView } from './components/HomeView';
import { DataView } from './components/DataView';
import { TransformsView } from './components/TransformsView';
import { CatalogView } from './components/CatalogView';
import { ModelWorkbench } from './components/ModelWorkbench';
import { NotebookView } from './components/NotebookView';
import { SimulationView } from './components/SimulationView';
import { StreamlitExportModal } from './components/StreamlitExportModal';
import { PasswordGate } from './components/PasswordGate';
import { SecurityModal } from './components/SecurityModal';
import { isSessionUnlocked, setSessionUnlocked } from './utils/passwordAuth';
import { SAMPLE_DATASETS } from './data/sampleDatasets';
import { getPageById } from './data/catalog';
import {
  AnalysisOutput,
  Dataset,
  ModelParams,
  PinnedNotebookItem,
  TopView,
  TransformHistoryItem,
} from './types';

const LS_NOTEBOOK = 'econometrica_notebook_v1';
const LS_TRANSFORMS = 'econometrica_transforms_v1';

const DEFAULT_PARAMS: ModelParams = {
  yCol: SAMPLE_DATASETS[0].numericColumns[0],
  exogCols: SAMPLE_DATASETS[0].numericColumns.slice(2, 5),
  p: 1,
  d: 0,
  q: 1,
  P: 0,
  D: 0,
  Q: 0,
  seasonalPeriod: 12,
  maxLag: 12,
  horizon: 12,
  deterministic: 'c',
  dMode: 'gph',
  fixedD: 0.35,
  fourierK: 1,
  breakType: 'c',
  interventionIndex: 180,
  interventionType: 'step',
  exogScenario: 'last',
  exogShockPct: 10,
  quantileTau: 0.5,
  quantileOrder: 'asc',
  quantileGrid: '0.10, 0.25, 0.50, 0.75, 0.90',
  delayD: 1,
  regimeCount: 2,
  surface3D: false,
  nardlAsymCols: [SAMPLE_DATASETS[0].numericColumns[2]],
  alpha: 0.05,
  bootstrapReps: 200,
  trainRatio: 0.8,
  distribution: 't',
  df1: 30,
  df2: 60,
  testStatInput: 2.15,
};

export default function App() {
  const [unlocked, setUnlocked] = useState<boolean>(() => isSessionUnlocked());
  const [securityOpen, setSecurityOpen] = useState(false);
  const [topView, setTopView] = useState<TopView>('workbench');
  const [workbenchRoute, setWorkbenchRoute] = useState<WorkbenchRoute>('home');
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);

  const [datasets, setDatasets] = useState<Dataset[]>(SAMPLE_DATASETS);
  const [activeDatasetId, setActiveDatasetId] = useState<string>(SAMPLE_DATASETS[0].id);
  const [params, setParams] = useState<ModelParams>(DEFAULT_PARAMS);
  const [activeOutput, setActiveOutput] = useState<AnalysisOutput | null>(null);

  const [pinnedItems, setPinnedItems] = useState<PinnedNotebookItem[]>(() => {
    try {
      const raw = localStorage.getItem(LS_NOTEBOOK);
      return raw ? JSON.parse(raw) : [];
    } catch {
      return [];
    }
  });

  const [transformHistory, setTransformHistory] = useState<TransformHistoryItem[]>(() => {
    try {
      const raw = localStorage.getItem(LS_TRANSFORMS);
      return raw ? JSON.parse(raw) : [];
    } catch {
      return [];
    }
  });

  const [toast, setToast] = useState<string | null>(null);

  useEffect(() => {
    try {
      localStorage.setItem(LS_NOTEBOOK, JSON.stringify(pinnedItems));
    } catch {
      // ignore storage quota
    }
  }, [pinnedItems]);

  useEffect(() => {
    try {
      localStorage.setItem(LS_TRANSFORMS, JSON.stringify(transformHistory));
    } catch {
      // ignore storage quota
    }
  }, [transformHistory]);

  const notify = (msg: string) => {
    setToast(msg);
    window.setTimeout(() => {
      setToast((curr) => (curr === msg ? null : curr));
    }, 2800);
  };

  const activeDataset = datasets.find((d) => d.id === activeDatasetId) ?? datasets[0];

  const handleSelectDataset = (id: string) => {
    const found = datasets.find((d) => d.id === id);
    if (!found) return;
    setActiveDatasetId(id);
    setParams((prev) => ({
      ...prev,
      yCol: found.numericColumns[0],
      exogCols: found.numericColumns.slice(1, 3),
      interventionIndex: Math.floor(found.rows.length * 0.65),
    }));
  };

  const handleAddDataset = (ds: Dataset) => {
    setDatasets((prev) => [ds, ...prev]);
    setActiveDatasetId(ds.id);
    setParams((prev) => ({
      ...prev,
      yCol: ds.numericColumns[0],
      exogCols: ds.numericColumns.slice(1, 3),
      interventionIndex: Math.floor(ds.rows.length * 0.6),
    }));
  };

  const handleApplyTransform = (newColName: string, values: (number | null)[], entry: TransformHistoryItem) => {
    setDatasets((prev) =>
      prev.map((ds) => {
        if (ds.id !== activeDataset.id) return ds;
        const already = ds.columns.includes(newColName);
        const rows = ds.rows.map((r, i) => ({ ...r, [newColName]: values[i] ?? null }));
        return {
          ...ds,
          columns: already ? ds.columns : [...ds.columns, newColName],
          numericColumns: ds.numericColumns.includes(newColName) ? ds.numericColumns : [...ds.numericColumns, newColName],
          rows,
        };
      })
    );
    setTransformHistory((prev) => [entry, ...prev]);
  };

  const handlePinOutput = (output: AnalysisOutput) => {
    const item: PinnedNotebookItem = {
      id: `${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
      savedAt: new Date().toISOString(),
      datasetName: activeDataset.name,
      output,
    };
    setPinnedItems((prev) => [item, ...prev]);
  };

  const navigateWorkbench = (route: WorkbenchRoute) => {
    setTopView('workbench');
    setWorkbenchRoute(route);
  };

  if (!unlocked) {
    return (
      <PasswordGate
        onUnlock={() => {
          setSessionUnlocked(true);
          setUnlocked(true);
        }}
      />
    );
  }

  return (
    <div className="min-h-screen bg-white text-slate-900 flex flex-col">
      <TopBar
        activeView={topView}
        onSelectView={(v) => setTopView(v)}
        onOpenExport={() => setExportOpen(true)}
        onOpenSecurity={() => setSecurityOpen(true)}
        onToggleMobileNav={() => setMobileNavOpen((o) => !o)}
        pinnedCount={pinnedItems.length}
      />

      {topView === 'workbench' ? (
        <div className="flex flex-1 min-h-0">
          <Sidebar
            activeRoute={workbenchRoute}
            onSelectRoute={navigateWorkbench}
            mobileOpen={mobileNavOpen}
            onCloseMobile={() => setMobileNavOpen(false)}
            collapsed={sidebarCollapsed}
            onToggleCollapse={() => setSidebarCollapsed((c) => !c)}
          />
          <main className="flex-1 min-w-0 bg-white">
            {workbenchRoute === 'home' ? (
              <HomeView
                dataset={activeDataset}
                onNavigateRoute={navigateWorkbench}
                onOpenCatalog={() => setTopView('catalog')}
                onOpenTransforms={() => setTopView('transforms')}
              />
            ) : workbenchRoute === 'data' ? (
              <DataView
                datasets={datasets}
                activeDataset={activeDataset}
                onSelectDataset={handleSelectDataset}
                onAddDataset={handleAddDataset}
                onNotify={notify}
              />
            ) : (
              <ModelWorkbench
                page={getPageById(workbenchRoute)}
                dataset={activeDataset}
                params={params}
                onUpdateParams={(patch) => setParams((prev) => ({ ...prev, ...patch }))}
                onPinOutput={handlePinOutput}
                onOutputChange={setActiveOutput}
                onOpenTransforms={() => setTopView('transforms')}
                onNotify={notify}
              />
            )}
          </main>
        </div>
      ) : topView === 'catalog' ? (
        <main className="flex-1 bg-white">
          <CatalogView onOpenPage={(id) => navigateWorkbench(id)} />
        </main>
      ) : topView === 'transforms' ? (
        <main className="flex-1 bg-white">
          <TransformsView
            dataset={activeDataset}
            history={transformHistory}
            onApplyTransform={handleApplyTransform}
            onClearHistory={() => {
              setTransformHistory([]);
              notify('Transform history cleared.');
            }}
            onNotify={notify}
          />
        </main>
      ) : topView === 'simulation' ? (
        <main className="flex-1 bg-white">
          <SimulationView
            onSendDataset={(ds) => {
              handleAddDataset(ds);
              setTopView('workbench');
              setWorkbenchRoute('exp_series');
            }}
            onNotify={notify}
          />
        </main>
      ) : (
        <main className="flex-1 bg-white">
          <NotebookView
            items={pinnedItems}
            onRemoveItem={(id) => setPinnedItems((prev) => prev.filter((x) => x.id !== id))}
            onUpdateNote={(id, note) =>
              setPinnedItems((prev) => prev.map((x) => (x.id === id ? { ...x, userNote: note } : x)))
            }
            onClearAll={() => {
              setPinnedItems([]);
              notify('Empirical Notebook cleared.');
            }}
            onNotify={notify}
          />
        </main>
      )}

      <StreamlitExportModal
        open={exportOpen}
        onClose={() => setExportOpen(false)}
        dataset={activeDataset}
        activeOutput={activeOutput}
        transformHistory={transformHistory}
        pinnedItems={pinnedItems}
        onNotify={notify}
      />

      <SecurityModal
        open={securityOpen}
        onClose={() => setSecurityOpen(false)}
        onLockNow={() => {
          setSecurityOpen(false);
          setSessionUnlocked(false);
          setUnlocked(false);
        }}
        onNotify={notify}
      />

      {toast && (
        <div
          role="status"
          className="fixed bottom-5 right-5 z-50 rounded-md bg-slate-900 px-4 py-2.5 text-xs font-medium text-white shadow-lg"
        >
          {toast}
        </div>
      )}
    </div>
  );
}
