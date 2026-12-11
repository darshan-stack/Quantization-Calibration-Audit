import { useEffect, useMemo, useState } from "react";
import { motion } from "motion/react";
import {
  Activity, ArrowDownToLine, ArrowRight, Atom, Bell, Box, Braces, ChevronDown,
  Cpu, Database, FileCode2, Gauge, Layers, LayoutDashboard, Menu, MoreHorizontal, Plus, Settings2,
  ShieldCheck, SlidersHorizontal, Sparkles, TerminalSquare, UploadCloud, Workflow,
  Zap
} from "lucide-react";
import { GraphCanvas } from "./components/GraphCanvas";
import { LogsPanel } from "./components/LogsPanel";
import { MetricCard } from "./components/MetricCard";
import { Pipeline } from "./components/Pipeline";
import { pipelineStages } from "./data/workspace";
import { QcaApiClient, type QcaJobEvent, type QcaModel } from "./lib/api";

const navItems = [
  { icon: LayoutDashboard, label: "Overview", active: false },
  { icon: Box, label: "Model explorer", active: true, count: "01" },
  { icon: Database, label: "Datasets", active: false, count: "03" },
  { icon: Activity, label: "Experiments", active: false },
  { icon: Gauge, label: "Benchmarks", active: false },
];
const tabs = ["Graph", "Pipeline", "Tensor map", "Metadata"];

function App() {
  const [activeStage, setActiveStage] = useState(1);
  const [activeTab, setActiveTab] = useState("Graph");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [manifestFile, setManifestFile] = useState<File | null>(null);
  const [datasetArchive, setDatasetArchive] = useState<File | null>(null);
  const [model, setModel] = useState<QcaModel | null>(null);
  const [job, setJob] = useState<QcaJobEvent | null>(null);
  const [jobEvents, setJobEvents] = useState<QcaJobEvent[]>([]);
  const [apiError, setApiError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const api = useMemo(() => new QcaApiClient(), []);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const selectedStage = useMemo(() => pipelineStages[activeStage], [activeStage]);

  useEffect(() => {
    if (!job?.job_id || job.state === "completed" || job.state === "failed") return;
    return api.subscribeToJob(job.job_id, (event) => { setJob(event); setJobEvents((current) => [...current, event]); });
  }, [api, job?.job_id, job?.state]);

  async function inspectSelectedModel() {
    if (!selectedFile) return;
    setBusy(true); setApiError(null);
    try { setModel(await api.inspectModel(selectedFile)); }
    catch (error) { setApiError(error instanceof Error ? error.message : "Model inspection failed"); }
    finally { setBusy(false); }
  }

  async function startAudit() {
    if (!model || !manifestFile || !datasetArchive) return;
    setBusy(true); setApiError(null); setJob(null); setJobEvents([]);
    try {
      const form = new FormData();
      form.set("model_id", model.model_id);
      form.set("manifest", manifestFile);
      form.set("dataset_archive", datasetArchive);
      form.set("config_json", JSON.stringify({
        project_name: "QCA Laboratory experiment", calibration_samples: 256, seed: 0,
        quant_format: "QDQ", activation_type: "QUInt8", weight_type: "QInt8",
        calibration_method: "MinMax", per_channel: true, reduce_range: false,
        execution_provider: "CPUExecutionProvider", evaluation_split: "validation",
        warmup_runs: 10, benchmark_runs: 100, intra_op_num_threads: 0,
        inter_op_num_threads: 0, max_accuracy_drop_pp: 1.0,
      }));
      const response = await fetch("/api/jobs", { method: "POST", body: form });
      if (!response.ok) throw new Error(`Audit submission failed (${response.status}): ${await response.text()}`);
      const created = await response.json() as { job_id: string; state: QcaJobEvent["state"]; progress: number; message: string };
      setJob({ job_id: created.job_id, state: created.state, progress: created.progress, message: created.message, timestamp: new Date().toISOString() });
    } catch (error) { setApiError(error instanceof Error ? error.message : "Could not start audit"); }
    finally { setBusy(false); }
  }

  return (
    <div className="app-shell">
      <aside className={`sidebar ${sidebarOpen ? "" : "collapsed"}`}>
        <div className="brand-lockup"><div className="brand-mark"><Atom size={19} strokeWidth={1.7} /></div><div><b>QCA<span>/</span></b><small>EXPERIMENTAL LAB</small></div></div>
        <button className="workspace-switch"><span className="workspace-dot" /><span><b>Edge Intelligence</b><small>PERSONAL WORKSPACE</small></span><ChevronDown size={13} /></button>
        <div className="side-label">LABORATORY</div>
        <nav>{navItems.map(({ icon: Icon, label, active, count }) => <button key={label} className={active ? "nav-item active" : "nav-item"}><Icon size={16} /><span>{label}</span>{count && <small>{count}</small>}</button>)}</nav>
        <div className="side-label models-label">MODEL REGISTRY <button aria-label="Add model"><Plus size={13} /></button></div>
        <div className="model-item selected"><div className="model-icon"><Cpu size={15} /></div><span><b>mobilenet_v2</b><small>ONNX · FP32 · 13.6 MB</small></span><i /></div>
        <div className="model-item dimmed"><div className="model-icon"><Braces size={15} /></div><span><b>resnet18</b><small>NOT CONNECTED</small></span></div>
        <div className="sidebar-bottom"><div className="compute-card"><div><span>COMPUTE STATUS</span><i className="status-dot" /></div><b>LOCAL / DISCONNECTED</b><small>Connect QCA API to execute jobs.</small></div><button className="nav-item"><Settings2 size={16} /><span>Settings</span></button><button className="user-profile"><div>Q</div><span><b>Research workspace</b><small>Local session</small></span><MoreHorizontal size={16} /></button></div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="breadcrumbs"><button className="icon-button mobile-menu" onClick={() => setSidebarOpen(!sidebarOpen)}><Menu size={16} /></button><span>WORKSPACE</span><i>/</i><b>MODEL EXPLORER</b><i>/</i><strong>mobilenet_v2</strong></div>
          <div className="topbar-actions"><div className="runtime-pill"><span /> ONNX RUNTIME <b>CPU</b></div><button className="icon-button"><Bell size={15} /></button><button className="avatar">Q</button></div>
        </header>

        <div className="content">
          <section className="page-heading">
            <div><div className="eyebrow"><span>EXPERIMENT 001</span><i /> MODEL INSPECTION</div><h1>Model <em>anatomy.</em></h1><p>Inspect the computational graph. Trace tensor flow. Understand what quantization changes.</p></div>
            <div className="heading-actions"><label className="secondary-button upload-button"><UploadCloud size={15} />{selectedFile ? selectedFile.name : "CHOOSE ONNX"}<input type="file" accept=".onnx" onChange={(event) => { setSelectedFile(event.target.files?.[0] ?? null); setModel(null); }} /></label><button className="secondary-button" disabled={!selectedFile || busy} onClick={inspectSelectedModel}>{busy ? "INSPECTING…" : model ? "MODEL INSPECTED ✓" : "INSPECT MODEL"}</button><button className="primary-button" disabled={!model || !manifestFile || !datasetArchive || busy} onClick={startAudit}><Sparkles size={14} /> START AUDIT <span>↗</span></button></div>
          </section>

          <section className="metrics-grid">
            <MetricCard label="MODEL SIZE" value={model ? (model.model_size_bytes / (1024 * 1024)).toFixed(1) : "—"} unit="MB" note={model ? "Inspected upload · source artifact" : "Awaiting ONNX upload"} icon={<Database size={14} />} delay={0.03} />
            <MetricCard label="GRAPH NODES" value={model ? String(model.node_count) : "—"} unit="OPS" note={model ? `${Object.keys(model.operator_counts).length} operator types` : "Awaiting ONNX upload"} icon={<Workflow size={14} />} tone="blue" delay={0.08} />
            <MetricCard label="OPSET VERSION" value={model ? String(model.opsets["ai.onnx"] ?? Object.values(model.opsets)[0] ?? "—") : "—"} unit="ONNX" note={model ? `IR version ${model.ir_version}` : "Awaiting ONNX upload"} icon={<FileCode2 size={14} />} delay={0.13} />
            <MetricCard label="QUANTIZATION" value={job?.state === "completed" ? "DONE" : job?.state === "failed" ? "FAIL" : job ? "RUN" : "INT8"} unit="TARGET" note={job ? job.message : "Static PTQ · QDQ target"} icon={<Zap size={14} />} tone="lime" delay={0.18} />
          </section>

          {apiError && <div className="api-alert" role="alert">{apiError}</div>}
          <section className="upload-workflow"><div><b>DATASET INPUT</b><small>Upload a manifest JSON and a ZIP containing the manifest-relative image files.</small></div><label className="secondary-button upload-button">{manifestFile ? manifestFile.name : "CHOOSE MANIFEST"}<input type="file" accept=".json,application/json" onChange={(event) => setManifestFile(event.target.files?.[0] ?? null)} /></label><label className="secondary-button upload-button">{datasetArchive ? datasetArchive.name : "CHOOSE DATASET ZIP"}<input type="file" accept=".zip,application/zip" onChange={(event) => setDatasetArchive(event.target.files?.[0] ?? null)} /></label><span className="upload-status">{model ? `${model.node_count} nodes · opset ${model.opsets["ai.onnx"] ?? "?"} · ${model.inputs.length} input(s)` : "Model not inspected"}</span></section>
          {job && <section className="job-status"><div><b>JOB {job.job_id.slice(0, 8)}</b><span>{job.message}</span></div><strong>{job.progress ?? 0}% · {job.state.toUpperCase()}</strong></section>}
          <Pipeline activeStage={activeStage} onSelect={setActiveStage} />

          <section className="workspace-grid">
            <div className="graph-card">
              <div className="card-heading"><div><div className="section-eyebrow"><span>COMPUTATIONAL GRAPH</span><span className="muted">/ {selectedStage.name.toUpperCase()}</span></div><h2>Operator topology <small>· SAMPLE VIEW</small></h2></div><div className="card-heading-actions"><button className="tiny-button"><SlidersHorizontal size={13} /> LAYOUT</button><button className="icon-button"><MoreHorizontal size={16} /></button></div></div>
              <div className="tabs">{tabs.map((tab) => <button key={tab} className={activeTab === tab ? "tab active" : "tab"} onClick={() => setActiveTab(tab)}>{tab}</button>)}</div>
              {activeTab === "Graph" ? <GraphCanvas /> : <div className="empty-view"><Layers size={22} /><b>{activeTab} view</b><span>Connect an inspected ONNX model to populate real tensor metadata.</span></div>}
              <div className="graph-foot"><span><i className="status-dot" /> GRAPH RENDERER ONLINE</span><span>{model ? "MODEL INSPECTED · OPERATOR GRAPH VIEW COMING NEXT" : "TOPOLOGY IS ILLUSTRATIVE · NOT MODEL-DERIVED"}</span></div>
            </div>

            <aside className="inspector-card">
              <div className="inspector-heading"><div><span>INSPECTOR</span><b>Conv_0 <small>· OPERATOR</small></b></div><button className="icon-button"><MoreHorizontal size={15} /></button></div>
              <div className="inspector-section"><div className="inspector-label">OPERATOR PROPERTIES <span>01</span></div><div className="property-row"><span>Domain</span><b>ai.onnx</b></div><div className="property-row"><span>Operator</span><b>Conv</b></div><div className="property-row"><span>Node index</span><b>0000</b></div><div className="property-row"><span>Precision</span><b className="blue-text">INT8</b></div></div>
              <div className="inspector-section"><div className="inspector-label">TENSOR SHAPE <span>02</span></div><div className="tensor-box"><span>OUTPUT · Y</span><b>[1, 32, 112, 112]</b><small>int8 · contiguous</small></div></div>
              <div className="inspector-section"><div className="inspector-label">QUANTIZATION PARAMETERS <span>03</span></div><div className="property-row"><span>Scale</span><b>0.0078125</b></div><div className="property-row"><span>Zero point</span><b>0</b></div><div className="property-row"><span>Axis</span><b>0</b></div></div>
              <div className="inspector-note"><ShieldCheck size={14} /><span>Sample values for UI development. Actual tensor and quantization attributes require ONNX graph parsing.</span></div>
            </aside>
          </section>

          <section className="lower-grid">
            <div className="benchmark-card">
              <div className="card-heading"><div><div className="section-eyebrow"><span>RUNTIME OBSERVABILITY</span><span className="muted">/ NO RUN DATA</span></div><h2>Benchmark snapshot</h2></div><button className="tiny-button"><ArrowDownToLine size={12} /> EXPORT</button></div>
              <div className="benchmark-empty"><div className="empty-spark"><Activity size={21} /></div><div><b>Waiting for first audit.</b><span>Latency, accuracy, model size and throughput appear here after a real run.</span></div></div>
              <div className="bench-legend"><span><i className="dot blue" /> FP32 baseline</span><span><i className="dot lime" /> INT8 candidate</span><span className="right">NO SYNTHETIC MEASUREMENTS</span></div>
            </div>
            <LogsPanel events={jobEvents} />
          </section>
          <footer className="page-footer"><span>QCA LABORATORY <b>0.1.0</b></span><span>SCIENTIFIC VISUALIZATION / EXPERIMENTAL BUILD</span><a href="https://github.com/darshan-stack/Quantization-Calibration-Audit" target="_blank" rel="noreferrer">SOURCE <ArrowRight size={11} /></a></footer>
        </div>
      </main>
    </div>
  );
}

export default App;
