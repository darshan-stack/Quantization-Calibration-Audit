import { ChevronDown, Circle, Filter, Search, TerminalSquare } from "lucide-react";
import { logSamples } from "../data/workspace";

export function LogsPanel() {
  return (
    <section className="logs-panel">
      <div className="logs-header"><div><TerminalSquare size={14} /><b>SESSION OUTPUT</b><span className="live-indicator"><i />LOCAL UI</span></div><div className="logs-actions"><button><Filter size={12} /> FILTER</button><button><Search size={12} /></button><button><ChevronDown size={13} /></button></div></div>
      <div className="logs-body">
        {logSamples.map((log, i) => <div className="log-line" key={i}><time>{log.time}</time><b className={`log-${log.level.toLowerCase()}`}>{log.level}</b><span>{log.text}</span><small>{log.source}</small></div>)}
      </div>
      <div className="logs-foot"><span><Circle size={7} /> No server stream connected</span><span>5 local events</span></div>
    </section>
  );
}
