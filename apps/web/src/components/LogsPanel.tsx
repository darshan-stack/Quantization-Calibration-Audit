import { ChevronDown, Circle, Filter, Search, TerminalSquare } from "lucide-react";
import { logSamples } from "../data/workspace";
import type { QcaJobEvent } from "../lib/api";

export function LogsPanel({ events = [] }: { events?: QcaJobEvent[] }) {
  const rows = events.length ? events.map((event) => ({
    time: new Date(event.timestamp).toLocaleTimeString(),
    level: event.state === "failed" ? "ERROR" : event.state === "completed" ? "SUCCESS" : "INFO",
    text: event.message,
    source: "qca-api",
  })) : logSamples;
  return (
    <section className="logs-panel">
      <div className="logs-header"><div><TerminalSquare size={14} /><b>SESSION OUTPUT</b><span className="live-indicator"><i />{events.length ? "LIVE API" : "LOCAL UI"}</span></div><div className="logs-actions"><button><Filter size={12} /> FILTER</button><button><Search size={12} /></button><button><ChevronDown size={13} /></button></div></div>
      <div className="logs-body">
        {rows.map((log, i) => <div className="log-line" key={i}><time>{log.time}</time><b className={`log-${log.level.toLowerCase()}`}>{log.level}</b><span>{log.text}</span><small>{log.source}</small></div>)}
      </div>
      <div className="logs-foot"><span><Circle size={7} /> {events.length ? "Receiving audit job events" : "No server stream connected"}</span><span>{rows.length} events</span></div>
    </section>
  );
}
