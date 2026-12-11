import { motion } from "motion/react";
import { ArrowRight, Check, Circle, LockKeyhole, Play, Radio } from "lucide-react";
import { pipelineStages } from "../data/workspace";

export function Pipeline({ activeStage, onSelect }: { activeStage: number; onSelect: (index: number) => void }) {
  return (
    <section className="pipeline-panel">
      <div className="section-eyebrow"><span>EXECUTION GRAPH</span><span className="muted">01 / PIPELINE</span></div>
      <div className="pipeline-rail">
        {pipelineStages.map((stage, index) => {
          const active = index === activeStage;
          const past = index < activeStage;
          return (
            <button className={`pipeline-stage ${active ? "active" : ""} ${past ? "complete" : ""}`} key={stage.id} onClick={() => onSelect(index)}>
              <span className="stage-index">{past ? <Check size={12} /> : stage.index}</span>
              <span className="stage-copy"><b>{stage.name}</b><small>{stage.description}</small></span>
              {active && <motion.span className="stage-active-line" layoutId="stage-line" transition={{ type: "spring", stiffness: 420, damping: 36 }} />}
              {index !== pipelineStages.length - 1 && <ArrowRight className="stage-arrow" size={13} />}
            </button>
          );
        })}
      </div>
      <div className="pipeline-footer"><span><Circle size={8} /> IDLE · AWAITING MODEL INPUT</span><button className="run-button" disabled><LockKeyhole size={13} /> RUN AUDIT <Play size={11} /></button></div>
    </section>
  );
}
