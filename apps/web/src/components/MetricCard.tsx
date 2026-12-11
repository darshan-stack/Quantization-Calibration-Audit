import { motion } from "motion/react";
import type { ReactNode } from "react";

export function MetricCard({ label, value, unit, note, icon, tone = "paper", delay = 0 }: { label: string; value: string; unit?: string; note: string; icon: ReactNode; tone?: string; delay?: number }) {
  return (
    <motion.article className={`metric-card ${tone}`} initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.42, delay }}>
      <div className="metric-top"><span>{label}</span><i>{icon}</i></div>
      <div className="metric-value">{value}<small>{unit}</small></div>
      <div className="metric-note">{note}</div>
    </motion.article>
  );
}
