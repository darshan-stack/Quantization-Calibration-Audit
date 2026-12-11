import { useMemo } from "react";
import {
  Background, BackgroundVariant, Controls, MiniMap, ReactFlow,
  useEdgesState, useNodesState, type NodeProps, type NodeTypes,
} from "@xyflow/react";
import { Box, Cpu, Database } from "lucide-react";
import type { QcaGraph, QcaGraphNode } from "../lib/api";

function QcaNode({ data, selected }: NodeProps) {
  const graphData = data as unknown as QcaGraphNode["data"];
  const Icon = graphData.kind === "input" ? Box : graphData.kind === "initializer" ? Database : Cpu;
  return (
    <article className={`graph-node ${graphData.kind} ${selected ? "selected" : ""}`}>
      <div className="node-topline">
        <span className="node-kind"><Icon size={12} />{graphData.kind.toUpperCase()}</span>
        {graphData.op_type && <span className="node-precision">{graphData.op_type}</span>}
      </div>
      <div className="node-title">{graphData.label}</div>
      <div className="node-detail">{graphData.detail}</div>
      {graphData.outputs?.length ? <div className="node-meta"><span>OUT</span><span>{graphData.outputs.length} tensor(s)</span></div> : null}
    </article>
  );
}
const nodeTypes: NodeTypes = { qca: QcaNode };

export function GraphCanvas({ graph }: { graph: QcaGraph }) {
  const [nodes, , onNodesChange] = useNodesState(graph.nodes);
  const [edges, , onEdgesChange] = useEdgesState(graph.edges);
  const memoTypes = useMemo(() => nodeTypes, []);
  return (
    <div className="graph-wrap real-graph-wrap">
      <div className="graph-toolbar">
        <div className="graph-legend">
          <span><i className="dot paper" />Input / weights</span>
          <span><i className="dot blue" />ONNX operators</span>
          <span><i className="dot lime" />Tensor connections</span>
        </div>
        <div className="graph-toolbar-right"><span>{nodes.length} visible nodes · {edges.length} tensor edges</span></div>
      </div>
      <div className="graph-viewport">
        <ReactFlow nodes={nodes} edges={edges} onNodesChange={onNodesChange}
          onEdgesChange={onEdgesChange} nodeTypes={memoTypes} fitView
          fitViewOptions={{ padding: 0.18 }} minZoom={0.08} maxZoom={1.8}
          proOptions={{ hideAttribution: true }}>
          <Background variant={BackgroundVariant.Dots} gap={22} size={1} color="#303238" />
          <MiniMap pannable zoomable nodeColor={n => n.graphData.kind === "operator" ? "#3978ff" : "#b6f36b"} maskColor="rgba(16,17,20,.76)" />
          <Controls showInteractive={false} />
        </ReactFlow>
      </div>
      {graph.truncated && <p className="muted-copy graph-warning">Large graph: showing a bounded view (up to 500 operators and 3,000 tensor connections). Full model metadata remains available below.</p>}
    </div>
  );
}
