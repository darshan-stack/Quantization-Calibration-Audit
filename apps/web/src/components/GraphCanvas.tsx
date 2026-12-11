import { useCallback, useMemo } from "react";
import {
  Background,
  BackgroundVariant,
  Controls,
  MiniMap,
  ReactFlow,
  useEdgesState,
  useNodesState,
  type NodeProps,
} from "@xyflow/react";
import { ArrowDownRight, Box, CircleDot, Cpu, Layers3 } from "lucide-react";
import type { GraphNodeData } from "../data/workspace";

function OperatorNode({ data, selected }: NodeProps & { data: GraphNodeData }) {
  const Icon = data.op === "INPUT" || data.op === "OUTPUT" ? Box : Cpu;
  return (
    <article className={`graph-node ${data.accent} ${selected ? "selected" : ""}`}>
      <div className="node-topline">
        <span className="node-kind"><Icon size={12} />{data.op}</span>
        <span className={`node-precision ${data.quantization.toLowerCase().replace("/", "")}`}>{data.quantization}</span>
      </div>
      <div className="node-title">{data.title}</div>
      <div className="node-detail">{data.detail}</div>
      <div className="node-meta"><span>{data.shape}</span><span>{data.dtype}</span></div>
      <div className="node-foot"><span><CircleDot size={10} />{data.status === "selected" ? "INSPECTED" : "READY"}</span><b>{data.duration}</b></div>
    </article>
  );
}

const nodeTypes = { operator: OperatorNode, tensor: OperatorNode };

export function GraphCanvas() {
  const [nodes, setNodes, onNodesChange] = useNodesState([
    // imported lazily through module data to preserve graph typing
  ]);
  const [edges, setEdges, onEdgesChange] = useEdgesState([]);
  const onInit = useCallback(() => {}, []);
  const nodeTypesMemo = useMemo(() => nodeTypes, []);
  void setNodes;
  void setEdges;

  return (
    <div className="graph-wrap">
      <div className="graph-toolbar">
        <div className="graph-legend"><span><i className="dot blue" />INT8 operator</span><span><i className="dot lime" />Activation</span><span><i className="dot paper" />Tensor I/O</span></div>
        <div className="graph-toolbar-right"><span><Layers3 size={13} /> 5 nodes · 5 edges</span><button className="icon-button" aria-label="Graph layout"><ArrowDownRight size={14} /></button></div>
      </div>
      <GraphViewport nodeTypes={nodeTypesMemo} onInit={onInit} />
    </div>
  );
}

import { initialGraphEdges, initialGraphNodes } from "../data/workspace";
import type { NodeTypes } from "@xyflow/react";

function GraphViewport({ nodeTypes, onInit }: { nodeTypes: NodeTypes; onInit: () => void }) {
  const [nodes, , onNodesChange] = useNodesState(initialGraphNodes);
  const [edges, , onEdgesChange] = useEdgesState(initialGraphEdges);
  return (
    <div className="graph-viewport">
      <ReactFlow nodes={nodes} edges={edges} onNodesChange={onNodesChange} onEdgesChange={onEdgesChange} nodeTypes={nodeTypes} fitView fitViewOptions={{ padding: 0.14 }} minZoom={0.25} maxZoom={1.5} onInit={onInit} proOptions={{ hideAttribution: true }}>
        <Background variant={BackgroundVariant.Dots} gap={22} size={1} color="#303238" />
        <MiniMap pannable zoomable nodeColor={(node) => node.data.accent === "blue" ? "#3978ff" : node.data.accent === "lime" ? "#b6f36b" : "#a5a49e"} maskColor="rgba(16,17,20,.76)" />
        <Controls showInteractive={false} />
      </ReactFlow>
    </div>
  );
}
