import { useMemo } from "react";
import {
  Background,
  BackgroundVariant,
  Controls,
  MiniMap,
  ReactFlow,
  useEdgesState,
  useNodesState,
  type NodeProps,
  type NodeTypes,
} from "@xyflow/react";
import { Box, CircleDot, Cpu, Layers3 } from "lucide-react";
import { initialGraphEdges, initialGraphNodes, type GraphNodeData } from "../data/workspace";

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

const nodeTypes: NodeTypes = { operator: OperatorNode, tensor: OperatorNode };

export function GraphCanvas() {
  const [nodes, , onNodesChange] = useNodesState(initialGraphNodes);
  const [edges, , onEdgesChange] = useEdgesState(initialGraphEdges);
  const nodeTypesMemo = useMemo(() => nodeTypes, []);

  return (
    <div className="graph-wrap">
      <div className="graph-toolbar">
        <div className="graph-legend"><span><i className="dot blue" />INT8 operator</span><span><i className="dot lime" />Activation</span><span><i className="dot paper" />Tensor I/O</span></div>
        <div className="graph-toolbar-right"><span><Layers3 size={13} /> {nodes.length} nodes · {edges.length} edges</span></div>
      </div>
      <div className="graph-viewport">
        <ReactFlow
          nodes={nodes}
          edges={edges}
          onNodesChange={onNodesChange}
          onEdgesChange={onEdgesChange}
          nodeTypes={nodeTypesMemo}
          fitView
          fitViewOptions={{ padding: 0.14 }}
          minZoom={0.25}
          maxZoom={1.5}
          proOptions={{ hideAttribution: true }}
        >
          <Background variant={BackgroundVariant.Dots} gap={22} size={1} color="#303238" />
          <MiniMap pannable zoomable nodeColor={(node) => node.data.accent === "blue" ? "#3978ff" : node.data.accent === "lime" ? "#b6f36b" : "#a5a49e"} maskColor="rgba(16,17,20,.76)" />
          <Controls showInteractive={false} />
        </ReactFlow>
      </div>
    </div>
  );
}
