import type { Edge, Node } from "@xyflow/react";

export type GraphNodeData = {
  title: string;
  op: string;
  detail: string;
  shape: string;
  dtype: string;
  quantization: "FP32" | "INT8" | "Q/DQ";
  duration: string;
  accent: "blue" | "lime" | "muted";
  status: "ready" | "selected" | "warning";
};

export const initialGraphNodes: Node<GraphNodeData>[] = [
  { id: "input", position: { x: 40, y: 174 }, data: { title: "images", op: "INPUT", detail: "Model input tensor", shape: "1 × 3 × 224 × 224", dtype: "float32", quantization: "FP32", duration: "—", accent: "muted", status: "ready" }, type: "tensor" },
  { id: "conv1", position: { x: 330, y: 80 }, data: { title: "Conv_0", op: "Conv", detail: "Convolution · kernel 3×3", shape: "1 × 32 × 112 × 112", dtype: "int8", quantization: "INT8", duration: "0.41 ms", accent: "blue", status: "selected" }, type: "operator" },
  { id: "relu", position: { x: 330, y: 275 }, data: { title: "Relu_1", op: "Relu", detail: "Activation", shape: "1 × 32 × 112 × 112", dtype: "int8", quantization: "INT8", duration: "0.06 ms", accent: "lime", status: "ready" }, type: "operator" },
  { id: "pool", position: { x: 630, y: 175 }, data: { title: "MaxPool_2", op: "MaxPool", detail: "Downsample · 2×2", shape: "1 × 32 × 56 × 56", dtype: "int8", quantization: "INT8", duration: "0.13 ms", accent: "blue", status: "ready" }, type: "operator" },
  { id: "output", position: { x: 940, y: 175 }, data: { title: "logits", op: "OUTPUT", detail: "Classifier output tensor", shape: "1 × 1000", dtype: "float32", quantization: "FP32", duration: "—", accent: "muted", status: "ready" }, type: "tensor" },
];

export const initialGraphEdges: Edge[] = [
  { id: "e1", source: "input", target: "conv1", animated: true, label: "FP32" },
  { id: "e2", source: "input", target: "relu", label: "FP32" },
  { id: "e3", source: "conv1", target: "pool", animated: true, label: "INT8" },
  { id: "e4", source: "relu", target: "pool", label: "INT8" },
  { id: "e5", source: "pool", target: "output", animated: true, label: "Q/DQ" },
];

export const pipelineStages = [
  { id: "intake", name: "Import", description: "Model intake & ONNX checker", index: "01" },
  { id: "analyze", name: "Analyze", description: "Graph, opset & tensor audit", index: "02" },
  { id: "calibrate", name: "Calibrate", description: "Representative calibration set", index: "03" },
  { id: "quantize", name: "Quantize", description: "Static post-training quantization", index: "04" },
  { id: "validate", name: "Validate", description: "Paired FP32 / INT8 evaluation", index: "05" },
  { id: "export", name: "Export", description: "Quality gates & audit bundle", index: "06" },
] as const;

export const logSamples = [
  { time: "14:32:08.104", level: "INFO", text: "QCA workspace initialized", source: "system" },
  { time: "14:32:08.131", level: "INFO", text: "Runtime adapter: ONNX Runtime / CPUExecutionProvider", source: "runtime" },
  { time: "14:32:08.182", level: "INFO", text: "Graph snapshot loaded for interactive inspection", source: "graph" },
  { time: "14:32:08.208", level: "WARN", text: "Sample topology only — upload an ONNX model for real graph metadata", source: "intake" },
  { time: "14:32:08.239", level: "INFO", text: "No audit job is running", source: "jobs" },
];
