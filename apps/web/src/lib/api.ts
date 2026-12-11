export type QcaJobState =
  | "queued"
  | "validating"
  | "calibrating"
  | "quantizing"
  | "evaluating"
  | "reporting"
  | "completed"
  | "failed"
  | "cancelled";

export interface QcaJobEvent {
  job_id: string;
  state: QcaJobState;
  progress: number | null;
  message: string;
  timestamp: string;
  artifact?: string;
  run_id?: string;
  report_json?: string;
  report_html?: string;
}

export interface QcaJob {
  job_id: string;
  state: QcaJobState;
  progress: number | null;
  created_at: string;
  updated_at: string;
  error?: string | null;
}

export interface QcaModel {
  model_id: string;
  filename: string;
  sha256: string;
  model_path: string;
  model_sha256: string;
  model_size_bytes: number;
  ir_version: number;
  opsets: Record<string, number>;
  graph_name: string;
  operator_counts: Record<string, number>;
  inputs: Array<{ name: string; shape: Array<number | string | null>; element_type: string }>;
  outputs: Array<{ name: string; shape: Array<number | string | null>; element_type: string }>;
  node_count: number;
}

export interface QcaRunSummary {
  run_id: string;
  created_at: string;
  status: "passed" | "failed" | "incomplete";
  model: Record<string, unknown>;
  metrics: Record<string, { value: number | null; unit: string; samples: number }>;
}

/**
 * Thin transport boundary for the future FastAPI service.
 *
 * The current repository exposes a CLI, not these HTTP routes. The UI must
 * surface that honestly instead of inventing server-side run status.
 */
export class QcaApiClient {
  constructor(private readonly baseUrl = "/api") {}

  private async request<T>(path: string, init?: RequestInit): Promise<T> {
    const response = await fetch(`${this.baseUrl}${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...init?.headers },
    });
    if (!response.ok) {
      throw new Error(`QCA API ${response.status}: ${await response.text()}`);
    }
    return response.json() as Promise<T>;
  }

  listModels(): Promise<QcaModel[]> {
    return this.request("/models");
  }

  inspectModel(file: File): Promise<QcaModel> {
    const body = new FormData();
    body.set("file", file);
    return fetch(`${this.baseUrl}/models/inspect`, { method: "POST", body }).then(
      async (response) => {
        if (!response.ok) throw new Error(`Model inspection failed: ${response.status}`);
        return response.json() as Promise<QcaModel>;
      },
    );
  }

  startAudit(config: Record<string, unknown>): Promise<QcaJob> {
    return this.request("/jobs", { method: "POST", body: JSON.stringify(config) });
  }

  getJob(jobId: string): Promise<QcaJob> {
    return this.request(`/jobs/${encodeURIComponent(jobId)}`);
  }

  getRun(runId: string): Promise<QcaRunSummary> {
    return this.request(`/runs/${encodeURIComponent(runId)}`);
  }

  subscribeToJob(jobId: string, onEvent: (event: QcaJobEvent) => void): () => void {
    const stream = new EventSource(
      `${this.baseUrl}/jobs/${encodeURIComponent(jobId)}/events`,
    );
    const listener = (message: MessageEvent<string>) => {
      try {
        onEvent(JSON.parse(message.data) as QcaJobEvent);
      } catch {
        stream.close();
      }
    };
    stream.addEventListener("qca-job", listener);
    return () => stream.close();
  }
}
