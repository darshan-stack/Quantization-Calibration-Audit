export type QcaJobState="queued"|"validating"|"calibrating"|"quantizing"|"evaluating"|"reporting"|"completed"|"failed"|"cancelled";
export interface QcaJobEvent{job_id:string;state:QcaJobState;progress:number|null;message:string;timestamp:string;artifact?:string;run_id?:string;report_json?:string;report_html?:string;error?:string;}
export interface QcaModel{model_id:string;filename:string;sha256:string;model_path:string;model_sha256:string;model_size_bytes:number;ir_version:number;opsets:Record<string,number>;graph_name:string;operator_counts:Record<string,number>;inputs:Array<{name:string;shape:Array<number|string|null>;element_type:string}>;outputs:Array<{name:string;shape:Array<number|string|null>;element_type:string}>;node_count:number;}
export interface QcaMetric{value:number|null;unit:string;samples:number;confidence_interval?:number[]|null;note?:string|null;}
export interface QcaGate{name:string;metric:string;observed:number|null;threshold:number;comparison:string;passed:boolean|null;explanation:string;}
export interface QcaRun{run_id:string;created_at:string;status:"passed"|"failed"|"incomplete";model:Record<string,unknown>;environment:Record<string,unknown>;datasets:Record<string,unknown>;metrics:Record<string,QcaMetric>;gates:QcaGate[];warnings:string[];diagnostics:Record<string,unknown>;}
export class QcaApiClient{
 constructor(private readonly baseUrl="/api"){}
 private async request<T>(path:string,init?:RequestInit):Promise<T>{
  const headers=new Headers(init?.headers);if(init?.body&&!(init.body instanceof FormData)&&!headers.has("Content-Type"))headers.set("Content-Type","application/json");
  const response=await fetch(`${this.baseUrl}${path}`,{...init,headers});if(!response.ok)throw new Error(`QCA API ${response.status}: ${await response.text()}`);return response.json() as Promise<T>;
 }
 health():Promise<{status:string;service:string;version:string}>{return this.request("/health");}
 listRuns():Promise<QcaRun[]>{return this.request("/runs");}
 getRun(id:string):Promise<QcaRun>{return this.request(`/runs/${encodeURIComponent(id)}`);}
 reportUrl(id:string,format:"json"|"html"):string{return `${this.baseUrl}/runs/${encodeURIComponent(id)}/report.${format}`;}
 inspectModel(file:File):Promise<QcaModel>{const body=new FormData();body.set("file",file);return fetch(`${this.baseUrl}/models/inspect`,{method:"POST",body}).then(async res=>{if(!res.ok)throw new Error(`Model inspection failed (${res.status}): ${await res.text()}`);return res.json() as Promise<QcaModel>;});}
 subscribeToJob(id:string,onEvent:(event:QcaJobEvent)=>void):()=>void{const stream=new EventSource(`${this.baseUrl}/jobs/${encodeURIComponent(id)}/events`);const listener=(msg:MessageEvent<string>)=>{try{onEvent(JSON.parse(msg.data) as QcaJobEvent);}catch{stream.close();}};stream.addEventListener("qca-job",listener);return()=>stream.close();}
}
