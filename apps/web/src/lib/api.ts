export type QcaJobState="queued"|"validating"|"calibrating"|"quantizing"|"evaluating"|"reporting"|"completed"|"failed"|"cancelled";
export interface QcaJobEvent{job_id:string;state:QcaJobState;progress:number|null;message:string;timestamp:string;artifact?:string;run_id?:string;report_json?:string;report_html?:string;error?:string;}
export interface QcaModel{model_id:string;filename:string;sha256:string;model_path:string;model_sha256:string;model_size_bytes:number;ir_version:number;opsets:Record<string,number>;graph_name:string;operator_counts:Record<string,number>;inputs:Array<{name:string;shape:Array<number|string|null>;element_type:string}>;outputs:Array<{name:string;shape:Array<number|string|null>;element_type:string}>;node_count:number;}
export interface QcaGraphNode{ id:string; type:string; position:{x:number;y:number}; data:{label:string;kind:string;detail:string;op_type?:string;inputs?:string[];outputs?:string[];attributes?:string[];tensor?:string}; }
export interface QcaGraphEdge{ id:string;source:string;target:string;label?:string;type?:string;animated?:boolean;data?:{shape?:Array<number|string|null>;dtype?:string}; }
export interface QcaGraph{model_id:string;graph_name:string;nodes:QcaGraphNode[];edges:QcaGraphEdge[];tensor_count:number;operator_count:number;truncated:boolean;tensor_metadata:Record<string,{shape:Array<number|string|null>;dtype:string}>;}
export interface QcaDatasetValidation{dataset_name:string;total_samples:number;split_counts:Record<string,number>;class_distribution:Record<string,Record<string,number>>;slice_distribution:Record<string,Record<string,number>>;unique_sample_ids:number;cross_split_content_duplicates:number;duplicate_content_groups:Array<{sha256:string;samples:Array<{sample_id:string;split:string}>}>;duplicate_content_sample_count:number;referenced_files:number;archive_files:number;orphan_file_count:number;orphan_files_preview:string[];image_validation:string;validated_images:number;warnings:string[];}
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
 getModelGraph(id:string):Promise<QcaGraph>{return this.request(`/models/${encodeURIComponent(id)}/graph`);}
 validateDataset(manifest:File,archive:File):Promise<QcaDatasetValidation>{const body=new FormData();body.set("manifest",manifest);body.set("dataset_archive",archive);return fetch(`${this.baseUrl}/datasets/validate`,{method:"POST",body}).then(async res=>{if(!res.ok)throw new Error(`Dataset validation failed (${res.status}): ${await res.text()}`);return res.json() as Promise<QcaDatasetValidation>;});}
 inspectModel(file:File):Promise<QcaModel>{const body=new FormData();body.set("file",file);return fetch(`${this.baseUrl}/models/inspect`,{method:"POST",body}).then(async res=>{if(!res.ok)throw new Error(`Model inspection failed (${res.status}): ${await res.text()}`);return res.json() as Promise<QcaModel>;});}
 subscribeToJob(id:string,onEvent:(event:QcaJobEvent)=>void):()=>void{const stream=new EventSource(`${this.baseUrl}/jobs/${encodeURIComponent(id)}/events`);const listener=(msg:MessageEvent<string>)=>{try{onEvent(JSON.parse(msg.data) as QcaJobEvent);}catch{stream.close();}};stream.addEventListener("qca-job",listener);return()=>stream.close();}
}
