export interface ApiHealthResponse {
  status: string;
  model_loaded: boolean;
  engine_mode: string;
  pipeline_version: string;
  class_names: string[];
  v22_bundle_ready: boolean;
  v22_bundle_dir?: string;
}

export interface PredictResponse {
  label: string;
  probability: number;
  confidence: string;
  threshold_used: number;
  pipeline_version: string;
  engine_mode: string;
  class_probabilities: Record<string, number>;
  tb_probability: number;
  tb_screening_alert: boolean;
  lung_focus_ratio?: number | null;
  lung_area_ratio?: number | null;
  stage1_mask_used?: boolean;
  clinical_summary?: string;
  inference_time_ms?: number | null;
}

export interface GradcamResponse extends PredictResponse {
  gradcam_image: string;
  lung_mask_image?: string | null;
}

const API_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

export async function fetchApiHealth(): Promise<ApiHealthResponse> {
  const res = await fetch(`${API_URL}/health`, { cache: 'no-store' });
  if (!res.ok) {
    throw new Error('Server API tidak dapat dihubungi');
  }
  return res.json();
}

export async function reloadBackendModel(): Promise<ApiHealthResponse> {
  const res = await fetch(`${API_URL}/reload-model`, { method: 'POST' });
  if (!res.ok) {
    throw new Error('Gagal me-reload model backend');
  }
  return res.json();
}

export async function predictImage(file: File): Promise<PredictResponse> {
  const formData = new FormData();
  formData.append('file', file);

  const res = await fetch(`${API_URL}/predict`, {
    method: 'POST',
    body: formData,
  });

  if (!res.ok) {
    const error = await res.json().catch(() => ({}));
    throw new Error(error.detail || 'Gagal melakukan prediksi');
  }

  return res.json();
}

export async function predictWithGradcam(file: File): Promise<GradcamResponse> {
  const formData = new FormData();
  formData.append('file', file);

  const res = await fetch(`${API_URL}/triage`, {
    method: 'POST',
    body: formData,
  });

  if (!res.ok) {
    const error = await res.json().catch(() => ({}));
    throw new Error(error.detail || 'Gagal menghasilkan analisis AI & Grad-CAM');
  }

  return res.json();
}
