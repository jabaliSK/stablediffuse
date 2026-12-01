import { API_URL } from '../config';
import { decryptBase64Json } from './vault';

export interface ImageMeta {
  id: string;
  url: string;
  prompt: string;
  seed: number;
  steps: number;
  cfg: number;
  encrypted?: boolean;
}

export const generateImages = async (params: any): Promise<ImageMeta[]> => {
  const response = await fetch(`${API_URL}/generate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
  
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    const detailMsg = errorData.detail 
      ? (typeof errorData.detail === 'string' ? errorData.detail : JSON.stringify(errorData.detail)) 
      : `HTTP ${response.status}: Generation failed`;
    throw new Error(detailMsg);
  }
  const data = await response.json();
  
  return data.images.map((img: any) => {
    const decrypted = img.encrypted && img.encrypted_meta
      ? decryptBase64Json<any>(img.encrypted_meta)
      : null;
    const fullUrl = img.url.startsWith('http') ? img.url : `${API_URL}${img.url}`;

    return {
      ...img,
      id: img.id || img.url || fullUrl,
      url: fullUrl,
      prompt: decrypted?.prompt || params.prompt,
      seed: decrypted?.seed ?? img.seed ?? 0,
      steps: decrypted?.params?.steps ?? params.steps,
      cfg: decrypted?.params?.guidance ?? params.guidance,
      encrypted: Boolean(img.encrypted),
    };
  });
};

export interface ContinuousStatus {
  active: boolean;
  prompt: string;
  encrypted?: boolean;
  encrypted_prompt?: string | null;
  total_generated: number;
  last_image?: string | null;
  started_at?: string | null;
}

function normalizeContinuousStatus(stats: any): ContinuousStatus {
  let resolvedPrompt = stats?.prompt || '';
  if (stats?.encrypted && stats?.encrypted_prompt) {
    const dec = decryptBase64Json<{ prompt?: string }>(stats.encrypted_prompt);
    resolvedPrompt = dec?.prompt || '';
  } else if (resolvedPrompt === '[Encrypted]') {
    resolvedPrompt = '';
  }
  return {
    ...stats,
    prompt: resolvedPrompt,
  };
}

export const startContinuous = async (params: any): Promise<{ status: string; stats: ContinuousStatus }> => {
  const response = await fetch(`${API_URL}/continuous/start`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || 'Failed to start continuous generation');
  }
  const data = await response.json();
  return { ...data, stats: normalizeContinuousStatus(data.stats) };
};

export const stopContinuous = async (): Promise<{ status: string; stats: ContinuousStatus }> => {
  const response = await fetch(`${API_URL}/continuous/stop`, {
    method: 'POST',
  });
  if (!response.ok) throw new Error('Failed to stop continuous generation');
  const data = await response.json();
  return { ...data, stats: normalizeContinuousStatus(data.stats) };
};

export const getContinuousStatus = async (): Promise<ContinuousStatus> => {
  const response = await fetch(`${API_URL}/continuous/status`);
  if (!response.ok) throw new Error('Failed to fetch continuous status');
  const data = await response.json();
  return normalizeContinuousStatus(data);
};

export const fetchGallery = async (): Promise<ImageMeta[]> => {
  const response = await fetch(`${API_URL}/gallery`);
  if (!response.ok) throw new Error('Failed to fetch gallery');
  const data = await response.json();
  
  return data.map((img: any) => {
    const decrypted = img.encrypted && img.encrypted_meta
      ? decryptBase64Json<any>(img.encrypted_meta)
      : null;
    const fullUrl = img.url.startsWith('http') ? img.url : `${API_URL}${img.url}`;

    return {
      ...img,
      id: img.id || img.url || fullUrl,
      url: fullUrl,
      seed: decrypted?.seed ?? img.seed ?? 0,
      steps: decrypted?.params?.steps ?? img.params?.steps ?? img.steps ?? 25,
      cfg: decrypted?.params?.guidance ?? img.params?.guidance ?? img.cfg ?? img.guidance ?? 3.5,
      prompt: decrypted?.prompt || img.prompt || img.params?.prompt || (img.encrypted ? '[Encrypted — Unlock Vault to view]' : ''),
      encrypted: Boolean(img.encrypted),
    };
  });
};