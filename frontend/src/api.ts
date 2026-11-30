import type {
  BenchmarksResponse,
  HealthResponse,
  LiveNoaaResponse,
  PredictResponse,
  PresetsResponse,
  TelemetryPayload,
} from './types'

const API_BASE = 'http://127.0.0.1:8000'

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
  })
  if (!res.ok) {
    const detail = await res.text().catch(() => res.statusText)
    throw new Error(`API ${res.status}: ${detail}`)
  }
  return (await res.json()) as T
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/api/health')
}

export function fetchPresets(): Promise<PresetsResponse> {
  return requestJson<PresetsResponse>('/api/presets')
}

export function fetchBenchmarks(): Promise<BenchmarksResponse> {
  return requestJson<BenchmarksResponse>('/api/benchmarks')
}

export function fetchLiveNoaa(): Promise<LiveNoaaResponse> {
  return requestJson<LiveNoaaResponse>('/api/live-noaa')
}

export function postPredict(
  payload: TelemetryPayload,
  signal?: AbortSignal,
): Promise<PredictResponse> {
  return requestJson<PredictResponse>('/api/predict', {
    method: 'POST',
    body: JSON.stringify(payload),
    signal,
  })
}

export async function downloadMissionPdf(payload: TelemetryPayload): Promise<void> {
  const res = await fetch(`${API_BASE}/api/report/pdf`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  if (!res.ok) {
    throw new Error(`PDF report failed (${res.status})`)
  }
  const blob = await res.blob()
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = `space_weather_mission_report_${new Date().toISOString().slice(0, 16).replace(/[:T]/g, '_')}.pdf`
  document.body.appendChild(a)
  a.click()
  a.remove()
  URL.revokeObjectURL(url)
}
