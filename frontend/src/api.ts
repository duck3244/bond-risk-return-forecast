// 백엔드(FastAPI) API 타입 + 호출 래퍼. dev 에선 Vite 프록시(/api → :8000) 경유.
// 타입은 backend/app/service.py 의 반환 dict 를 그대로 반영한다.
// (선택) `npm run gen:api` 로 /openapi.json → src/api-schema.d.ts 자동 생성 가능.

export type Source = 'synthetic' | 'ecos'

export interface CommonParams {
  start?: string
  end?: string
  source?: Source
}

export interface Health {
  status: string
  ecos_has_key: boolean
  default_start: string
  default_end: string
}

export interface YieldCurve {
  date: string
  maturities: number[]
  observed: number[]
  ns_betas: { level: number; slope: number; curvature: number }
  fitted_maturities: number[]
  fitted: number[]
}

export interface Series {
  label: string
  dates: string[]
  values: number[]
}

export interface CreditSurface {
  date: string
  maturities: number[]
  grades: string[]
  spreads_bp: Record<string, { latest: number[]; mean: number[] }>
  slope_k: number
}

export interface SpreadForecast {
  horizon: number
  kind: string
  grades: Record<
    string,
    { n_test: number; models: Record<string, { rmse_bp: number; dir_acc: number | null }> }
  >
}

export interface CreditRiskRow {
  maturity: number
  spread_bp: number
  pd_market_rn: number
  pd_rating: number
  el_rating: number
  el_spread_bp: number
  risk_premium_bp: number
}

export interface CreditRisk {
  lgd: number
  date: string
  maturities: number[]
  grades: string[]
  items: Record<string, CreditRiskRow[]>
}

export interface Allocation {
  weights: number[]
  metrics: Record<string, number | null>
}

export interface Portfolio {
  universe: string
  assets: string[]
  allocations: Record<string, Allocation>
}

function qs(params: object): string {
  const p = new URLSearchParams()
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== '') p.set(k, String(v))
  }
  const s = p.toString()
  return s ? `?${s}` : ''
}

async function get<T>(path: string): Promise<T> {
  const res = await fetch(`/api${path}`)
  if (!res.ok) {
    let detail = `요청 실패 (${res.status})`
    try {
      const body = await res.json()
      if (body?.detail) detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
    } catch {
      /* ignore */
    }
    throw new Error(detail)
  }
  return res.json() as Promise<T>
}

export const fetchHealth = () => get<Health>('/health')

export const fetchYieldCurve = (p: CommonParams = {}) =>
  get<YieldCurve>(`/yield-curve${qs(p)}`)

export const fetchSeries = (label: string, p: CommonParams = {}) =>
  get<Series>(`/series/${encodeURIComponent(label)}${qs(p)}`)

export const fetchCreditSurface = (p: CommonParams & { slope_k?: number } = {}) =>
  get<CreditSurface>(`/credit-surface${qs(p)}`)

export const fetchSpreadForecast = (
  p: CommonParams & { horizon?: number; kind?: 'ridge' | 'gbr' } = {},
) => get<SpreadForecast>(`/spread-forecast${qs(p)}`)

export const fetchCreditRisk = (p: CommonParams & { lgd?: number; slope_k?: number } = {}) =>
  get<CreditRisk>(`/credit-risk${qs(p)}`)

export const fetchPortfolio = (
  p: CommonParams & { universe?: 'ktb' | 'corp'; alpha?: number } = {},
) => get<Portfolio>(`/portfolio${qs(p)}`)
