export type EngineOption = 'ensemble' | 'gru' | 'lightgbm' | 'xgboost' | 'ode'

export type ViewTab = 'orbital' | 'forecast' | 'infrastructure' | 'shap' | 'benchmarks'

export interface TelemetryPayload {
  velocity: number
  proton_density: number
  imf_bz: number
  imf_bx: number
  imf_by: number
  temperature: number
  current_dst: number
  engine: EngineOption
  source_label?: string
  replay_timestamp?: string | null
}

export interface HealthResponse {
  status: string
  artifact_mode: string
  sha256_verified: boolean
  verified_artifacts_count: number
  available_engines: string[]
  horizons: string[]
  dataset_rows: number
  dataset_path: string
  timestamp_utc: string
}

export interface PresetValues {
  velocity: number
  proton_density: number
  temperature: number
  imf_bx: number
  imf_by: number
  imf_bz: number
  current_dst: number
}

export interface ReplayFrame extends PresetValues {
  timestamp: string
}

export interface StormReplayBundle {
  event: string
  frame_count: number
  frames: ReplayFrame[]
}

export interface PresetsResponse {
  presets: Record<string, PresetValues>
  superstorm_replay: StormReplayBundle
  storm_replays?: Record<string, StormReplayBundle>
}

export interface LiveNoaaResponse {
  live: boolean
  status: string
  fallback_preset?: string
  timestamp_utc: string
  telemetry: PresetValues
}

export interface ForecastPoint {
  horizon: string
  target: string
  hours_ahead: number
  predicted_dst: number
  lower_95: number
  upper_95: number
  conformal_margin: number
  conformal_regime?: 'quiet' | 'disturbed'
  ode_dst?: number
  lgbm_dst: number
  xgb_dst?: number
  gru_dst?: number
  mlp_dst: number
  stacking_dst?: number
}

export interface StormClassification {
  g_scale: string
  label: string
  category: string
  severity: 'nominal' | 'low' | 'moderate' | 'high' | 'critical'
  color: string
  dst_1h: number
}

export interface PhysicsMetrics {
  r_mp_re: number
  geo_exposed: boolean
  auroral_equatorward_lat_deg: number
  e_y_mv_m: number
  p_dyn_npa: number
  newell_coupling: number
  b_strength_nt: number
  plasma_beta: number
  regime: string
}

export interface InfrastructureRisk {
  gic_a_per_km: number
  gic_level: 'nominal' | 'elevated' | 'critical'
  satellite_drag_multiplier: number
  drag_level: 'nominal' | 'elevated' | 'critical'
  hf_blackout_scale: string
  hf_level_int: number
}

export interface ShapAttribution {
  feature: string
  value: number
  shap_impact: number
}

export interface PredictResponse {
  timestamp_utc: string
  engine: EngineOption
  artifact_mode: string
  sha256_verified: boolean
  conformal_regime?: 'quiet' | 'disturbed'
  forecasts: ForecastPoint[]
  storm_classification: StormClassification
  physics: PhysicsMetrics
  infrastructure_risk: InfrastructureRisk
  shap_base_value: number
  shap_attributions: ShapAttribution[]
}

export interface ModelHorizonMetrics {
  rmse: number
  mae: number
  r2: number
  storm_rmse: number
  skill_score_persistence: number
  precision: number
  recall: number
  f1: number
  tss: number
  storm_hours_actual: number
  storm_hours_detected: number
  conformal_coverage_95?: number
  quiet_margin_nT?: number
  disturbed_margin_nT?: number
}

export interface WalkForwardFold {
  fold: string
  train_hours: number
  val_hours: number
  't+1h_rmse': number
  't+1h_r2': number
  't+1h_skill_vs_pers': number
  't+6h_rmse': number
  't+6h_r2': number
}

export interface ParityPoint {
  horizon: string
  timestamp: string
  actual_dst: number
  predicted_dst: number
  persistence_dst: number
}

export interface MondrianBound {
  margin_nT: number
  quiet_margin_nT: number
  disturbed_margin_nT: number
  empirical_coverage: number
  quiet_coverage: number
  disturbed_coverage: number
}

export interface BenchmarksResponse {
  generated_utc: string
  dataset_source: string
  prediction_mode?: string
  total_hours: number
  train_hours: number
  calibration_hours: number
  holdout_test_hours: number
  date_range: {
    start: string
    end: string
    holdout_start: string
    holdout_end: string
  }
  horizons: string[]
  models: string[]
  per_horizon_metrics: Record<string, Record<string, ModelHorizonMetrics>>
  mondrian_conformal: Record<string, MondrianBound>
  walk_forward_cv: WalkForwardFold[]
  parity_scatter_samples: ParityPoint[]
}
