import { useMemo, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { BenchmarksResponse } from '../types'

interface ValidationBenchmarksViewProps {
  benchmarks: BenchmarksResponse | null
}

const DISPLAY_NAME_MAP: Record<string, string> = {
  Persistence: 'Persistence Baseline',
  "O'Brien-McPherron Physics ODE": "O'Brien–McPherron ODE",
  LightGBM: 'LightGBM (Residual)',
  XGBoost: 'XGBoost (Residual)',
  'PyTorch Temporal GRU': 'PyTorch Temporal GRU',
  'Stacking Ensemble': 'Stacking Ensemble',
}

function shortFoldLabel(fold: string): string {
  if (fold.includes('2017-2018')) return 'Fold 1: 2017–18'
  if (fold.includes('2019-2020')) return 'Fold 2: 2019–20'
  if (fold.includes('2021')) return 'Fold 3: 2021'
  if (fold.includes('2022')) return 'Fold 4: 2022'
  if (fold.includes('Hold-Out')) return '2023–24 Hold-Out'
  return fold
}

export function ValidationBenchmarksView({ benchmarks }: ValidationBenchmarksViewProps) {
  const [selectedHorizon, setSelectedHorizon] = useState<string>('t+1h')

  const horizons = benchmarks?.horizons ?? ['t+1h', 't+3h', 't+6h', 't+12h']
  const horizonMetrics = benchmarks?.per_horizon_metrics?.[selectedHorizon] ?? {}
  const modelNames = benchmarks?.models ?? Object.keys(horizonMetrics)
  const stacking = horizonMetrics['Stacking Ensemble']

  const bestStats = useMemo(() => {
    const entries = Object.values(horizonMetrics)
    if (entries.length === 0) return null
    return {
      minRmse: Math.min(...entries.map((e) => e.rmse)),
      minStormRmse: Math.min(...entries.map((e) => e.storm_rmse)),
      maxR2: Math.max(...entries.map((e) => e.r2)),
      maxSs: Math.max(...entries.map((e) => e.skill_score_persistence)),
      maxF1: Math.max(...entries.map((e) => e.f1)),
      maxTss: Math.max(...entries.map((e) => e.tss)),
    }
  }, [horizonMetrics])

  const parityData = useMemo(() => {
    const all = benchmarks?.parity_scatter_samples ?? []
    return all.filter((pt) => pt.horizon === selectedHorizon)
  }, [benchmarks, selectedHorizon])

  const cvChartData = useMemo(() => {
    return (benchmarks?.walk_forward_cv ?? []).map((f) => ({
      fold: shortFoldLabel(f.fold),
      rmse_1h: f['t+1h_rmse'],
      rmse_6h: f['t+6h_rmse'],
      ss_1h: f['t+1h_skill_vs_pers'],
    }))
  }, [benchmarks])

  if (!benchmarks) {
    return (
      <div className="h-full flex items-center justify-center bg-[#090C10] text-[12px] font-mono-tabular text-[#8B949E]">
        Loading scientific validation benchmarks from /api/benchmarks...
      </div>
    )
  }

  return (
    <div className="h-full overflow-y-auto p-4 space-y-4 bg-[#090C10]">
      {/* Top KPI Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3">
        <div className="hud-panel p-3.5 space-y-1">
          <div className="text-[10px] font-medium text-[#8B949E]">
            Stacking Ensemble Skill Score ({selectedHorizon})
          </div>
          <div className="font-mono-tabular text-[22px] font-semibold text-[#2EA043]">
            {stacking ? `${stacking.skill_score_persistence >= 0 ? '+' : ''}${stacking.skill_score_persistence.toFixed(3)}` : '—'}
          </div>
          <div className="font-mono-tabular text-[10px] text-[#6E7681]">
            SS_pers vs. Persistence (2023–2024 unseen)
          </div>
        </div>

        <div className="hud-panel p-3.5 space-y-1">
          <div className="text-[10px] font-medium text-[#8B949E]">
            Storm-Time RMSE (Dst ≤ -50 nT)
          </div>
          <div className="font-mono-tabular text-[22px] font-semibold text-[#E6EDF3]">
            {stacking ? `${stacking.storm_rmse.toFixed(2)} nT` : '—'}
          </div>
          <div className="font-mono-tabular text-[10px] text-[#6E7681]">
            Overall RMSE: {stacking ? `${stacking.rmse.toFixed(2)} nT` : '—'} | R² = {stacking ? stacking.r2.toFixed(3) : '—'}
          </div>
        </div>

        <div className="hud-panel p-3.5 space-y-1">
          <div className="text-[10px] font-medium text-[#8B949E]">
            Storm Detection True Skill Statistic (TSS)
          </div>
          <div className="font-mono-tabular text-[22px] font-semibold text-[#E6EDF3]">
            {stacking ? stacking.tss.toFixed(3) : '—'}
          </div>
          <div className="font-mono-tabular text-[10px] text-[#6E7681]">
            F1: {stacking ? `${stacking.f1.toFixed(1)}%` : '—'} | Recall: {stacking ? `${stacking.recall.toFixed(1)}%` : '—'}
          </div>
        </div>

        <div className="hud-panel p-3.5 space-y-1">
          <div className="text-[10px] font-medium text-[#8B949E]">
            Empirical 95% Conformal Coverage
          </div>
          <div className="font-mono-tabular text-[22px] font-semibold text-[#2EA043]">
            {stacking?.conformal_coverage_95 != null ? `${stacking.conformal_coverage_95.toFixed(1)}%` : '—'}
          </div>
          <div className="font-mono-tabular text-[10px] text-[#6E7681]">
            Quiet ±{stacking?.quiet_margin_nT?.toFixed(2) ?? '—'} nT | Disturbed ±{stacking?.disturbed_margin_nT?.toFixed(2) ?? '—'} nT
          </div>
        </div>
      </div>

      {/* Horizon Switcher + 6-Model Benchmark Table */}
      <div className="hud-panel p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#222936] pb-2.5">
          <div>
            <h2 className="text-[13px] font-semibold text-[#E6EDF3]">
              Unseen 2023–2024 Hold-Out Benchmark Suite ({benchmarks.holdout_test_hours.toLocaleString()} hours)
            </h2>
            <p className="text-[11px] text-[#8B949E]">
              Trained on 2014–2022 NASA SPDF OMNI2 ({benchmarks.train_hours.toLocaleString()} train / {benchmarks.calibration_hours.toLocaleString()} cal hrs); physics-guided residual reconstruction over O&apos;Brien–McPherron (2000) ODE
            </p>
          </div>

          <div className="flex items-center gap-1 bg-[#0B0F15] p-1 rounded-[3px] border border-[#222936]">
            {horizons.map((h) => (
              <button
                key={h}
                type="button"
                onClick={() => setSelectedHorizon(h)}
                className={`px-2.5 py-1 rounded-[2px] font-mono-tabular text-[11px] transition-colors ${
                  selectedHorizon === h
                    ? 'bg-[#1D2533] text-[#E6EDF3] border border-[#343E52]'
                    : 'text-[#8B949E] hover:text-[#E6EDF3] border border-transparent'
                }`}
              >
                {h}
              </button>
            ))}
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-[11px] font-mono-tabular">
            <thead>
              <tr className="text-[#8B949E] border-b border-[#222936]">
                <th className="py-2 font-medium">Model</th>
                <th className="py-2 font-medium text-right">Overall RMSE</th>
                <th className="py-2 font-medium text-right">Storm RMSE</th>
                <th className="py-2 font-medium text-right">R²</th>
                <th className="py-2 font-medium text-right">Skill Score (SS_pers)</th>
                <th className="py-2 font-medium text-right">Storm F1</th>
                <th className="py-2 font-medium text-right">TSS</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#1B212C]">
              {modelNames.map((mName) => {
                const m = horizonMetrics[mName]
                if (!m) return null
                const isStack = mName === 'Stacking Ensemble'
                return (
                  <tr key={mName} className={isStack ? 'bg-[#161C27]/70 text-[#E6EDF3]' : 'text-[#C9D1D9]'}>
                    <td className="py-2 font-sans font-medium text-[#E6EDF3]">
                      {DISPLAY_NAME_MAP[mName] ?? mName}
                    </td>
                    <td
                      className={`py-2 text-right ${
                        bestStats && m.rmse === bestStats.minRmse ? 'text-[#2EA043] font-semibold' : ''
                      }`}
                    >
                      {m.rmse.toFixed(2)} nT
                    </td>
                    <td
                      className={`py-2 text-right ${
                        bestStats && m.storm_rmse === bestStats.minStormRmse ? 'text-[#2EA043] font-semibold' : ''
                      }`}
                    >
                      {m.storm_rmse.toFixed(2)} nT
                    </td>
                    <td
                      className={`py-2 text-right ${
                        bestStats && m.r2 === bestStats.maxR2 ? 'text-[#2EA043] font-semibold' : ''
                      }`}
                    >
                      {m.r2.toFixed(3)}
                    </td>
                    <td
                      className={`py-2 text-right ${
                        bestStats && m.skill_score_persistence === bestStats.maxSs
                          ? 'text-[#2EA043] font-semibold'
                          : m.skill_score_persistence < 0
                            ? 'text-[#E5534B]'
                            : ''
                      }`}
                    >
                      {m.skill_score_persistence >= 0 ? '+' : ''}
                      {m.skill_score_persistence.toFixed(3)}
                    </td>
                    <td
                      className={`py-2 text-right ${
                        bestStats && m.f1 === bestStats.maxF1 ? 'text-[#2EA043] font-semibold' : ''
                      }`}
                    >
                      {m.f1.toFixed(1)}%
                    </td>
                    <td
                      className={`py-2 text-right ${
                        bestStats && m.tss === bestStats.maxTss ? 'text-[#2EA043] font-semibold' : ''
                      }`}
                    >
                      {m.tss.toFixed(3)}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Bottom Two-Column Diagnostic Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Left: Actual vs. Predicted Parity Scatter Plot */}
        <div className="hud-panel p-4 space-y-2.5">
          <div className="border-b border-[#222936] pb-2">
            <h3 className="text-[12px] font-semibold text-[#E6EDF3]">
              Actual vs. Predicted Parity Scatter ({selectedHorizon} — Unseen 2023–2024)
            </h3>
            <p className="text-[11px] text-[#8B949E]">
              Sampled test-set parity points with 1:1 ideal diagonal and geomagnetic storm thresholds (-50, -100 nT)
            </p>
          </div>
          <div className="h-[300px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 10, right: 20, left: 10, bottom: 16 }}>
                <CartesianGrid stroke="#1B212C" strokeDasharray="3 3" />
                <XAxis
                  type="number"
                  dataKey="actual_dst"
                  name="Observed Kyoto Dst"
                  domain={[-420, 60]}
                  tickMargin={6}
                  stroke="#6E7681"
                  tick={{ fill: '#9BA3B0', fontSize: 10, fontFamily: 'JetBrains Mono' }}
                  label={{ value: 'Observed Kyoto Dst (nT)', position: 'insideBottom', offset: -10, fill: '#8B949E', fontSize: 10 }}
                />
                <YAxis
                  type="number"
                  dataKey="predicted_dst"
                  name="Predicted Dst"
                  domain={[-420, 60]}
                  tickMargin={6}
                  stroke="#6E7681"
                  tick={{ fill: '#9BA3B0', fontSize: 10, fontFamily: 'JetBrains Mono' }}
                  label={{ value: 'Predicted Dst (nT)', angle: -90, position: 'insideLeft', fill: '#8B949E', fontSize: 10 }}
                />
                <Tooltip
                  cursor={{ strokeDasharray: '3 3', stroke: '#485468' }}
                  contentStyle={{
                    backgroundColor: '#11161F',
                    border: '1px solid #222936',
                    borderRadius: '3px',
                    fontFamily: 'JetBrains Mono',
                    fontSize: '11px',
                    color: '#E6EDF3',
                  }}
                />
                <ReferenceLine
                  segment={[
                    { x: -420, y: -420 },
                    { x: 60, y: 60 },
                  ]}
                  stroke="#E6EDF3"
                  strokeDasharray="4 4"
                  strokeOpacity={0.6}
                />
                <ReferenceLine x={-50} stroke="#D29922" strokeDasharray="3 3" strokeOpacity={0.55} />
                <ReferenceLine y={-50} stroke="#D29922" strokeDasharray="3 3" strokeOpacity={0.55} />
                <ReferenceLine x={-100} stroke="#E5534B" strokeDasharray="3 3" strokeOpacity={0.55} />
                <ReferenceLine y={-100} stroke="#E5534B" strokeDasharray="3 3" strokeOpacity={0.55} />
                <Scatter
                  name="Stacking Ensemble"
                  data={parityData}
                  fill="#4B6B94"
                  fillOpacity={0.85}
                />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Right: Expanding-Window Walk-Forward CV RMSE Across Solar Cycles 24 & 25 */}
        <div className="hud-panel p-4 space-y-2.5">
          <div className="border-b border-[#222936] pb-2">
            <h3 className="text-[12px] font-semibold text-[#E6EDF3]">
              Expanding-Window Walk-Forward Cross-Validation (Solar Cycles 24 &amp; 25)
            </h3>
            <p className="text-[11px] text-[#8B949E]">
              Chronological out-of-sample RMSE stability from 2017 through the 2023–2024 Solar Maximum hold-out
            </p>
          </div>
          <div className="h-[300px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={cvChartData} margin={{ top: 10, right: 20, left: 8, bottom: 16 }}>
                <CartesianGrid stroke="#1B212C" strokeDasharray="3 3" vertical={false} />
                <XAxis
                  dataKey="fold"
                  stroke="#6E7681"
                  tick={{ fill: '#9BA3B0', fontSize: 10, fontFamily: 'JetBrains Mono' }}
                />
                <YAxis
                  stroke="#6E7681"
                  tickMargin={6}
                  tick={{ fill: '#9BA3B0', fontSize: 10, fontFamily: 'JetBrains Mono' }}
                  unit=" nT"
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#11161F',
                    border: '1px solid #222936',
                    borderRadius: '3px',
                    fontFamily: 'JetBrains Mono',
                    fontSize: '11px',
                    color: '#E6EDF3',
                  }}
                />
                <Legend
                  wrapperStyle={{ fontFamily: 'JetBrains Mono', fontSize: '11px', color: '#9BA3B0' }}
                />
                <Bar dataKey="rmse_1h" name="t+1h RMSE (nT)" fill="#2EA043" radius={[2, 2, 0, 0]} />
                <Bar dataKey="rmse_6h" name="t+6h RMSE (nT)" fill="#4B6B94" radius={[2, 2, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  )
}
