import { useEffect, useState } from 'react'
import { Pause, Play, RotateCcw } from 'lucide-react'
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { PredictResponse, ReplayFrame, StormReplayBundle } from '../types'

interface MultiHorizonViewProps {
  prediction: PredictResponse | null
  currentDst: number
  stormReplays: Record<string, StormReplayBundle>
  selectedStormKey: string
  onSelectStormKey: (key: string) => void
  onSelectReplayFrame: (frame: ReplayFrame, stormLabel: string) => void
}

export function MultiHorizonView({
  prediction,
  currentDst,
  stormReplays,
  selectedStormKey,
  onSelectStormKey,
  onSelectReplayFrame,
}: MultiHorizonViewProps) {
  const [frameIndex, setFrameIndex] = useState(0)
  const [playing, setPlaying] = useState(false)

  const stormKeys = Object.keys(stormReplays)
  const activeBundle = stormReplays[selectedStormKey] ?? (stormKeys[0] ? stormReplays[stormKeys[0]] : undefined)
  const replayFrames = activeBundle?.frames ?? []
  const activeStormLabel = activeBundle?.event ?? selectedStormKey

  useEffect(() => {
    setFrameIndex(0)
    setPlaying(false)
  }, [selectedStormKey])

  useEffect(() => {
    if (!playing || replayFrames.length === 0) return
    const id = window.setInterval(() => {
      setFrameIndex((prev) => {
        const next = prev + 1
        if (next >= replayFrames.length) {
          setPlaying(false)
          return prev
        }
        onSelectReplayFrame(replayFrames[next], activeStormLabel)
        return next
      })
    }, 650)
    return () => window.clearInterval(id)
  }, [playing, replayFrames, activeStormLabel, onSelectReplayFrame])

  const chartData = [
    {
      label: 'Now (t+0h)',
      predicted: currentDst,
      ode: currentDst,
      lgbm: currentDst,
      gru: currentDst,
      band: [currentDst, currentDst] as [number, number],
    },
    ...(prediction?.forecasts ?? []).map((f) => ({
      label: f.horizon,
      predicted: f.predicted_dst,
      ode: f.ode_dst ?? f.predicted_dst,
      lgbm: f.lgbm_dst,
      gru: f.gru_dst ?? f.mlp_dst,
      band: [f.lower_95, f.upper_95] as [number, number],
    })),
  ]

  const activeFrame = replayFrames[frameIndex]

  return (
    <div className="h-full overflow-y-auto p-4 space-y-4 bg-[#090C10]">
      {/* Multi-Horizon Trajectory Chart */}
      <div className="hud-panel p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#222936] pb-2.5">
          <div>
            <h2 className="text-[13px] font-semibold text-[#E6EDF3]">
              Multi-Horizon Dst Forecast Trajectory (t+1h to t+12h)
            </h2>
            <p className="text-[11px] text-[#8B949E]">
              Physics-guided residual trajectory with Mondrian 95% conformal band and NOAA geomagnetic storm thresholds
            </p>
          </div>
          <div className="flex items-center gap-4 text-[11px] font-mono-tabular text-[#8B949E]">
            <span className="flex items-center gap-1.5">
              <span className="w-3 h-0.5 bg-[#E6EDF3] inline-block" /> Active Forecast
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-3 h-0.5 bg-[#2EA043] inline-block" /> LightGBM
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-3 h-0.5 bg-[#8B949E] inline-block" /> Temporal GRU
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-3 h-0.5 bg-[#4B6B94] inline-block" /> ODE Baseline
            </span>
          </div>
        </div>

        <div className="h-[340px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={chartData} margin={{ top: 12, right: 24, left: 12, bottom: 8 }}>
              <CartesianGrid stroke="#1B212C" strokeDasharray="3 3" />
              <XAxis
                dataKey="label"
                stroke="#6E7681"
                padding={{ left: 18, right: 18 }}
                tick={{ fill: '#9BA3B0', fontSize: 11, fontFamily: 'JetBrains Mono' }}
              />
              <YAxis
                domain={[-450, 60]}
                tickMargin={8}
                stroke="#6E7681"
                tick={{ fill: '#9BA3B0', fontSize: 11, fontFamily: 'JetBrains Mono' }}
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
              <ReferenceLine
                y={-30}
                stroke="#4B6B94"
                strokeDasharray="4 4"
                label={{ value: 'Unsettled (-30 nT)', fill: '#6E88A8', fontSize: 10, position: 'insideBottomRight' }}
              />
              <ReferenceLine
                y={-50}
                stroke="#D29922"
                strokeDasharray="4 4"
                label={{ value: 'G1 Active (-50 nT)', fill: '#D29922', fontSize: 10, position: 'insideBottomRight' }}
              />
              <ReferenceLine
                y={-100}
                stroke="#D29922"
                strokeDasharray="4 4"
                label={{ value: 'G3 Strong (-100 nT)', fill: '#D29922', fontSize: 10, position: 'insideBottomRight' }}
              />
              <ReferenceLine
                y={-200}
                stroke="#E5534B"
                strokeDasharray="4 4"
                label={{ value: 'G4/G5 Severe (-200 nT)', fill: '#E5534B', fontSize: 10, position: 'insideBottomRight' }}
              />
              <Area
                type="monotone"
                dataKey="band"
                stroke="none"
                fill="#4B6B94"
                fillOpacity={0.2}
                name="95% Conformal Band"
              />
              <Line
                type="monotone"
                dataKey="ode"
                stroke="#4B6B94"
                strokeWidth={1.3}
                strokeDasharray="2 3"
                dot={false}
                name="O'Brien-McPherron ODE (nT)"
              />
              <Line
                type="monotone"
                dataKey="lgbm"
                stroke="#2EA043"
                strokeWidth={1.5}
                strokeDasharray="3 3"
                dot={{ r: 2.5, fill: '#2EA043' }}
                name="LightGBM Residual (nT)"
              />
              <Line
                type="monotone"
                dataKey="gru"
                stroke="#8B949E"
                strokeWidth={1.5}
                strokeDasharray="5 3"
                dot={{ r: 2.5, fill: '#8B949E' }}
                name="PyTorch Temporal GRU (nT)"
              />
              <Line
                type="monotone"
                dataKey="predicted"
                stroke="#E6EDF3"
                strokeWidth={2.5}
                dot={{ r: 4, fill: '#E6EDF3', stroke: '#090C10', strokeWidth: 1.5 }}
                name="Active Forecast (nT)"
              />
            </ComposedChart>
          </ResponsiveContainer>
        </div>

        {/* Tabular Forecast Readout */}
        <div className="overflow-x-auto border-t border-[#222936] pt-3">
          <table className="w-full text-left text-[11px] font-mono-tabular">
            <thead>
              <tr className="text-[#8B949E] border-b border-[#222936]">
                <th className="py-1.5 font-medium">Horizon</th>
                <th className="py-1.5 font-medium">Active Dst</th>
                <th className="py-1.5 font-medium">95% Lower</th>
                <th className="py-1.5 font-medium">95% Upper</th>
                <th className="py-1.5 font-medium">ODE Baseline</th>
                <th className="py-1.5 font-medium">LightGBM</th>
                <th className="py-1.5 font-medium">XGBoost</th>
                <th className="py-1.5 font-medium">Temporal GRU</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#1B212C]">
              {(prediction?.forecasts ?? []).map((f) => (
                <tr key={f.horizon} className="text-[#E6EDF3]">
                  <td className="py-1.5 font-semibold">{f.horizon}</td>
                  <td className="py-1.5 font-semibold">{f.predicted_dst.toFixed(1)} nT</td>
                  <td className="py-1.5 text-[#9BA3B0]">{f.lower_95.toFixed(1)} nT</td>
                  <td className="py-1.5 text-[#9BA3B0]">{f.upper_95.toFixed(1)} nT</td>
                  <td className="py-1.5 text-[#6E88A8]">{(f.ode_dst ?? f.predicted_dst).toFixed(1)} nT</td>
                  <td className="py-1.5 text-[#2EA043]">{f.lgbm_dst.toFixed(1)} nT</td>
                  <td className="py-1.5 text-[#9BA3B0]">{(f.xgb_dst ?? f.lgbm_dst).toFixed(1)} nT</td>
                  <td className="py-1.5 text-[#9BA3B0]">{(f.gru_dst ?? f.mlp_dst).toFixed(1)} nT</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Multi-Storm Historical Replay Scrubber */}
      <div className="hud-panel p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-[12px] font-semibold text-[#E6EDF3]">
              Historic Geomagnetic Storm Replay (72-Hour OMNI2 Sequence)
            </h3>
            <p className="text-[11px] text-[#8B949E]">
              Select a benchmark storm and scrub hourly frames to anchor the 24-hour GRU sequence context
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <select
              aria-label="Select historic geomagnetic storm"
              value={selectedStormKey}
              onChange={(e) => {
                const nextKey = e.target.value
                onSelectStormKey(nextKey)
                const first = stormReplays[nextKey]?.frames[0]
                if (first) onSelectReplayFrame(first, nextKey)
              }}
              className="h-7 px-2 rounded-[3px] border border-[#222936] bg-[#0B0F15] text-[11px] text-[#E6EDF3] focus:outline-none focus:border-[#485468]"
            >
              {stormKeys.map((k) => (
                <option key={k} value={k} className="bg-[#11161F] text-[#E6EDF3]">
                  {k}
                </option>
              ))}
            </select>

            <button
              type="button"
              disabled={replayFrames.length === 0}
              onClick={() => setPlaying((p) => !p)}
              className="h-7 px-2.5 rounded-[3px] border border-[#222936] bg-[#0B0F15] hover:border-[#343E52] text-[11px] text-[#E6EDF3] flex items-center gap-1.5"
            >
              {playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              <span>{playing ? 'Pause' : 'Play Replay'}</span>
            </button>
            <button
              type="button"
              disabled={replayFrames.length === 0}
              onClick={() => {
                setPlaying(false)
                setFrameIndex(0)
                if (replayFrames[0]) onSelectReplayFrame(replayFrames[0], activeStormLabel)
              }}
              className="h-7 px-2 rounded-[3px] border border-[#222936] bg-[#0B0F15] hover:border-[#343E52] text-[11px] text-[#9BA3B0] flex items-center gap-1"
            >
              <RotateCcw className="w-3 h-3" />
              Reset
            </button>
          </div>
        </div>

        {replayFrames.length > 0 && activeFrame ? (
          <div className="space-y-2.5">
            <input
              type="range"
              className="hud-slider"
              min={0}
              max={replayFrames.length - 1}
              step={1}
              value={frameIndex}
              onChange={(e) => {
                const idx = parseInt(e.target.value, 10)
                setFrameIndex(idx)
                onSelectReplayFrame(replayFrames[idx], activeStormLabel)
              }}
            />
            <div className="grid grid-cols-2 md:grid-cols-5 gap-2 text-[11px] font-mono-tabular">
              <div className="bg-[#0B0F15] border border-[#222936] rounded-[3px] px-2.5 py-1.5">
                <div className="text-[10px] text-[#6E7681]">Timestamp (UTC)</div>
                <div className="text-[#E6EDF3]">{activeFrame.timestamp.replace('T', ' ').replace('Z', '')}</div>
              </div>
              <div className="bg-[#0B0F15] border border-[#222936] rounded-[3px] px-2.5 py-1.5">
                <div className="text-[10px] text-[#6E7681]">Observed Dst</div>
                <div className={activeFrame.current_dst <= -100 ? 'text-[#E5534B]' : 'text-[#E6EDF3]'}>
                  {activeFrame.current_dst.toFixed(0)} nT
                </div>
              </div>
              <div className="bg-[#0B0F15] border border-[#222936] rounded-[3px] px-2.5 py-1.5">
                <div className="text-[10px] text-[#6E7681]">Solar Wind Speed</div>
                <div className="text-[#E6EDF3]">{activeFrame.velocity.toFixed(1)} km/s</div>
              </div>
              <div className="bg-[#0B0F15] border border-[#222936] rounded-[3px] px-2.5 py-1.5">
                <div className="text-[10px] text-[#6E7681]">IMF Bz GSM</div>
                <div className={activeFrame.imf_bz <= -10 ? 'text-[#E5534B]' : 'text-[#E6EDF3]'}>
                  {activeFrame.imf_bz.toFixed(1)} nT
                </div>
              </div>
              <div className="bg-[#0B0F15] border border-[#222936] rounded-[3px] px-2.5 py-1.5">
                <div className="text-[10px] text-[#6E7681]">Frame</div>
                <div className="text-[#E6EDF3]">
                  {frameIndex + 1} / {replayFrames.length}
                </div>
              </div>
            </div>
          </div>
        ) : (
          <div className="text-[11px] font-mono-tabular text-[#6E7681]">
            Loading historical storm replay frames from API...
          </div>
        )}
      </div>
    </div>
  )
}
