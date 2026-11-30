import { useEffect, useState } from 'react'
import { Download, PanelLeftClose, PanelLeftOpen, Radio, ShieldCheck } from 'lucide-react'
import type { EngineOption } from '../types'

interface TopCommandBarProps {
  drawerOpen: boolean
  onToggleDrawer: () => void
  liveNoaa: boolean
  liveStatusText: string
  onToggleLiveNoaa: () => void
  presetNames: string[]
  selectedPreset: string
  onSelectPreset: (name: string) => void
  engine: EngineOption
  onSelectEngine: (engine: EngineOption) => void
  onDownloadPdf: () => void
  pdfBusy: boolean
  sha256Verified: boolean
}

const ENGINE_OPTIONS: { value: EngineOption; label: string }[] = [
  { value: 'ensemble', label: 'Stacking Ensemble' },
  { value: 'gru', label: 'PyTorch Temporal GRU' },
  { value: 'lightgbm', label: 'LightGBM (Residual)' },
  { value: 'xgboost', label: 'XGBoost (Residual)' },
  { value: 'ode', label: "O'Brien–McPherron ODE" },
]

export function TopCommandBar({
  drawerOpen,
  onToggleDrawer,
  liveNoaa,
  liveStatusText,
  onToggleLiveNoaa,
  presetNames,
  selectedPreset,
  onSelectPreset,
  engine,
  onSelectEngine,
  onDownloadPdf,
  pdfBusy,
  sha256Verified,
}: TopCommandBarProps) {
  const [utcTime, setUtcTime] = useState(() => new Date().toISOString().slice(11, 19))

  useEffect(() => {
    const id = window.setInterval(() => {
      setUtcTime(new Date().toISOString().slice(11, 19))
    }, 1000)
    return () => window.clearInterval(id)
  }, [])

  return (
    <header className="h-12 shrink-0 bg-[#0D1117] border-b border-[#222936] px-3 flex items-center justify-between gap-3 select-none">
      {/* Left: Drawer Toggle & Operational Title */}
      <div className="flex items-center gap-3 min-w-0">
        <button
          type="button"
          onClick={onToggleDrawer}
          title={drawerOpen ? 'Collapse telemetry drawer' : 'Expand telemetry drawer'}
          className="h-7 w-7 flex items-center justify-center rounded-[3px] border border-[#222936] bg-[#11161F] text-[#9BA3B0] hover:text-[#E6EDF3] hover:border-[#343E52] transition-colors"
        >
          {drawerOpen ? <PanelLeftClose className="w-3.5 h-3.5" /> : <PanelLeftOpen className="w-3.5 h-3.5" />}
        </button>

        <div className="flex items-center gap-2.5 min-w-0">
          <h1 className="text-[13px] font-semibold tracking-tight text-[#E6EDF3] truncate">
            Space Weather Operations — Geomagnetic Forecast
          </h1>
          {sha256Verified && (
            <span
              title="All model weights and metadata verified against SHA-256 manifest"
              className="hidden xl:inline-flex items-center gap-1 px-1.5 py-0.5 rounded-[3px] border border-[#222936] bg-[#11161F] text-[10px] font-mono-tabular text-[#2EA043]"
            >
              <ShieldCheck className="w-3 h-3" />
              SHA-256
            </span>
          )}
        </div>
      </div>

      {/* Right: UTC Clock, Live Toggle, Preset, Engine, PDF */}
      <div className="flex items-center gap-2.5 shrink-0">
        {/* Live UTC Clock */}
        <div className="hidden md:flex items-center gap-1.5 px-2 h-7 rounded-[3px] border border-[#222936] bg-[#11161F] text-[11px] font-mono-tabular text-[#9BA3B0]">
          <span className="text-[#6E7681]">UTC</span>
          <span className="text-[#E6EDF3] font-medium">{utcTime}</span>
        </div>

        {/* Live NOAA SWPC Stream Toggle */}
        <button
          type="button"
          onClick={onToggleLiveNoaa}
          title={liveStatusText}
          className={`h-7 px-2.5 rounded-[3px] border text-[11px] font-medium flex items-center gap-2 transition-colors ${
            liveNoaa
              ? 'border-[#2EA043] bg-[#2EA043]/15 text-[#E6EDF3]'
              : 'border-[#222936] bg-[#11161F] text-[#9BA3B0] hover:text-[#E6EDF3] hover:border-[#343E52]'
          }`}
        >
          <Radio className={`w-3.5 h-3.5 ${liveNoaa ? 'text-[#2EA043]' : 'text-[#6E7681]'}`} />
          <span>Live NOAA SWPC</span>
          <span
            className={`w-6 h-3.5 rounded-[2px] relative inline-flex items-center transition-colors ${
              liveNoaa ? 'bg-[#2EA043]' : 'bg-[#222936]'
            }`}
          >
            <span
              className={`w-2.5 h-2.5 rounded-[1px] bg-[#E6EDF3] transition-transform ${
                liveNoaa ? 'translate-x-3' : 'translate-x-0.5'
              }`}
            />
          </span>
        </button>

        {/* Scenario Preset Selector */}
        <select
          aria-label="Scenario preset"
          value={selectedPreset}
          onChange={(e) => onSelectPreset(e.target.value)}
          className="h-7 px-2 rounded-[3px] border border-[#222936] bg-[#11161F] text-[11px] text-[#E6EDF3] focus:outline-none focus:border-[#485468]"
        >
          {presetNames.map((name) => (
            <option key={name} value={name} className="bg-[#11161F] text-[#E6EDF3]">
              {name}
            </option>
          ))}
        </select>

        {/* Forecasting Engine Selector */}
        <select
          aria-label="Forecasting engine"
          value={engine}
          onChange={(e) => onSelectEngine(e.target.value as EngineOption)}
          className="h-7 px-2 rounded-[3px] border border-[#222936] bg-[#11161F] text-[11px] text-[#E6EDF3] focus:outline-none focus:border-[#485468]"
        >
          {ENGINE_OPTIONS.map((opt) => (
            <option key={opt.value} value={opt.value} className="bg-[#11161F] text-[#E6EDF3]">
              {opt.label}
            </option>
          ))}
        </select>

        {/* Download Mission PDF */}
        <button
          type="button"
          onClick={onDownloadPdf}
          disabled={pdfBusy}
          className="h-7 px-2.5 rounded-[3px] border border-[#30394A] bg-[#161C27] hover:bg-[#1D2533] text-[11px] font-medium text-[#E6EDF3] flex items-center gap-1.5 disabled:opacity-50 transition-colors"
        >
          <Download className="w-3.5 h-3.5 text-[#9BA3B0]" />
          <span>{pdfBusy ? 'Generating...' : 'Download Mission PDF'}</span>
        </button>
      </div>
    </header>
  )
}
