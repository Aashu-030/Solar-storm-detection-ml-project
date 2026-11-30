import type { PresetValues } from '../types'

interface TelemetryDrawerProps {
  open: boolean
  telemetry: PresetValues
  onChange: (patch: Partial<PresetValues>) => void
  liveStatusText: string
  isLoading: boolean
}

interface SliderControlProps {
  label: string
  unit: string
  value: number
  min: number
  max: number
  step: number
  decimals?: number
  onChange: (val: number) => void
}

function SliderControl({
  label,
  unit,
  value,
  min,
  max,
  step,
  decimals = 1,
  onChange,
}: SliderControlProps) {
  return (
    <div className="space-y-1.5">
      <div className="flex items-baseline justify-between gap-2">
        <label className="text-[11px] font-medium text-[#9BA3B0]">{label}</label>
        <div className="font-mono-tabular text-[11px] text-[#E6EDF3]">
          <span>{value.toFixed(decimals)}</span>
          <span className="text-[#6E7681] ml-1">{unit}</span>
        </div>
      </div>
      <input
        type="range"
        className="hud-slider"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
      />
    </div>
  )
}

interface NumberControlProps {
  label: string
  unit: string
  value: number
  min: number
  max: number
  step: number
  onChange: (val: number) => void
}

function NumberControl({
  label,
  unit,
  value,
  min,
  max,
  step,
  onChange,
}: NumberControlProps) {
  return (
    <div className="space-y-1">
      <label className="block text-[10px] font-medium text-[#9BA3B0] whitespace-nowrap">
        {label} <span className="font-mono-tabular text-[#6E7681]">({unit})</span>
      </label>
      <input
        type="number"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => {
          const parsed = parseFloat(e.target.value)
          if (Number.isFinite(parsed)) {
            onChange(Math.min(max, Math.max(min, parsed)))
          }
        }}
        className="w-full h-7 px-2 rounded-[3px] border border-[#222936] bg-[#0B0F15] font-mono-tabular text-[11px] text-[#E6EDF3] focus:outline-none focus:border-[#485468]"
      />
    </div>
  )
}

export function TelemetryDrawer({
  open,
  telemetry,
  onChange,
  liveStatusText,
  isLoading,
}: TelemetryDrawerProps) {
  if (!open) return null

  return (
    <aside className="w-[272px] shrink-0 bg-[#0D1117] border-r border-[#222936] flex flex-col justify-between overflow-y-auto">
      <div className="p-3.5 space-y-4">
        <div className="flex items-center justify-between border-b border-[#222936] pb-2">
          <span className="text-[11px] font-semibold text-[#E6EDF3] tracking-wide">
            L1 Telemetry Inputs
          </span>
          <span className="font-mono-tabular text-[10px] text-[#6E7681]">
            {isLoading ? 'Syncing' : 'Ready'}
          </span>
        </div>

        <div className="space-y-3.5">
          <SliderControl
            label="Solar Wind Velocity"
            unit="km/s"
            value={telemetry.velocity}
            min={0}
            max={2000}
            step={5}
            decimals={1}
            onChange={(velocity) => onChange({ velocity })}
          />

          <SliderControl
            label="IMF Bz GSM"
            unit="nT"
            value={telemetry.imf_bz}
            min={-100}
            max={100}
            step={0.5}
            decimals={1}
            onChange={(imf_bz) => onChange({ imf_bz })}
          />

          <SliderControl
            label="Current Dst"
            unit="nT"
            value={telemetry.current_dst}
            min={-600}
            max={150}
            step={1}
            decimals={0}
            onChange={(current_dst) => onChange({ current_dst })}
          />
        </div>

        <div className="border-t border-[#222936] pt-3.5 grid grid-cols-2 gap-2.5">
          <NumberControl
            label="Proton Density"
            unit="cm⁻³"
            value={telemetry.proton_density}
            min={0}
            max={200}
            step={0.5}
            onChange={(proton_density) => onChange({ proton_density })}
          />
          <NumberControl
            label="Proton Temp"
            unit="K"
            value={telemetry.temperature}
            min={1000}
            max={5000000}
            step={10000}
            onChange={(temperature) => onChange({ temperature })}
          />
          <NumberControl
            label="IMF Bx"
            unit="nT"
            value={telemetry.imf_bx}
            min={-100}
            max={100}
            step={0.5}
            onChange={(imf_bx) => onChange({ imf_bx })}
          />
          <NumberControl
            label="IMF By"
            unit="nT"
            value={telemetry.imf_by}
            min={-100}
            max={100}
            step={0.5}
            onChange={(imf_by) => onChange({ imf_by })}
          />
        </div>
      </div>

      {/* Bottom Source Metadata */}
      <div className="p-3.5 border-t border-[#222936] bg-[#0B0F15] space-y-1">
        <div className="text-[10px] font-medium text-[#6E7681]">Telemetry Stream Status</div>
        <div className="font-mono-tabular text-[10px] text-[#9BA3B0] leading-relaxed">
          {liveStatusText}
        </div>
      </div>
    </aside>
  )
}
