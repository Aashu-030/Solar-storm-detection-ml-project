import type { PredictResponse } from '../types'

interface InfrastructureRiskViewProps {
  prediction: PredictResponse | null
}

function levelColor(level: 'nominal' | 'elevated' | 'critical'): string {
  if (level === 'critical') return '#E5534B'
  if (level === 'elevated') return '#D29922'
  return '#2EA043'
}

interface RiskBarCardProps {
  title: string
  subtitle: string
  valueText: string
  statusText: string
  level: 'nominal' | 'elevated' | 'critical'
  percent: number
  scaleLabels: [string, string, string]
  guidance: string
}

function RiskBarCard({
  title,
  subtitle,
  valueText,
  statusText,
  level,
  percent,
  scaleLabels,
  guidance,
}: RiskBarCardProps) {
  const accent = levelColor(level)
  const clamped = Math.min(100, Math.max(0, percent))

  return (
    <div className="hud-panel p-4 space-y-3">
      <div className="flex items-start justify-between gap-3">
        <div>
          <h3 className="text-[13px] font-semibold text-[#E6EDF3]">{title}</h3>
          <p className="text-[11px] text-[#8B949E]">{subtitle}</p>
        </div>
        <span
          className="font-mono-tabular text-[10px] px-2 py-0.5 rounded-[2px] border"
          style={{
            color: accent,
            borderColor: `${accent}55`,
            backgroundColor: `${accent}14`,
          }}
        >
          {statusText}
        </span>
      </div>

      <div className="font-mono-tabular text-[24px] font-semibold text-[#E6EDF3]">{valueText}</div>

      <div className="space-y-1.5">
        <div className="h-2 w-full bg-[#090C10] border border-[#222936] rounded-[2px] overflow-hidden">
          <div
            className="h-full transition-all duration-300"
            style={{ width: `${clamped}%`, backgroundColor: accent }}
          />
        </div>
        <div className="flex items-center justify-between font-mono-tabular text-[10px] text-[#6E7681]">
          <span>{scaleLabels[0]}</span>
          <span>{scaleLabels[1]}</span>
          <span>{scaleLabels[2]}</span>
        </div>
      </div>

      <div className="border-t border-[#222936] pt-2.5 text-[11px] text-[#9BA3B0] leading-relaxed">
        {guidance}
      </div>
    </div>
  )
}

export function InfrastructureRiskView({ prediction }: InfrastructureRiskViewProps) {
  const risk = prediction?.infrastructure_risk
  const phys = prediction?.physics

  const gic = risk?.gic_a_per_km ?? 0
  const gicLevel = risk?.gic_level ?? 'nominal'

  const drag = risk?.satellite_drag_multiplier ?? 1
  const dragLevel = risk?.drag_level ?? 'nominal'

  const hfInt = risk?.hf_level_int ?? 0
  const hfScale = risk?.hf_blackout_scale ?? 'R0'
  const hfLevel: 'nominal' | 'elevated' | 'critical' =
    hfInt >= 4 ? 'critical' : hfInt >= 2 ? 'elevated' : 'nominal'

  return (
    <div className="h-full overflow-y-auto p-4 space-y-4 bg-[#090C10]">
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <RiskBarCard
          title="Power Grid GIC Load"
          subtitle="Geomagnetically induced current in high-latitude transmission lines"
          valueText={`${gic.toFixed(2)} A/km`}
          statusText={gicLevel.toUpperCase()}
          level={gicLevel}
          percent={(gic / 35) * 100}
          scaleLabels={['0 A/km', '15 A/km', '35 A/km']}
          guidance={
            gicLevel === 'critical'
              ? 'Severe transformer half-cycle saturation risk. Activate reactive power reserves and high-voltage voltage-control contingencies.'
              : gicLevel === 'elevated'
                ? 'Elevated GIC levels detected. Monitor neutral-ground transformer currents across latitudes above 50°.'
                : 'Nominal grid conditions. Standard substation telemetry monitoring.'
          }
        />

        <RiskBarCard
          title="LEO Satellite Thermospheric Drag"
          subtitle="Upper-atmosphere density expansion multiplier at 300–550 km altitude"
          valueText={`${drag.toFixed(2)}x`}
          statusText={dragLevel.toUpperCase()}
          level={dragLevel}
          percent={((drag - 1) / 7.5) * 100}
          scaleLabels={['1.0x Baseline', '4.5x High', '8.5x Extreme']}
          guidance={
            dragLevel === 'critical'
              ? 'Rapid orbital decay and conjunction-screening uncertainty. Schedule station-keeping burns and increase ephemeris update cadence.'
              : dragLevel === 'elevated'
                ? 'Moderate thermospheric heating. Update atmospheric drag coefficients for low-perigee spacecraft.'
                : 'Nominal thermospheric density profile. Standard orbit determination schedules apply.'
          }
        />

        <RiskBarCard
          title="Polar Aviation HF Radio Blackout"
          subtitle="High-latitude D-region absorption and trans-polar voice/data degradation"
          valueText={hfScale}
          statusText={`LEVEL ${hfInt} / 5`}
          level={hfLevel}
          percent={(hfInt / 5) * 100}
          scaleLabels={['R0 Clear', 'R2–R3 Degraded', 'R5 Blackout']}
          guidance={
            hfLevel === 'critical'
              ? 'Severe polar HF communications blackout and GNSS scintillation. Transition polar flights to SATCOM backup or lower-latitude routing.'
              : hfLevel === 'elevated'
                ? 'Intermittent HF fadeouts above 65° geomagnetic latitude. Verify alternate communication relays.'
                : 'Clear HF radio propagation across polar air routes.'
          }
        />
      </div>

      {/* Solar Wind Regime & Magnetospheric Driver Summary */}
      <div className="hud-panel p-4 grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="space-y-2">
          <h3 className="text-[12px] font-semibold text-[#E6EDF3]">
            Solar Wind Driver Classification (CME vs. CIR)
          </h3>
          <p className="text-[11px] text-[#8B949E] leading-relaxed">
            Distinguishes low-beta magnetic cloud ejecta (ICME) from high-speed coronal hole streams (CIR) using thermal-to-magnetic pressure ratio (Plasma Beta).
          </p>
          <div className="pt-1 flex items-center gap-3">
            <span className="font-mono-tabular text-[12px] px-2.5 py-1 rounded-[3px] border border-[#222936] bg-[#0B0F15] text-[#E6EDF3]">
              {phys?.regime ?? 'Ambient Solar Wind'}
            </span>
            <span className="font-mono-tabular text-[11px] text-[#9BA3B0]">
              Plasma Beta: {(phys?.plasma_beta ?? 0).toFixed(3)}
            </span>
          </div>
        </div>

        <div className="border-t md:border-t-0 md:border-l border-[#222936] pt-3 md:pt-0 md:pl-4">
          <div className="text-[12px] font-semibold text-[#E6EDF3] mb-2">
            Coupling Telemetry Readout
          </div>
          <dl className="grid grid-cols-2 gap-y-2 gap-x-4 text-[11px]">
            <div>
              <dt className="text-[#6E7681]">Interplanetary Ey</dt>
              <dd className="font-mono-tabular text-[#E6EDF3]">{(phys?.e_y_mv_m ?? 0).toFixed(2)} mV/m</dd>
            </div>
            <div>
              <dt className="text-[#6E7681]">Dynamic Pressure</dt>
              <dd className="font-mono-tabular text-[#E6EDF3]">{(phys?.p_dyn_npa ?? 0).toFixed(2)} nPa</dd>
            </div>
            <div>
              <dt className="text-[#6E7681]">Total IMF |B|</dt>
              <dd className="font-mono-tabular text-[#E6EDF3]">{(phys?.b_strength_nt ?? 0).toFixed(2)} nT</dd>
            </div>
            <div>
              <dt className="text-[#6E7681]">Magnetopause Rₘₚ</dt>
              <dd className="font-mono-tabular text-[#E6EDF3]">{(phys?.r_mp_re ?? 0).toFixed(2)} Rₑ</dd>
            </div>
          </dl>
        </div>
      </div>
    </div>
  )
}
