import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { PredictResponse } from '../types'

interface ShapAttributionViewProps {
  prediction: PredictResponse | null
}

export function ShapAttributionView({ prediction }: ShapAttributionViewProps) {
  const attributions = prediction?.shap_attributions ?? []
  const baseValue = prediction?.shap_base_value ?? 0
  const pred1h = prediction?.forecasts[0]?.predicted_dst ?? 0

  const chartData = attributions.map((item) => ({
    feature: item.feature,
    impact: item.shap_impact,
    value: item.value,
  }))

  return (
    <div className="h-full overflow-y-auto p-4 space-y-4 bg-[#090C10]">
      <div className="hud-panel p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#222936] pb-2.5">
          <div>
            <h2 className="text-[13px] font-semibold text-[#E6EDF3]">
              SHAP Feature Attribution — Dst (t+1h) Prediction Drivers
            </h2>
            <p className="text-[11px] text-[#8B949E]">
              Diverging marginal contributions pushing the forecast deeper into geomagnetic storm territory (negative) or recovery (positive)
            </p>
          </div>
          <div className="flex items-center gap-4 font-mono-tabular text-[11px]">
            <span className="text-[#8B949E]">
              Base: <span className="text-[#E6EDF3]">{baseValue.toFixed(1)} nT</span>
            </span>
            <span className="text-[#8B949E]">
              Predicted t+1h: <span className="text-[#E6EDF3]">{pred1h.toFixed(1)} nT</span>
            </span>
          </div>
        </div>

        <div className="h-[340px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={chartData}
              layout="vertical"
              margin={{ top: 8, right: 28, left: 12, bottom: 8 }}
            >
              <CartesianGrid stroke="#1B212C" strokeDasharray="3 3" horizontal={false} />
              <XAxis
                type="number"
                stroke="#6E7681"
                tick={{ fill: '#9BA3B0', fontSize: 11, fontFamily: 'JetBrains Mono' }}
                unit=" nT"
              />
              <YAxis
                type="category"
                dataKey="feature"
                width={245}
                stroke="#6E7681"
                tick={{ fill: '#E6EDF3', fontSize: 11, fontFamily: 'JetBrains Mono' }}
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
                formatter={(val) => [`${Number(val) >= 0 ? '+' : ''}${Number(val).toFixed(2)} nT`, 'SHAP Impact']}
              />
              <ReferenceLine x={0} stroke="#485468" strokeWidth={1.2} />
              <Bar dataKey="impact" radius={[2, 2, 2, 2]} barSize={20}>
                {chartData.map((entry) => (
                  <Cell
                    key={entry.feature}
                    fill={entry.impact < 0 ? '#E5534B' : '#2EA043'}
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Detailed Feature Attribution Table */}
      <div className="hud-panel p-4">
        <h3 className="text-[12px] font-semibold text-[#E6EDF3] mb-2.5">
          Top 8 Physical Drivers Breakdown
        </h3>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-[11px] font-mono-tabular">
            <thead>
              <tr className="text-[#8B949E] border-b border-[#222936]">
                <th className="py-1.5 font-medium">Rank</th>
                <th className="py-1.5 font-medium">Feature</th>
                <th className="py-1.5 font-medium">Active Input Value</th>
                <th className="py-1.5 font-medium">SHAP Impact (nT)</th>
                <th className="py-1.5 font-medium">Direction</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#1B212C]">
              {attributions.map((item, idx) => {
                const neg = item.shap_impact < 0
                return (
                  <tr key={item.feature} className="text-[#E6EDF3]">
                    <td className="py-1.5 text-[#6E7681]">0{idx + 1}</td>
                    <td className="py-1.5">{item.feature}</td>
                    <td className="py-1.5 text-[#9BA3B0]">{item.value.toFixed(2)}</td>
                    <td className="py-1.5" style={{ color: neg ? '#E5534B' : '#2EA043' }}>
                      {item.shap_impact >= 0 ? '+' : ''}
                      {item.shap_impact.toFixed(2)} nT
                    </td>
                    <td className="py-1.5 text-[#8B949E]">
                      {neg ? 'Intensifies storm' : 'Stabilizes field'}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}
