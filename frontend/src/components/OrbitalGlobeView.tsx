import { useEffect, useMemo, useRef, useState } from 'react'
import Globe, { type GlobeMethods } from 'react-globe.gl'
import * as THREE from 'three'
import type { PredictResponse } from '../types'

interface OrbitalGlobeViewProps {
  prediction: PredictResponse | null
  currentDst: number
}

interface GlobePath {
  id: string
  coords: [number, number, number][]
  color: string
  stroke: number
}

function getSemanticColor(severity?: string): string {
  if (severity === 'critical' || severity === 'high') return '#E5534B'
  if (severity === 'moderate') return '#D29922'
  return '#2EA043'
}

export function OrbitalGlobeView({ prediction, currentDst }: OrbitalGlobeViewProps) {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const globeRef = useRef<GlobeMethods | undefined>(undefined)
  const magnetopauseGroupRef = useRef<THREE.Group | null>(null)
  const [size, setSize] = useState({ width: 960, height: 640 })

  useEffect(() => {
    const el = containerRef.current
    if (!el) return
    const ro = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect
      if (rect && rect.width > 0 && rect.height > 0) {
        setSize({ width: Math.floor(rect.width), height: Math.floor(rect.height) })
      }
    })
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  const phys = prediction?.physics
  const storm = prediction?.storm_classification
  const dst1h = prediction?.forecasts[0]?.predicted_dst ?? currentDst
  const margin1h = prediction?.forecasts[0]?.conformal_margin ?? 6.41
  const conformalRegime = prediction?.conformal_regime ?? prediction?.forecasts[0]?.conformal_regime ?? 'quiet'
  const isDisturbedRegime = conformalRegime === 'disturbed'
  const rMp = phys?.r_mp_re ?? 10.2
  const geoExposed = phys?.geo_exposed ?? false
  const auroralLat = phys?.auroral_equatorward_lat_deg ?? 66.0
  const severityColor = getSemanticColor(storm?.severity)

  // Initial camera framing over North Atlantic / Polar view
  useEffect(() => {
    const g = globeRef.current
    if (!g) return
    g.pointOfView({ lat: 38, lng: -45, altitude: 2.35 }, 0)
    const controls = g.controls()
    if (controls) {
      controls.autoRotate = true
      controls.autoRotateSpeed = 0.28
      controls.enableDamping = true
    }
  }, [])

  // 3D Wireframe Magnetopause Bow-Shock Shell + 6.6 Rₑ GEO Reference Ring
  useEffect(() => {
    const g = globeRef.current
    if (!g) return
    const scene = g.scene()
    if (!scene) return

    if (magnetopauseGroupRef.current) {
      scene.remove(magnetopauseGroupRef.current)
      magnetopauseGroupRef.current.traverse((obj) => {
        if (obj instanceof THREE.Mesh) {
          obj.geometry.dispose()
          if (Array.isArray(obj.material)) {
            obj.material.forEach((m) => m.dispose())
          } else {
            obj.material.dispose()
          }
        }
      })
    }

    const globeRadius = g.getGlobeRadius() // typically 100
    const group = new THREE.Group()

    // Scale physical Rₘₚ (4..14 Rₑ) smoothly into visual orbit space around the globe
    // GEO (6.6 Rₑ) maps to 1.52 * globeRadius
    const geoVisualRadius = globeRadius * 1.52
    const mpVisualRadius = globeRadius * (1.08 + ((Math.min(14, Math.max(4, rMp)) - 4) / 10) * 1.15)

    // Dayside magnetopause bow-shock wireframe hemisphere
    const bowGeo = new THREE.SphereGeometry(
      mpVisualRadius,
      28,
      18,
      -Math.PI * 0.55,
      Math.PI * 1.1,
      Math.PI * 0.12,
      Math.PI * 0.76,
    )
    const bowMat = new THREE.MeshBasicMaterial({
      color: geoExposed ? '#E5534B' : '#4B6B94',
      wireframe: true,
      transparent: true,
      opacity: geoExposed ? 0.28 : 0.18,
    })
    const bowMesh = new THREE.Mesh(bowGeo, bowMat)
    group.add(bowMesh)

    // Geosynchronous (6.6 Rₑ) Equatorial Reference Ring
    const geoRingGeo = new THREE.TorusGeometry(geoVisualRadius, 0.35, 8, 96)
    const geoRingMat = new THREE.MeshBasicMaterial({
      color: geoExposed ? '#D29922' : '#30394A',
      transparent: true,
      opacity: 0.55,
    })
    const geoRing = new THREE.Mesh(geoRingGeo, geoRingMat)
    geoRing.rotation.x = Math.PI / 2
    group.add(geoRing)

    scene.add(group)
    magnetopauseGroupRef.current = group

    return () => {
      scene.remove(group)
    }
  }, [rMp, geoExposed])

  // Dynamic Auroral Oval rings (North + South) + 53° LEO Orbital Track
  const pathsData = useMemo<GlobePath[]>(() => {
    const step = 4
    const buildOval = (baseLat: number, hemisphere: 1 | -1, alt: number): [number, number, number][] => {
      const pts: [number, number, number][] = []
      for (let lon = -180; lon <= 180; lon += step) {
        const rad = ((lon + 72.6) * Math.PI) / 180 + (hemisphere === -1 ? Math.PI : 0)
        const lat = hemisphere * Math.min(88, Math.max(34, baseLat + 4.2 * Math.cos(rad)))
        pts.push([lat, lon, alt])
      }
      return pts
    }

    const leoTrack: [number, number, number][] = []
    for (let lon = -180; lon <= 180; lon += 3) {
      const lat = 53.0 * Math.sin(((lon * 1.5) * Math.PI) / 180)
      leoTrack.push([lat, lon, 0.12])
    }

    const polewardLat = Math.min(82, auroralLat + 7.5)
    const midLat = 0.5 * (auroralLat + polewardLat)

    return [
      { id: 'north-eq', coords: buildOval(auroralLat, 1, 0.018), color: severityColor, stroke: 2.2 },
      { id: 'north-mid', coords: buildOval(midLat, 1, 0.022), color: severityColor, stroke: 3.6 },
      { id: 'north-pole', coords: buildOval(polewardLat, 1, 0.018), color: severityColor, stroke: 1.0 },
      { id: 'south-eq', coords: buildOval(auroralLat, -1, 0.018), color: severityColor, stroke: 2.2 },
      { id: 'south-mid', coords: buildOval(midLat, -1, 0.022), color: severityColor, stroke: 3.6 },
      { id: 'leo-orbit', coords: leoTrack, color: '#6E88A8', stroke: 1.1 },
    ]
  }, [auroralLat, severityColor])

  // Magnetopause bar percentage (4 Rₑ to 14 Rₑ)
  const mpPct = Math.min(100, Math.max(0, ((rMp - 4) / 10) * 100))
  const geoMarkerPct = ((6.6 - 4) / 10) * 100 // 26%

  return (
    <div ref={containerRef} className="relative w-full h-full bg-[#090C10] overflow-hidden">
      {/* Full-Bleed WebGL 3D Earth Globe */}
      <Globe
        ref={globeRef}
        width={size.width}
        height={size.height}
        backgroundColor="#090C10"
        globeImageUrl="/textures/earth-night.jpg"
        bumpImageUrl="/textures/earth-topology.png"
        showAtmosphere={true}
        atmosphereColor="#3B5B85"
        atmosphereAltitude={0.14}
        pathsData={pathsData}
        pathPoints="coords"
        pathPointLat={(p: [number, number, number]) => p[0]}
        pathPointLng={(p: [number, number, number]) => p[1]}
        pathPointAlt={(p: [number, number, number]) => p[2]}
        pathColor={(d: object) => (d as GlobePath).color}
        pathStroke={(d: object) => (d as GlobePath).stroke}
        pathTransitionDuration={300}
      />

      {/* Left Floating HUD Overlay: Primary KPIs */}
      <div className="absolute top-3 left-3 w-[258px] space-y-2 pointer-events-auto">
        <div className="hud-panel p-3 space-y-1.5">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[10px] font-medium text-[#8B949E]">Predicted Dst (t+1h)</span>
            <span
              className={`font-mono-tabular text-[9px] px-1.5 py-0.5 rounded-[2px] border ${
                isDisturbedRegime
                  ? 'border-[#D29922]/50 bg-[#D29922]/12 text-[#D29922]'
                  : 'border-[#222936] bg-[#0B0F15] text-[#8B949E]'
              }`}
            >
              {isDisturbedRegime ? 'Disturbed |Bz| > 10 nT' : 'Quiet |Bz| ≤ 10 nT'}
            </span>
          </div>
          <div className="flex items-baseline justify-between">
            <span className="font-mono-tabular text-[22px] font-semibold" style={{ color: severityColor }}>
              {dst1h.toFixed(1)}
              <span className="text-[12px] text-[#8B949E] ml-1">nT</span>
            </span>
            <span className="font-mono-tabular text-[10px] text-[#8B949E]">
              ±{margin1h.toFixed(2)} nT (95%)
            </span>
          </div>
        </div>

        <div className="hud-panel p-3 space-y-1">
          <div className="text-[10px] font-medium text-[#8B949E]">NOAA Storm Scale</div>
          <div className="flex items-baseline justify-between gap-2">
            <span className="text-[16px] font-semibold" style={{ color: severityColor }}>
              {storm?.label ?? 'G0 Quiet'}
            </span>
            <span className="text-[10px] text-[#8B949E] truncate">
              {storm?.category ?? 'Quiet Field'}
            </span>
          </div>
        </div>

        <div className="hud-panel p-3 grid grid-cols-2 gap-3">
          <div>
            <div className="text-[10px] font-medium text-[#8B949E]">Interplanetary Ey</div>
            <div className="font-mono-tabular text-[15px] font-semibold text-[#E6EDF3] mt-0.5">
              {(phys?.e_y_mv_m ?? 0).toFixed(2)}
              <span className="text-[10px] text-[#6E7681] ml-1">mV/m</span>
            </div>
          </div>
          <div className="border-l border-[#222936] pl-3">
            <div className="text-[10px] font-medium text-[#8B949E]">Dynamic Pressure</div>
            <div className="font-mono-tabular text-[15px] font-semibold text-[#E6EDF3] mt-0.5">
              {(phys?.p_dyn_npa ?? 0).toFixed(2)}
              <span className="text-[10px] text-[#6E7681] ml-1">nPa</span>
            </div>
          </div>
        </div>
      </div>

      {/* Right Floating HUD Overlay: Magnetopause Range Bar + Key-Value Table */}
      <div className="absolute top-3 right-3 w-[292px] space-y-2 pointer-events-auto">
        <div className="hud-panel p-3.5 space-y-2.5">
          <div className="flex items-baseline justify-between">
            <span className="text-[11px] font-semibold text-[#E6EDF3]">
              Magnetopause Standoff (Rₘₚ)
            </span>
            <span
              className="font-mono-tabular text-[14px] font-semibold"
              style={{ color: geoExposed ? '#E5534B' : rMp <= 8.5 ? '#D29922' : '#2EA043' }}
            >
              {rMp.toFixed(2)} Rₑ
            </span>
          </div>

          {/* Slim Horizontal Range Bar (4 Rₑ to 14 Rₑ) with 6.6 Rₑ GEO Threshold */}
          <div className="space-y-1.5">
            <div className="relative h-2.5 bg-[#090C10] border border-[#222936] rounded-[2px]">
              {/* Fill bar */}
              <div
                className="h-full transition-all duration-300"
                style={{
                  width: `${mpPct}%`,
                  backgroundColor: geoExposed ? '#E5534B' : rMp <= 8.5 ? '#D29922' : '#2EA043',
                  opacity: 0.85,
                }}
              />
              {/* Crisp 6.6 Rₑ GEO Threshold Vertical Marker */}
              <div
                title="Geosynchronous Orbit Threshold (6.6 Rₑ)"
                className="absolute -top-1 -bottom-1 w-[1.5px] bg-[#E6EDF3]"
                style={{ left: `${geoMarkerPct}%` }}
              />
            </div>

            <div className="flex items-center justify-between font-mono-tabular text-[10px] text-[#6E7681]">
              <span>4.0 Rₑ</span>
              <span className="text-[#9BA3B0]">6.6 Rₑ GEO Threshold</span>
              <span>14.0 Rₑ</span>
            </div>
          </div>

          <div
            className={`text-[10px] font-mono-tabular px-2 py-1 rounded-[2px] border ${
              geoExposed
                ? 'border-[#E5534B]/50 bg-[#E5534B]/10 text-[#E5534B]'
                : 'border-[#222936] bg-[#0B0F15] text-[#8B949E]'
            }`}
          >
            {geoExposed
              ? 'ALERT: Magnetopause compressed inside GEO orbit'
              : 'NOMINAL: Magnetopause outside GEO orbit (6.6 Rₑ)'}
          </div>
        </div>

        {/* Aligned Key-Value Magnetospheric Telemetry Table */}
        <div className="hud-panel p-3.5 space-y-2">
          <div className="text-[11px] font-semibold text-[#E6EDF3] border-b border-[#222936] pb-1.5">
            Magnetospheric Geometry
          </div>
          <dl className="divide-y divide-[#1B212C] text-[11px]">
            <div className="py-1.5 flex items-center justify-between">
              <dt className="text-[#8B949E]">Auroral Reach</dt>
              <dd className="font-mono-tabular text-[#E6EDF3]">
                {auroralLat.toFixed(1)}° Geomagnetic Lat
              </dd>
            </div>
            <div className="py-1.5 flex items-center justify-between">
              <dt className="text-[#8B949E]">Total IMF |B|</dt>
              <dd className="font-mono-tabular text-[#E6EDF3]">
                {(phys?.b_strength_nt ?? 0).toFixed(1)} nT
              </dd>
            </div>
            <div className="py-1.5 flex items-center justify-between">
              <dt className="text-[#8B949E]">Newell Coupling</dt>
              <dd className="font-mono-tabular text-[#E6EDF3]">
                {Math.round(phys?.newell_coupling ?? 0).toLocaleString()}
              </dd>
            </div>
            <div className="py-1.5 flex items-center justify-between">
              <dt className="text-[#8B949E]">Plasma Beta</dt>
              <dd className="font-mono-tabular text-[#E6EDF3]">
                {(phys?.plasma_beta ?? 0).toFixed(3)}
              </dd>
            </div>
            <div className="pt-1.5 flex items-center justify-between gap-2">
              <dt className="text-[#8B949E]">Solar Wind Regime</dt>
              <dd className="font-mono-tabular text-[10px] px-1.5 py-0.5 rounded-[2px] border border-[#222936] bg-[#0B0F15] text-[#E6EDF3]">
                {phys?.regime ?? 'Ambient Solar Wind'}
              </dd>
            </div>
          </dl>
        </div>
      </div>

      {/* Bottom Legend Strip */}
      <div className="absolute bottom-3 left-1/2 -translate-x-1/2 hud-panel px-3 py-1.5 flex items-center gap-4 text-[10px] font-mono-tabular text-[#9BA3B0]">
        <span className="flex items-center gap-1.5">
          <span className="w-2.5 h-0.5 inline-block" style={{ backgroundColor: severityColor }} />
          Auroral Oval ({auroralLat.toFixed(1)}°)
        </span>
        <span className="flex items-center gap-1.5">
          <span className="w-2.5 h-0.5 inline-block bg-[#6E88A8]" />
          LEO Orbit (53°)
        </span>
        <span className="flex items-center gap-1.5">
          <span
            className="w-2.5 h-0.5 inline-block"
            style={{ backgroundColor: geoExposed ? '#E5534B' : '#4B6B94' }}
          />
          Magnetopause Shell ({rMp.toFixed(1)} Rₑ)
        </span>
      </div>
    </div>
  )
}
