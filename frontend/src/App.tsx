import { useCallback, useEffect, useRef, useState } from 'react'
import { Activity, BarChart3, CheckCircle2, Globe, ShieldAlert } from 'lucide-react'
import {
  downloadMissionPdf,
  fetchBenchmarks,
  fetchHealth,
  fetchLiveNoaa,
  fetchPresets,
  postPredict,
} from './api'
import { InfrastructureRiskView } from './components/InfrastructureRiskView'
import { MultiHorizonView } from './components/MultiHorizonView'
import { OrbitalGlobeView } from './components/OrbitalGlobeView'
import { ShapAttributionView } from './components/ShapAttributionView'
import { TelemetryDrawer } from './components/TelemetryDrawer'
import { TopCommandBar } from './components/TopCommandBar'
import { ValidationBenchmarksView } from './components/ValidationBenchmarksView'
import type {
  BenchmarksResponse,
  EngineOption,
  HealthResponse,
  PredictResponse,
  PresetValues,
  ReplayFrame,
  StormReplayBundle,
  ViewTab,
} from './types'

const DEFAULT_PRESETS: Record<string, PresetValues> = {
  'Quiet Solar Wind': {
    velocity: 420.0,
    proton_density: 4.5,
    temperature: 150000.0,
    imf_bx: -1.0,
    imf_by: 4.2,
    imf_bz: -1.2,
    current_dst: -5.0,
  },
  'G3 Moderate Storm': {
    velocity: 560.0,
    proton_density: 10.5,
    temperature: 240000.0,
    imf_bx: -5.2,
    imf_by: 6.5,
    imf_bz: -14.0,
    current_dst: -119.0,
  },
  'May 2024 G5 Superstorm Peak': {
    velocity: 719.1,
    proton_density: 24.0,
    temperature: 439243.0,
    imf_bx: -7.3,
    imf_by: -14.1,
    imf_bz: -25.2,
    current_dst: -406.0,
  },
}

const VIEW_TABS: { id: ViewTab; label: string; Icon: typeof Globe }[] = [
  { id: 'orbital', label: 'Orbital & Aurora View', Icon: Globe },
  { id: 'forecast', label: 'Multi-Horizon Forecast', Icon: Activity },
  { id: 'infrastructure', label: 'Infrastructure Risk', Icon: ShieldAlert },
  { id: 'shap', label: 'SHAP Attribution', Icon: BarChart3 },
  { id: 'benchmarks', label: 'Validation & Benchmarks', Icon: CheckCircle2 },
]

export default function App() {
  const [drawerOpen, setDrawerOpen] = useState(true)
  const [activeTab, setActiveTab] = useState<ViewTab>('orbital')
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [benchmarks, setBenchmarks] = useState<BenchmarksResponse | null>(null)
  const [presets, setPresets] = useState<Record<string, PresetValues>>(DEFAULT_PRESETS)
  const [selectedPreset, setSelectedPreset] = useState<string>('May 2024 G5 Superstorm Peak')
  const [stormReplays, setStormReplays] = useState<Record<string, StormReplayBundle>>({})
  const [selectedStormKey, setSelectedStormKey] = useState<string>('')
  const [replayTimestamp, setReplayTimestamp] = useState<string | null>(null)
  const [engine, setEngine] = useState<EngineOption>('ensemble')
  const [liveNoaa, setLiveNoaa] = useState(false)
  const [liveStatusText, setLiveStatusText] = useState('Historical preset: May 2024 G5 Superstorm Peak')
  const [telemetry, setTelemetry] = useState<PresetValues>(DEFAULT_PRESETS['May 2024 G5 Superstorm Peak'])
  const [prediction, setPrediction] = useState<PredictResponse | null>(null)
  const [isLoading, setIsLoading] = useState(false)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)
  const [pdfBusy, setPdfBusy] = useState(false)

  const abortRef = useRef<AbortController | null>(null)

  // Initial bootstrap: health + presets (3 historic storms) + benchmarks
  useEffect(() => {
    let active = true
    Promise.all([fetchHealth(), fetchPresets(), fetchBenchmarks()])
      .then(([h, p, b]) => {
        if (!active) return
        setHealth(h)
        setBenchmarks(b)
        if (p.presets && Object.keys(p.presets).length > 0) {
          setPresets(p.presets)
        }
        const replays =
          p.storm_replays && Object.keys(p.storm_replays).length > 0
            ? p.storm_replays
            : p.superstorm_replay
              ? { [p.superstorm_replay.event]: p.superstorm_replay }
              : {}
        setStormReplays(replays)
        const firstKey = Object.keys(replays)[0]
        if (firstKey) setSelectedStormKey(firstKey)
      })
      .catch((err) => {
        if (!active) return
        setErrorMsg(
          `Backend unreachable at http://127.0.0.1:8000 (${err instanceof Error ? err.message : 'Network error'})`,
        )
      })
    return () => {
      active = false
    }
  }, [])

  // Debounced live prediction call to POST /api/predict
  useEffect(() => {
    const timer = window.setTimeout(() => {
      abortRef.current?.abort()
      const controller = new AbortController()
      abortRef.current = controller
      setIsLoading(true)

      postPredict(
        {
          ...telemetry,
          engine,
          source_label: liveStatusText,
          replay_timestamp: replayTimestamp,
        },
        controller.signal,
      )
        .then((res) => {
          setPrediction(res)
          setErrorMsg(null)
        })
        .catch((err) => {
          if (err instanceof DOMException && err.name === 'AbortError') return
          setErrorMsg(err instanceof Error ? err.message : 'Prediction request failed')
        })
        .finally(() => {
          setIsLoading(false)
        })
    }, 150)

    return () => window.clearTimeout(timer)
  }, [telemetry, engine, liveStatusText, replayTimestamp])

  const handleSelectPreset = useCallback(
    (name: string) => {
      setLiveNoaa(false)
      setReplayTimestamp(null)
      setSelectedPreset(name)
      const p = presets[name]
      if (p) {
        setTelemetry(p)
        setLiveStatusText(`Historical preset: ${name}`)
      }
    },
    [presets],
  )

  const handleToggleLiveNoaa = useCallback(async () => {
    if (liveNoaa) {
      setLiveNoaa(false)
      setReplayTimestamp(null)
      setLiveStatusText(`Historical preset: ${selectedPreset}`)
      const p = presets[selectedPreset]
      if (p) setTelemetry(p)
      return
    }

    setLiveNoaa(true)
    setReplayTimestamp(null)
    setLiveStatusText('Connecting to NOAA SWPC RTSW...')
    try {
      const res = await fetchLiveNoaa()
      setTelemetry(res.telemetry)
      setLiveStatusText(res.status)
      if (!res.live) {
        setLiveNoaa(false)
      }
    } catch (err) {
      setLiveNoaa(false)
      setLiveStatusText(`NOAA stream error; retained ${selectedPreset}`)
      setErrorMsg(err instanceof Error ? err.message : 'NOAA fetch failed')
    }
  }, [liveNoaa, selectedPreset, presets])

  const handleTelemetryPatch = useCallback((patch: Partial<PresetValues>) => {
    setLiveNoaa(false)
    setReplayTimestamp(null)
    setTelemetry((prev) => ({ ...prev, ...patch }))
    setLiveStatusText('Manual L1 telemetry override')
  }, [])

  const handleSelectReplayFrame = useCallback((frame: ReplayFrame, stormLabel: string) => {
    setLiveNoaa(false)
    setReplayTimestamp(frame.timestamp)
    setTelemetry({
      velocity: frame.velocity,
      proton_density: frame.proton_density,
      temperature: frame.temperature,
      imf_bx: frame.imf_bx,
      imf_by: frame.imf_by,
      imf_bz: frame.imf_bz,
      current_dst: frame.current_dst,
    })
    setLiveStatusText(`Replay (${stormLabel}): ${frame.timestamp}`)
  }, [])

  const handleDownloadPdf = useCallback(async () => {
    setPdfBusy(true)
    try {
      await downloadMissionPdf({
        ...telemetry,
        engine,
        source_label: liveStatusText,
        replay_timestamp: replayTimestamp,
      })
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'PDF download failed')
    } finally {
      setPdfBusy(false)
    }
  }, [telemetry, engine, liveStatusText, replayTimestamp])

  return (
    <div className="h-screen w-screen flex flex-col bg-[#090C10] text-[#E6EDF3] overflow-hidden">
      {/* 48px Top Command Bar */}
      <TopCommandBar
        drawerOpen={drawerOpen}
        onToggleDrawer={() => setDrawerOpen((o) => !o)}
        liveNoaa={liveNoaa}
        liveStatusText={liveStatusText}
        onToggleLiveNoaa={handleToggleLiveNoaa}
        presetNames={Object.keys(presets)}
        selectedPreset={selectedPreset}
        onSelectPreset={handleSelectPreset}
        engine={engine}
        onSelectEngine={setEngine}
        onDownloadPdf={handleDownloadPdf}
        pdfBusy={pdfBusy}
        sha256Verified={Boolean(health?.sha256_verified ?? prediction?.sha256_verified)}
      />

      {/* View Switcher Bar (5 Operational Tabs) */}
      <nav className="h-9 shrink-0 bg-[#0B0F15] border-b border-[#222936] px-3 flex items-center justify-between gap-4 overflow-x-auto">
        <div className="flex items-center gap-1 shrink-0">
          {VIEW_TABS.map(({ id, label, Icon }) => {
            const active = activeTab === id
            return (
              <button
                key={id}
                type="button"
                onClick={() => setActiveTab(id)}
                className={`h-9 px-3 text-[11px] font-medium flex items-center gap-1.5 border-b-2 transition-colors whitespace-nowrap ${
                  active
                    ? 'border-[#E6EDF3] text-[#E6EDF3] bg-[#11161F]/60'
                    : 'border-transparent text-[#8B949E] hover:text-[#E6EDF3]'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{label}</span>
              </button>
            )
          })}
        </div>

        <div className="hidden xl:flex items-center gap-3 font-mono-tabular text-[10px] text-[#6E7681] shrink-0">
          {health && (
            <span>
              OMNI2: {health.dataset_rows.toLocaleString()} hrs | Mode: Physics-Guided Residual ({health.verified_artifacts_count} SHA-256)
            </span>
          )}
        </div>
      </nav>

      {/* Non-blocking API error banner if backend is offline */}
      {errorMsg && (
        <div className="shrink-0 bg-[#E5534B]/15 border-b border-[#E5534B]/40 px-3 py-1.5 text-[11px] font-mono-tabular text-[#E5534B] flex items-center justify-between">
          <span>{errorMsg}</span>
          <button
            type="button"
            onClick={() => setErrorMsg(null)}
            className="text-[10px] underline hover:text-[#E6EDF3]"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Main Workspace: Collapsible Telemetry Drawer + Active View */}
      <div className="flex-1 min-h-0 flex overflow-hidden">
        <TelemetryDrawer
          open={drawerOpen}
          telemetry={telemetry}
          onChange={handleTelemetryPatch}
          liveStatusText={liveStatusText}
          isLoading={isLoading}
        />

        <main className="flex-1 min-w-0 min-h-0 overflow-hidden">
          {activeTab === 'orbital' && (
            <OrbitalGlobeView prediction={prediction} currentDst={telemetry.current_dst} />
          )}
          {activeTab === 'forecast' && (
            <MultiHorizonView
              prediction={prediction}
              currentDst={telemetry.current_dst}
              stormReplays={stormReplays}
              selectedStormKey={selectedStormKey}
              onSelectStormKey={setSelectedStormKey}
              onSelectReplayFrame={handleSelectReplayFrame}
            />
          )}
          {activeTab === 'infrastructure' && <InfrastructureRiskView prediction={prediction} />}
          {activeTab === 'shap' && <ShapAttributionView prediction={prediction} />}
          {activeTab === 'benchmarks' && <ValidationBenchmarksView benchmarks={benchmarks} />}
        </main>
      </div>
    </div>
  )
}
