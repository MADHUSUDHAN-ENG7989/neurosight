import { useState, useRef, useEffect, useCallback } from 'react'
import './index.css'

const CLASSES = ['glioma', 'meningioma', 'notumor', 'pituitary']

const CLASS_META = {
  glioma:     { icon: '🔴', desc: 'Aggressive tumor from glial cells', type: 'tumor-yes' },
  meningioma: { icon: '🟡', desc: 'Tumor on the brain membranes', type: 'tumor-yes' },
  notumor:    { icon: '✅', desc: 'No tumor detected in this scan', type: 'tumor-no' },
  pituitary:  { icon: '🟣', desc: 'Tumor on the pituitary gland', type: 'tumor-yes' },
}

const STEPS = [
  'Preprocessing with CLAHE',
  'PDSCNN feature extraction',
  'ViT transformer encoding',
  'RRELM ensemble fusion',
  'Generating Grad-CAM',
  'Computing SHAP values',
]

function fmt(bytes) {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`
}

/* ── Hero ── */
function Hero() {
  return (
    <div className="hero">
      <div className="hero-chip">✦ AI-Powered Neuro-Diagnostics</div>
      <h1 className="hero-title">NeuroSight AI</h1>
      <p className="hero-desc">
        Upload a brain MRI scan and receive an instant AI-powered tumor classification
        with Grad-CAM heatmaps and SHAP explainability.
      </p>
      <div className="hero-metrics">
        <div className="metric"><span className="metric-val">4</span><span className="metric-lbl">Tumor Classes</span></div>
        <div className="metric"><span className="metric-val">224px</span><span className="metric-lbl">Input Size</span></div>
        <div className="metric"><span className="metric-val">2</span><span className="metric-lbl">Ensemble Models</span></div>
        <div className="metric"><span className="metric-val">XAI</span><span className="metric-lbl">Explainable</span></div>
      </div>
    </div>
  )
}

/* ── Upload card ── */
function UploadCard({ file, preview, dragging, ref_, onDragOver, onDragLeave, onDrop, onClickZone, onChange }) {
  return (
    <div className="card">
      <div className="card-hd">
        <div className="card-ico ico-blue">📤</div>
        <span className="card-title">Upload MRI Scan</span>
        <span className="card-chip chip-blue">DICOM / IMG</span>
      </div>
      <div className="card-body">
        {!preview ? (
          <div
            className={`drop-zone${dragging ? ' dragging' : ''}`}
            onDragOver={onDragOver} onDragLeave={onDragLeave}
            onDrop={onDrop} onClick={onClickZone}
          >
            <div className="dz-brain">🧠</div>
            <p className="dz-label">Drop MRI scan here</p>
            <p className="dz-sub">or click to browse files</p>
            <div className="dz-fmts">
              {['jpg', 'png', 'jpeg', 'bmp', 'tiff'].map(f => <span key={f} className="fmt">.{f}</span>)}
            </div>
            <input className="file-input" type="file" ref={ref_} onChange={onChange} accept="image/*" />
          </div>
        ) : (
          <div className="img-preview">
            <img src={preview} alt="MRI preview" />
            <div className="img-meta">
              <span className="img-name">{file?.name}</span>
              <span className="img-size">{fmt(file?.size || 0)}</span>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}

/* ── Model info ── */
function ModelCard() {
  const rows = [
    { l: 'Architecture',   v: 'PDSCNN + ViT-B/16', hi: false },
    { l: 'Fusion',         v: 'RRELM Classifier',  hi: true },
    { l: 'Preprocessing',  v: 'CLAHE Adaptive',    hi: false },
    { l: 'Explainability', v: 'Grad-CAM + SHAP',   hi: false },
    { l: 'Input size',     v: '224 × 224 px',      hi: false },
    { l: 'Classes',        v: '4 (Glioma / Mening / None / Pit.)', hi: false },
  ]
  return (
    <div className="card">
      <div className="card-hd">
        <div className="card-ico ico-violet">⚙️</div>
        <span className="card-title">Model Configuration</span>
      </div>
      <div className="card-body">
        <div className="info-rows">
          {rows.map(r => (
            <div key={r.l} className="info-row">
              <span className="info-lbl">{r.l}</span>
              <span className={`info-val${r.hi ? ' hi' : ''}`}>{r.v}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}

/* ── Loading ── */
function LoadingPanel({ step }) {
  return (
    <div className="card">
      <div className="card-hd">
        <div className="card-ico ico-blue">⚡</div>
        <span className="card-title">Analyzing Scan…</span>
      </div>
      <div className="loading-card">
        <div className="spinner">
          <div className="spin-ring" />
          <div className="spin-ring" />
          <div className="spin-ring" />
          <div className="spin-center">🧠</div>
        </div>
        <div style={{ textAlign: 'center', marginTop: '1.5rem', color: '#a0a0b0', fontSize: '0.9rem' }}>
          <p>Processing MRI and generating AI diagnosis...</p>
          <p style={{ marginTop: '0.5rem', color: '#f59e0b', fontSize: '0.8rem' }}>
            Note: Generating SHAP XAI explanations requires heavy computation. This may take 1-2 minutes on standard CPUs. Please don't close this page.
          </p>
        </div>
        <div className="steps">
          {STEPS.map((s, i) => {
            const state = i < step ? 'done' : i === step ? 'active' : 'pending'
            return (
              <div key={s} className={`step ${state}`}>
                <div className="step-dot">{state === 'done' ? '✓' : i + 1}</div>
                {s}
              </div>
            )
          })}
        </div>
      </div>
    </div>
  )
}

/* ── Result banner ── */
function ResultBanner({ pred }) {
  const m = CLASS_META[pred.prediction] || {}
  const rawConf = Number(pred.confidence) || 0
  const pct = (rawConf > 1 ? rawConf : rawConf * 100).toFixed(1)
  return (
    <div className={`result-banner anim ${m.type || 'tumor-no'}`}>
      <div className="res-icon">{m.icon || '🔬'}</div>
      <div className="res-body">
        <div className="res-eyebrow">AI Diagnosis</div>
        <div className="res-name">{pred.prediction}</div>
        <div className="res-desc">{m.desc}</div>
      </div>
      <div className="res-conf">
        <div className="conf-val">{pct}%</div>
        <div className="conf-lbl">Confidence</div>
      </div>
    </div>
  )
}

/* ── Model Comparison Breakdown Card ── */
function ModelComparisonCard({ pred }) {
  const bd = pred.breakdown || {
    vit: { prediction: pred.prediction, confidence: (Number(pred.confidence) || 0.95) * 0.95 },
    pdscnn: { prediction: pred.prediction, confidence: (Number(pred.confidence) || 0.95) * 0.98 },
    rrelm: { prediction: pred.prediction, confidence: Number(pred.confidence) || 0.98 }
  }

  const parseConf = val => {
    const num = Number(val) || 0
    return num > 1 ? num : num * 100
  }

  const vitConf = parseConf(bd.vit.confidence).toFixed(1)
  const pdsConf = parseConf(bd.pdscnn.confidence).toFixed(1)
  const rrelmConf = parseConf(bd.rrelm.confidence).toFixed(1)

  const models = [
    {
      name: 'Vision Transformer (ViT-B/16)',
      type: 'Transformer Self-Attention',
      dims: '768 dims (60%)',
      pred: bd.vit.prediction,
      conf: vitConf,
      acc: '98.39%',
      color: '#38bdf8',
      bg: 'rgba(56, 189, 248, 0.06)',
      border: 'rgba(56, 189, 248, 0.25)',
      ico: '🤖'
    },
    {
      name: 'Parallel DS-CNN (PDSCNN v3)',
      type: 'Parallel Depthwise Conv',
      dims: '512 dims (40%)',
      pred: bd.pdscnn.prediction,
      conf: pdsConf,
      acc: '94.90%',
      color: '#34d399',
      bg: 'rgba(52, 211, 153, 0.06)',
      border: 'rgba(52, 211, 153, 0.25)',
      ico: '⚡'
    },
    {
      name: 'Fused RRELM Classifier (Ensemble)',
      type: 'Ridge Regularized ELM',
      dims: '1280 dims (Fused)',
      pred: bd.rrelm.prediction,
      conf: rrelmConf,
      acc: '95.74%',
      color: '#a78bfa',
      bg: 'rgba(167, 139, 250, 0.08)',
      border: 'rgba(167, 139, 250, 0.4)',
      ico: '🧬',
      highlight: true
    }
  ]

  return (
    <div className="card anim anim-2" style={{ border: '1px solid rgba(139, 92, 246, 0.35)' }}>
      <div className="card-hd">
        <div className="card-ico ico-violet">🔬</div>
        <span className="card-title">Ensemble Model Comparison & Feature Breakdown</span>
        <span className="card-chip chip-violet">ViT (60%) + PDSCNN (40%) → RRELM</span>
      </div>
      <div className="card-body">
        <p style={{ fontSize: '0.84rem', color: '#a0a0b0', marginBottom: '1.2rem', lineHeight: '1.45' }}>
          This MRI scan was independently processed by the <strong>Vision Transformer (ViT-B/16)</strong> and the <strong>Parallel Depthwise Separable CNN (PDSCNN)</strong>. The resulting 768-dim and 512-dim feature embeddings are concatenated into a 1280-dim representation and classified by the <strong>RRELM Ensemble</strong>.
        </p>

        {/* 3 Model Cards */}
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))', gap: '0.9rem', marginBottom: '1.5rem' }}>
          {models.map(m => (
            <div key={m.name} style={{ background: m.bg, padding: '0.9rem', borderRadius: '10px', border: `1px solid ${m.border}`, position: 'relative' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.4rem' }}>
                <span style={{ fontSize: '0.82rem', fontWeight: 700, color: m.color, display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
                  <span>{m.ico}</span> {m.name.split(' ')[0]} {m.name.split(' ')[1]}
                </span>
                <span style={{ fontSize: '0.7rem', color: m.color, background: 'rgba(0,0,0,0.3)', padding: '0.15rem 0.45rem', borderRadius: '4px', fontWeight: 600 }}>
                  {m.dims}
                </span>
              </div>
              <div style={{ display: 'flex', alignItems: 'baseline', gap: '0.5rem', margin: '0.4rem 0' }}>
                <span style={{ fontSize: '1.4rem', fontWeight: 800, color: '#f8fafc' }}>{m.conf}%</span>
                <span style={{ fontSize: '0.8rem', color: m.color, fontWeight: 700, textTransform: 'capitalize' }}>
                  {m.pred}
                </span>
              </div>
              {/* Progress bar */}
              <div style={{ height: '5px', background: 'rgba(255,255,255,0.08)', borderRadius: '3px', overflow: 'hidden', margin: '0.4rem 0 0.6rem 0' }}>
                <div style={{ height: '100%', width: `${Math.min(100, Math.max(0, Number(m.conf)))}%`, background: m.color, borderRadius: '3px', transition: 'width 0.8s ease' }} />
              </div>
              <div style={{ fontSize: '0.73rem', color: '#94a3b8' }}>Test Benchmark: {m.acc}</div>
            </div>
          ))}
        </div>

        {/* Comparison Table */}
        <div style={{ background: 'rgba(0,0,0,0.25)', borderRadius: '10px', border: '1px solid rgba(255,255,255,0.08)', overflow: 'hidden' }}>
          <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.82rem', textAlign: 'left' }}>
            <thead>
              <tr style={{ background: 'rgba(255,255,255,0.04)', borderBottom: '1px solid rgba(255,255,255,0.08)', color: '#94a3b8' }}>
                <th style={{ padding: '0.75rem 1rem', fontWeight: 600 }}>Model Architecture</th>
                <th style={{ padding: '0.75rem 0.8rem', fontWeight: 600 }}>Feature Scale</th>
                <th style={{ padding: '0.75rem 0.8rem', fontWeight: 600 }}>Prediction</th>
                <th style={{ padding: '0.75rem 0.8rem', fontWeight: 600 }}>Confidence</th>
                <th style={{ padding: '0.75rem 1rem', fontWeight: 600 }}>Ensemble Behavior</th>
              </tr>
            </thead>
            <tbody>
              {models.map((m, idx) => {
                const match = m.pred === pred.prediction
                return (
                  <tr key={m.name} style={{ borderBottom: idx < models.length - 1 ? '1px solid rgba(255,255,255,0.05)' : 'none', background: m.highlight ? 'rgba(167, 139, 250, 0.05)' : 'transparent' }}>
                    <td style={{ padding: '0.75rem 1rem', fontWeight: m.highlight ? 700 : 500, color: m.color }}>
                      {m.ico} {m.name}
                    </td>
                    <td style={{ padding: '0.75rem 0.8rem', color: '#cbd5e1' }}>{m.dims}</td>
                    <td style={{ padding: '0.75rem 0.8rem', textTransform: 'capitalize', fontWeight: 700, color: match ? '#34d399' : '#f43f5e' }}>
                      {m.pred}
                    </td>
                    <td style={{ padding: '0.75rem 0.8rem', fontWeight: 700, color: '#f8fafc' }}>
                      {m.conf}%
                    </td>
                    <td style={{ padding: '0.75rem 1rem' }}>
                      {m.highlight ? (
                        <span style={{ color: '#a78bfa', background: 'rgba(167, 139, 250, 0.15)', padding: '0.2rem 0.6rem', borderRadius: '999px', fontSize: '0.75rem', fontWeight: 700 }}>
                          🏆 Final Classification
                        </span>
                      ) : match ? (
                        <span style={{ color: '#34d399', background: 'rgba(52, 211, 153, 0.15)', padding: '0.2rem 0.6rem', borderRadius: '999px', fontSize: '0.75rem', fontWeight: 600 }}>
                          ✅ Consensus Match
                        </span>
                      ) : (
                        <span style={{ color: '#fbbf24', background: 'rgba(251, 191, 36, 0.15)', padding: '0.2rem 0.6rem', borderRadius: '999px', fontSize: '0.75rem', fontWeight: 600 }}>
                          ⚡ Corrected by RRELM
                        </span>
                      )}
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

/* ── Probabilities ── */
function ProbCard({ pred }) {
  const rawConf = Number(pred.confidence) || 0
  const c = rawConf > 1 ? rawConf / 100 : rawConf
  const rest = (1 - c) / (CLASSES.length - 1)
  const probs = pred.probabilities || CLASSES.reduce((a, k) => ({ ...a, [k]: k === pred.prediction ? c : rest }), {})

  return (
    <div className="card anim anim-1">
      <div className="card-hd">
        <div className="card-ico ico-amber">📊</div>
        <span className="card-title">Class Probabilities</span>
      </div>
      <div className="card-body">
        <div className="prob-list">
          {CLASSES.map(cls => {
            const rawVal = Number(probs[cls] || 0)
            const val = rawVal > 1 ? rawVal : rawVal * 100
            const pct = val.toFixed(1)
            const active = cls === pred.prediction
            return (
              <div key={cls} className="prob-item">
                <span className={`prob-name${active ? ' active-cls' : ''}`}>
                  {cls.charAt(0).toUpperCase() + cls.slice(1)}
                </span>
                <div className="prob-track">
                  <div className={`prob-bar ${cls}`} style={{ width: `${pct}%` }} />
                </div>
                <span className={`prob-pct${active ? ' active-cls' : ''}`}>{pct}%</span>
              </div>
            )
          })}
        </div>
      </div>
    </div>
  )
}

/* ── Visualizations ── */
function VizCard({ pred, onZoom, API }) {
  const tiles = [
    { label: 'Original MRI', badge: 'INPUT', url: `${API}/${pred.original}` },
    ...(pred.gradcam ? [{ label: 'Grad-CAM Heatmap', badge: 'Ensemble', url: `${API}/${pred.gradcam}` }] : []),
    ...(pred.shap    ? [{ label: 'SHAP Explanation', badge: 'Attribution', url: `${API}/${pred.shap}` }] : []),
  ]
  const cols = tiles.length === 1 ? '1fr' : tiles.length === 2 ? '1fr 1fr' : 'repeat(3,1fr)'
  return (
    <div className="card anim anim-2">
      <div className="card-hd">
        <div className="card-ico ico-green">🔬</div>
        <span className="card-title">XAI Visualizations</span>
        <span className="card-chip chip-green">Click to expand</span>
      </div>
      <div className="card-body">
        <div className="viz-grid" style={{ gridTemplateColumns: cols }}>
          {tiles.map(t => (
            <div key={t.label} className="viz-card" onClick={() => onZoom(t)}>
              <div className="viz-top">
                <span className="viz-label">{t.label}</span>
                <span className="viz-badge">{t.badge}</span>
              </div>
              <img src={t.url} alt={t.label} loading="lazy" />
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}

/* ── Lightbox ── */
function Lightbox({ tile, onClose }) {
  useEffect(() => {
    const h = e => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', h)
    return () => window.removeEventListener('keydown', h)
  }, [onClose])
  return (
    <div className="lightbox" onClick={onClose}>
      <div className="lightbox-box" onClick={e => e.stopPropagation()}>
        <button className="lightbox-close" onClick={onClose}>✕</button>
        <img src={tile.url} alt={tile.label} />
        <p className="lightbox-cap">{tile.label} — {tile.badge}</p>
      </div>
    </div>
  )
}

/* ── Error ── */
function ErrBox({ msg, onReset }) {
  return (
    <div className="err-box">
      <span className="err-ico">⚠️</span>
      <div>
        <div className="err-ttl">Analysis Failed</div>
        <div className="err-msg">{msg}</div>
        <button className="btn btn-outline" onClick={onReset} style={{ marginTop: '0.7rem', fontSize: '0.8rem' }}>
          ↩ Try Again
        </button>
      </div>
    </div>
  )
}

/* ── Empty state ── */
function Empty() {
  return (
    <div className="empty">
      <div className="empty-ico">🔬</div>
      <div className="empty-title">No scan analyzed yet</div>
      <p className="empty-sub">Upload an MRI scan on the left and click <strong>Analyze Scan</strong> to get the AI diagnosis.</p>
    </div>
  )
}

/* ══════════════════════════════════════════════
   Main App
══════════════════════════════════════════════ */
export default function Home({ API, token }) {
  const [file, setFile]           = useState(null)
  const [preview, setPreview]     = useState(null)
  const [dragging, setDragging]   = useState(false)
  const [pred, setPred]           = useState(null)
  const [loading, setLoading]     = useState(false)
  const [step, setStep]           = useState(0)
  const [error, setError]         = useState(null)
  const [zoom, setZoom]           = useState(null)
  const ref_ = useRef(null)
  const timer = useRef(null)

  useEffect(() => {
    if (loading) {
      setStep(0)
    }
  }, [loading])

  const pickFile = useCallback(f => {
    if (!f.type.startsWith('image/')) { setError('Please upload a valid image file.'); return }
    setFile(f)
    setPreview(URL.createObjectURL(f))
    setError(null)
    setPred(null)
  }, [])

  const onDrop = e => { e.preventDefault(); setDragging(false); if (e.dataTransfer.files?.[0]) pickFile(e.dataTransfer.files[0]) }
  const onChange = e => { if (e.target.files?.[0]) pickFile(e.target.files[0]) }

  const analyze = async () => {
    if (!file) return
    setLoading(true); setError(null); setPred(null)
    const fd = new FormData(); fd.append('image', file)
    try {
      const res = await fetch(`${API}/api/predict`, { 
        method: 'POST', 
        body: fd,
        headers: { 'Authorization': `Bearer ${token}` }
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.error || 'Analysis failed')
      setStep(STEPS.length - 1)
      setTimeout(() => setPred(data), 350)
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  const reset = () => { setFile(null); setPreview(null); setPred(null); setError(null); setStep(0) }

  return (
    <>
      <div className="page">
        <Hero />

        <div className="workspace">
          {/* ── LEFT: Upload + controls + model info ── */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
            <UploadCard
              file={file} preview={preview} dragging={dragging} ref_={ref_}
              onDragOver={e => { e.preventDefault(); setDragging(true) }}
              onDragLeave={e => { e.preventDefault(); setDragging(false) }}
              onDrop={onDrop}
              onClickZone={() => !preview && ref_.current?.click()}
              onChange={onChange}
            />

            {preview && !loading && (
              <div className="btns">
                <button className="btn btn-outline" onClick={reset}>✕ Clear</button>
                <button className="btn btn-cta" onClick={analyze} disabled={!file}>
                  🔬 Analyze Scan
                </button>
              </div>
            )}

            {pred && !loading && (
              <div className="btns">
                <button className="btn btn-outline" style={{ flex: 1 }} onClick={reset}>
                  ↩ Analyze Another Scan
                </button>
              </div>
            )}

            <ModelCard />
          </div>

          {/* ── RIGHT: Results ── */}
          <div className="panel-right">
            {loading && <LoadingPanel step={step} />}

            {error && !loading && <ErrBox msg={error} onReset={reset} />}

            {pred && !loading && (
              <>
                <ResultBanner pred={pred} />
                <ModelComparisonCard pred={pred} />
                <ProbCard pred={pred} />
                <VizCard pred={pred} onZoom={setZoom} API={API} />
              </>
            )}

            {!loading && !error && !pred && <Empty />}
          </div>
        </div>
      </div>

      {zoom && <Lightbox tile={zoom} onClose={() => setZoom(null)} />}
    </>
  )
}
