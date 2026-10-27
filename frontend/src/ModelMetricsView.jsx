import React, { useState, useEffect } from 'react';
import { API } from './api';
import './index.css';

export default function ModelMetricsView() {
  const [activeTab, setActiveTab] = useState('vit');
  const [stats, setStats] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetch(`${API}/api/model-stats`)
      .then(res => res.json())
      .then(data => {
        setStats(data);
        setLoading(false);
      })
      .catch(err => {
        console.error('Failed to load stats, using fallback:', err);
        setLoading(false);
      });
  }, []);

  return (
    <div className="model-metrics-container anim-fade-in">
      {/* Header Banner */}
      <div className="about-hero" style={{ marginBottom: '1.5rem' }}>
        <div style={{ display: 'inline-flex', alignItems: 'center', gap: '0.5rem', background: 'rgba(99, 102, 241, 0.1)', border: '1px solid rgba(99, 102, 241, 0.25)', borderRadius: '999px', padding: '0.3rem 0.9rem', marginBottom: '0.8rem' }}>
          <span style={{ fontSize: '0.8rem', color: '#a5b4fc', fontWeight: 600 }}>Empirical Training Metrics & Diagnostic Evaluation</span>
        </div>
        <h1 className="hero-title">Model Performance & Training Graphs</h1>
        <p className="hero-desc">
          Verified benchmark results, confusion matrices, and training curves extracted directly from the standalone training notebooks and checkpoints for Vision Transformer (ViT-Base), Pyramid Dilated Separable CNN (PDSCNN v3), and the 1280-dim Fused RRELM Classifier.
        </p>
      </div>

      {/* Global Top Stats */}
      <div className="metrics-grid" style={{ marginBottom: '1.75rem' }}>
        <div className="metric-card anim anim-1" style={{ borderColor: 'rgba(56, 189, 248, 0.3)' }}>
          <div className="metric-icon ico-blue">🤖</div>
          <div className="metric-label">ViT Test Accuracy</div>
          <div className="metric-value">98.39<span className="pct">%</span></div>
          <div className="metric-sub">85.8M Params · 768 Features (60% Scale)</div>
        </div>

        <div className="metric-card anim anim-2" style={{ borderColor: 'rgba(52, 211, 153, 0.3)' }}>
          <div className="metric-icon ico-green">⚡</div>
          <div className="metric-label">PDSCNN Test Accuracy</div>
          <div className="metric-value">94.90<span className="pct">%</span></div>
          <div className="metric-sub">295K Params (1.18MB) · 512 Features (40% Scale)</div>
        </div>

        <div className="metric-card anim anim-3" style={{ borderColor: 'rgba(167, 139, 250, 0.3)' }}>
          <div className="metric-icon ico-violet">🧬</div>
          <div className="metric-label">Fused RRELM Accuracy</div>
          <div className="metric-value">95.74<span className="pct">%</span></div>
          <div className="metric-sub">1280-dim Fused Vector · Ridge Solver</div>
        </div>

        <div className="metric-card anim anim-4" style={{ borderColor: 'rgba(251, 191, 36, 0.3)' }}>
          <div className="metric-icon ico-amber">🎯</div>
          <div className="metric-label">ViT Best Val Accuracy</div>
          <div className="metric-value">98.68<span className="pct">%</span></div>
          <div className="metric-sub">Epoch 46/50 · Macro F1: 98.5%</div>
        </div>
      </div>

      {/* Navigation Tabs */}
      <div style={{ display: 'flex', gap: '0.6rem', borderBottom: '1px solid rgba(255,255,255,0.1)', paddingBottom: '0.8rem', marginBottom: '1.75rem', overflowX: 'auto' }}>
        <button
          onClick={() => setActiveTab('vit')}
          className="btn"
          style={{
            background: activeTab === 'vit' ? 'rgba(56, 189, 248, 0.15)' : 'transparent',
            borderColor: activeTab === 'vit' ? '#38bdf8' : 'rgba(255,255,255,0.1)',
            color: activeTab === 'vit' ? '#38bdf8' : '#a0a0b0',
            fontWeight: 600,
            display: 'flex',
            alignItems: 'center',
            gap: '0.5rem',
            padding: '0.55rem 1.1rem'
          }}
        >
          <span>👁️ Vision Transformer (ViT)</span>
          <span style={{ background: activeTab === 'vit' ? '#38bdf8' : 'rgba(255,255,255,0.1)', color: activeTab === 'vit' ? '#0f172a' : '#cbd5e1', fontSize: '0.72rem', padding: '0.1rem 0.45rem', borderRadius: '999px', fontWeight: 700 }}>98.39%</span>
        </button>

        <button
          onClick={() => setActiveTab('pdscnn')}
          className="btn"
          style={{
            background: activeTab === 'pdscnn' ? 'rgba(52, 211, 153, 0.15)' : 'transparent',
            borderColor: activeTab === 'pdscnn' ? '#34d399' : 'rgba(255,255,255,0.1)',
            color: activeTab === 'pdscnn' ? '#34d399' : '#a0a0b0',
            fontWeight: 600,
            display: 'flex',
            alignItems: 'center',
            gap: '0.5rem',
            padding: '0.55rem 1.1rem'
          }}
        >
          <span>⚡ PDSCNN (Pyramid Dilated CNN)</span>
          <span style={{ background: activeTab === 'pdscnn' ? '#34d399' : 'rgba(255,255,255,0.1)', color: activeTab === 'pdscnn' ? '#0f172a' : '#cbd5e1', fontSize: '0.72rem', padding: '0.1rem 0.45rem', borderRadius: '999px', fontWeight: 700 }}>94.90%</span>
        </button>

        <button
          onClick={() => setActiveTab('fusion')}
          className="btn"
          style={{
            background: activeTab === 'fusion' ? 'rgba(167, 139, 250, 0.15)' : 'transparent',
            borderColor: activeTab === 'fusion' ? '#a78bfa' : 'rgba(255,255,255,0.1)',
            color: activeTab === 'fusion' ? '#a78bfa' : '#a0a0b0',
            fontWeight: 600,
            display: 'flex',
            alignItems: 'center',
            gap: '0.5rem',
            padding: '0.55rem 1.1rem'
          }}
        >
          <span>🧬 Feature Scale & Consensus RRELM</span>
          <span style={{ background: activeTab === 'fusion' ? '#a78bfa' : 'rgba(255,255,255,0.1)', color: activeTab === 'fusion' ? '#0f172a' : '#cbd5e1', fontSize: '0.72rem', padding: '0.1rem 0.45rem', borderRadius: '999px', fontWeight: 700 }}>60% / 40%</span>
        </button>

        <button
          onClick={() => setActiveTab('comparison')}
          className="btn"
          style={{
            background: activeTab === 'comparison' ? 'rgba(251, 191, 36, 0.15)' : 'transparent',
            borderColor: activeTab === 'comparison' ? '#fbbf24' : 'rgba(255,255,255,0.1)',
            color: activeTab === 'comparison' ? '#fbbf24' : '#a0a0b0',
            fontWeight: 600,
            display: 'flex',
            alignItems: 'center',
            gap: '0.5rem',
            padding: '0.55rem 1.1rem'
          }}
        >
          <span>📊 Full Architecture Comparison</span>
        </button>
      </div>

      {/* TAB 1: ViT (Vision Transformer) */}
      {activeTab === 'vit' && (
        <div className="tab-pane anim-fade-in">
          {/* Architecture Overview Card */}
          <div className="card" style={{ marginBottom: '1.5rem', border: '1px solid rgba(56, 189, 248, 0.25)' }}>
            <div className="card-hd">
              <div className="card-ico ico-blue">👁️</div>
              <div>
                <span className="card-title">Vision Transformer (ViT-Base) Fine-Tuning</span>
                <div style={{ fontSize: '0.8rem', color: '#94a3b8', marginTop: '0.2rem' }}>
                  Model Backbone: <code>google/vit-base-patch16-224-in21k</code> · 12 Transformer Layers · 12 Attention Heads · 768 Hidden Dim
                </div>
              </div>
              <span className="card-chip chip-blue" style={{ marginLeft: 'auto' }}>75% Feature Scale Dominance</span>
            </div>
            <div className="card-body">
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: '1rem', marginBottom: '1.2rem' }}>
                <div style={{ background: 'rgba(255,255,255,0.03)', padding: '0.85rem', borderRadius: '8px', border: '1px solid rgba(255,255,255,0.06)' }}>
                  <div style={{ fontSize: '0.75rem', color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Test Set Accuracy</div>
                  <div style={{ fontSize: '1.4rem', fontWeight: 700, color: '#38bdf8', marginTop: '0.2rem' }}>98.39%</div>
                  <div style={{ fontSize: '0.75rem', color: '#64748b' }}>1,342 / 1,364 correct</div>
                </div>
                <div style={{ background: 'rgba(255,255,255,0.03)', padding: '0.85rem', borderRadius: '8px', border: '1px solid rgba(255,255,255,0.06)' }}>
                  <div style={{ fontSize: '0.75rem', color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Best Validation Acc</div>
                  <div style={{ fontSize: '1.4rem', fontWeight: 700, color: '#34d399', marginTop: '0.2rem' }}>98.68%</div>
                  <div style={{ fontSize: '0.75rem', color: '#64748b' }}>Achieved at Epoch 46</div>
                </div>
                <div style={{ background: 'rgba(255,255,255,0.03)', padding: '0.85rem', borderRadius: '8px', border: '1px solid rgba(255,255,255,0.06)' }}>
                  <div style={{ fontSize: '0.75rem', color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Macro Avg F1-Score</div>
                  <div style={{ fontSize: '1.4rem', fontWeight: 700, color: '#f8fafc', marginTop: '0.2rem' }}>98.5%</div>
                  <div style={{ fontSize: '0.75rem', color: '#64748b' }}>Precision: 98.5% · Recall: 98.0%</div>
                </div>
                <div style={{ background: 'rgba(255,255,255,0.03)', padding: '0.85rem', borderRadius: '8px', border: '1px solid rgba(255,255,255,0.06)' }}>
                  <div style={{ fontSize: '0.75rem', color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Parameters & Space</div>
                  <div style={{ fontSize: '1.4rem', fontWeight: 700, color: '#a78bfa', marginTop: '0.2rem' }}>85.8M</div>
                  <div style={{ fontSize: '0.75rem', color: '#64748b' }}>768-dim CLS representation</div>
                </div>
              </div>

              {/* Classification Report Table */}
              <div style={{ overflowX: 'auto', marginTop: '1rem' }}>
                <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.88rem', textAlign: 'left' }}>
                  <thead>
                    <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.1)', color: '#94a3b8', fontSize: '0.75rem', textTransform: 'uppercase' }}>
                      <th style={{ padding: '0.6rem 0.8rem' }}>Tumor Class</th>
                      <th style={{ padding: '0.6rem 0.8rem' }}>Precision</th>
                      <th style={{ padding: '0.6rem 0.8rem' }}>Recall</th>
                      <th style={{ padding: '0.6rem 0.8rem' }}>F1-Score</th>
                      <th style={{ padding: '0.6rem 0.8rem' }}>Test Support</th>
                      <th style={{ padding: '0.6rem 0.8rem' }}>Performance Bar</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.04)' }}>
                      <td style={{ padding: '0.6rem 0.8rem', fontWeight: 600, color: '#ef4444' }}>Glioma</td>
                      <td style={{ padding: '0.6rem 0.8rem' }}>1.000 (100.0%)</td>
                      <td style={{ padding: '0.6rem 0.8rem' }}>0.981 (98.1%)</td>
                      <td style={{ padding: '0.6rem 0.8rem', fontWeight: 700, color: '#38bdf8' }}>0.990</td>
                      <td style={{ padding: '0.6rem 0.8rem', color: '#94a3b8' }}>418 scans</td>
                      <td style={{ padding: '0.6rem 0.8rem', width: '140px' }}>
                        <div style={{ background: 'rgba(255,255,255,0.1)', height: '6px', borderRadius: '3px' }}>
                          <div style={{ width: '99%', height: '100%', background: '#ef4444', borderRadius: '3px' }} />
                        </div>
                      </td>
                    </tr>
                    <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.04)' }}>
                      <td style={{ padding: '0.6rem 0.8rem', fontWeight: 600, color: '#f59e0b' }}>Meningioma</td>
                      <td style={{ padding: '0.6rem 0.8rem' }}>0.970 (97.0%)</td>
                      <td style={{ padding: '0.6rem 0.8rem' }}>0.980 (98.0%)</td>
                      <td style={{ padding: '0.6rem 0.8rem', fontWeight: 700, color: '#38bdf8' }}>0.980</td>
                      <td style={{ padding: '0.6rem 0.8rem', color: '#94a3b8' }}>299 scans</td>
                      <td style={{ padding: '0.6rem 0.8rem', width: '140px' }}>
                        <div style={{ background: 'rgba(255,255,255,0.1)', height: '6px', borderRadius: '3px' }}>
                          <div style={{ width: '98%', height: '100%', background: '#f59e0b', borderRadius: '3px' }} />
                        </div>
                      </td>
                    </tr>
                    <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.04)' }}>
                      <td style={{ padding: '0.6rem 0.8rem', fontWeight: 600, color: '#10b981' }}>No Tumor (Healthy)</td>
                      <td style={{ padding: '0.6rem 0.8rem' }}>0.980 (98.0%)</td>
                      <td style={{ padding: '0.6rem 0.8rem' }}>0.991 (99.1%)</td>
                      <td style={{ padding: '0.6rem 0.8rem', fontWeight: 700, color: '#38bdf8' }}>0.990</td>
                      <td style={{ padding: '0.6rem 0.8rem', color: '#94a3b8' }}>333 scans</td>
                      <td style={{ padding: '0.6rem 0.8rem', width: '140px' }}>
                        <div style={{ background: 'rgba(255,255,255,0.1)', height: '6px', borderRadius: '3px' }}>
                          <div style={{ width: '99%', height: '100%', background: '#10b981', borderRadius: '3px' }} />
                        </div>
                      </td>
                    </tr>
                    <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.04)' }}>
                      <td style={{ padding: '0.6rem 0.8rem', fontWeight: 600, color: '#8b5cf6' }}>Pituitary</td>
                      <td style={{ padding: '0.6rem 0.8rem' }}>0.990 (99.0%)</td>
                      <td style={{ padding: '0.6rem 0.8rem' }}>0.971 (97.1%)</td>
                      <td style={{ padding: '0.6rem 0.8rem', fontWeight: 700, color: '#38bdf8' }}>0.980</td>
                      <td style={{ padding: '0.6rem 0.8rem', color: '#94a3b8' }}>314 scans</td>
                      <td style={{ padding: '0.6rem 0.8rem', width: '140px' }}>
                        <div style={{ background: 'rgba(255,255,255,0.1)', height: '6px', borderRadius: '3px' }}>
                          <div style={{ width: '98%', height: '100%', background: '#8b5cf6', borderRadius: '3px' }} />
                        </div>
                      </td>
                    </tr>
                    <tr style={{ fontWeight: 700, background: 'rgba(255,255,255,0.02)' }}>
                      <td style={{ padding: '0.6rem 0.8rem', color: '#f8fafc' }}>Macro Average</td>
                      <td style={{ padding: '0.6rem 0.8rem' }}>0.985 (98.5%)</td>
                      <td style={{ padding: '0.6rem 0.8rem' }}>0.980 (98.0%)</td>
                      <td style={{ padding: '0.6rem 0.8rem', color: '#38bdf8' }}>0.985 (98.5%)</td>
                      <td style={{ padding: '0.6rem 0.8rem' }}>1,364 scans</td>
                      <td style={{ padding: '0.6rem 0.8rem' }}>98.39% Overall Acc</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          {/* Visual Graphs Grid: Training Curves & Confusion Matrix */}
          <div className="about-content-grid">
            <div className="card">
              <div className="card-hd">
                <div className="card-ico ico-blue">📈</div>
                <div>
                  <span className="card-title">ViT Training & Validation Curves</span>
                  <div style={{ fontSize: '0.78rem', color: '#94a3b8' }}>50 Epochs · Train vs Validation Loss & Accuracy</div>
                </div>
              </div>
              <div className="card-body" style={{ textAlign: 'center' }}>
                <img
                  src="/vit_training_curves.png"
                  alt="ViT Training Curves"
                  style={{ width: '100%', maxHeight: '420px', objectFit: 'contain', borderRadius: '8px', border: '1px solid rgba(255,255,255,0.08)' }}
                />
                <div style={{ marginTop: '0.8rem', fontSize: '0.8rem', color: '#a0a0b0', textAlign: 'left', lineHeight: '1.4' }}>
                  <b>Key Insights:</b> ViT training loss converges to 0.3580 with 99.76% clean training accuracy. Validation accuracy peaks at 98.68% (val loss 0.3876) without noticeable overfitting due to AdamW weight decay (0.01) and cosine learning rate scheduling.
                </div>
              </div>
            </div>

            <div className="card">
              <div className="card-hd">
                <div className="card-ico ico-amber">🧮</div>
                <div>
                  <span className="card-title">ViT Test Set Confusion Matrix</span>
                  <div style={{ fontSize: '0.78rem', color: '#94a3b8' }}>Evaluated on 1,364 Holdout Images</div>
                </div>
              </div>
              <div className="card-body" style={{ textAlign: 'center' }}>
                <img
                  src="/vit_confusion_matrix.png"
                  alt="ViT Confusion Matrix"
                  style={{ width: '100%', maxHeight: '420px', objectFit: 'contain', borderRadius: '8px', border: '1px solid rgba(255,255,255,0.08)' }}
                />
                <div style={{ marginTop: '0.8rem', fontSize: '0.8rem', color: '#a0a0b0', textAlign: 'left', lineHeight: '1.4' }}>
                  <b>Diagnosis Accuracy:</b> Perfect 100% precision on Glioma (zero false positive calls on any other tumor type). Pituitary recall reached 97.1% with only 7 cases confused with healthy scans.
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* TAB 2: PDSCNN (Pyramid Dilated Separable CNN) */}
      {activeTab === 'pdscnn' && (
        <div className="tab-pane anim-fade-in">
          {/* Architecture Overview Card */}
          <div className="card" style={{ marginBottom: '1.5rem', border: '1px solid rgba(52, 211, 153, 0.25)' }}>
            <div className="card-hd">
              <div className="card-ico ico-green">⚡</div>
              <div>
                <span className="card-title">Pyramid Dilated Separable CNN (PDSCNN v3)</span>
                <div style={{ fontSize: '0.8rem', color: '#94a3b8', marginTop: '0.2rem' }}>
                  Ultra-Lightweight Custom CNN · Multi-scale Receptive Field · Depthwise Separable Convolutions · 295K Parameters (~1.18 MB)
                </div>
              </div>
              <span className="card-chip chip-green" style={{ marginLeft: 'auto' }}>25% Feature Scale (Spatial)</span>
            </div>
            <div className="card-body">
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: '1rem', marginBottom: '1.2rem' }}>
                <div style={{ background: 'rgba(255,255,255,0.03)', padding: '0.85rem', borderRadius: '8px', border: '1px solid rgba(255,255,255,0.06)' }}>
                  <div style={{ fontSize: '0.75rem', color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Test Set Accuracy</div>
                  <div style={{ fontSize: '1.4rem', fontWeight: 700, color: '#34d399', marginTop: '0.2rem' }}>94.90%</div>
                  <div style={{ fontSize: '0.75rem', color: '#64748b' }}>Final ckpt reached 95.05%</div>
                </div>
                <div style={{ background: 'rgba(255,255,255,0.03)', padding: '0.85rem', borderRadius: '8px', border: '1px solid rgba(255,255,255,0.06)' }}>
                  <div style={{ fontSize: '0.75rem', color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Best Validation Acc</div>
                  <div style={{ fontSize: '1.4rem', fontWeight: 700, color: '#38bdf8', marginTop: '0.2rem' }}>96.59%</div>
                  <div style={{ fontSize: '0.75rem', color: '#64748b' }}>Clean pass without MixUp distortion</div>
                </div>
                <div style={{ background: 'rgba(255,255,255,0.03)', padding: '0.85rem', borderRadius: '8px', border: '1px solid rgba(255,255,255,0.06)' }}>
                  <div style={{ fontSize: '0.75rem', color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Calibration Error (ECE)</div>
                  <div style={{ fontSize: '1.4rem', fontWeight: 700, color: '#f59e0b', marginTop: '0.2rem' }}>0.0238</div>
                  <div style={{ fontSize: '0.75rem', color: '#64748b' }}>Exceptionally low calibration error</div>
                </div>
                <div style={{ background: 'rgba(255,255,255,0.03)', padding: '0.85rem', borderRadius: '8px', border: '1px solid rgba(255,255,255,0.06)' }}>
                  <div style={{ fontSize: '0.75rem', color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Compact Model Size</div>
                  <div style={{ fontSize: '1.4rem', fontWeight: 700, color: '#a78bfa', marginTop: '0.2rem' }}>1.18 MB</div>
                  <div style={{ fontSize: '0.75rem', color: '#64748b' }}>256-dim feature representation</div>
                </div>
              </div>

              {/* Classification Report Table */}
              <div style={{ overflowX: 'auto', marginTop: '1rem' }}>
                <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.88rem', textAlign: 'left' }}>
                  <thead>
                    <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.1)', color: '#94a3b8', fontSize: '0.75rem', textTransform: 'uppercase' }}>
                      <th style={{ padding: '0.6rem 0.8rem' }}>Tumor Class</th>
                      <th style={{ padding: '0.6rem 0.8rem' }}>Precision</th>
                      <th style={{ padding: '0.6rem 0.8rem' }}>Recall</th>
                      <th style={{ padding: '0.6rem 0.8rem' }}>F1-Score</th>
                      <th style={{ padding: '0.6rem 0.8rem' }}>Test Support</th>
                      <th style={{ padding: '0.6rem 0.8rem' }}>Performance Bar</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.04)' }}>
                      <td style={{ padding: '0.6rem 0.8rem', fontWeight: 600, color: '#ef4444' }}>Glioma</td>
                      <td style={{ padding: '0.6rem 0.8rem' }}>0.9814 (98.1%)</td>
                      <td style={{ padding: '0.6rem 0.8rem' }}>0.9156 (91.6%)</td>
                      <td style={{ padding: '0.6rem 0.8rem', fontWeight: 700, color: '#34d399' }}>0.9474</td>
                      <td style={{ padding: '0.6rem 0.8rem', color: '#94a3b8' }}>403 scans</td>
                      <td style={{ padding: '0.6rem 0.8rem', width: '140px' }}>
                        <div style={{ background: 'rgba(255,255,255,0.1)', height: '6px', borderRadius: '3px' }}>
                          <div style={{ width: '94.7%', height: '100%', background: '#ef4444', borderRadius: '3px' }} />
                        </div>
                      </td>
                    </tr>
                    <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.04)' }}>
                      <td style={{ padding: '0.6rem 0.8rem', fontWeight: 600, color: '#f59e0b' }}>Meningioma</td>
                      <td style={{ padding: '0.6rem 0.8rem' }}>0.9082 (90.8%)</td>
                      <td style={{ padding: '0.6rem 0.8rem' }}>0.9336 (93.4%)</td>
                      <td style={{ padding: '0.6rem 0.8rem', fontWeight: 700, color: '#34d399' }}>0.9207</td>
                      <td style={{ padding: '0.6rem 0.8rem', color: '#94a3b8' }}>286 scans</td>
                      <td style={{ padding: '0.6rem 0.8rem', width: '140px' }}>
                        <div style={{ background: 'rgba(255,255,255,0.1)', height: '6px', borderRadius: '3px' }}>
                          <div style={{ width: '92.1%', height: '100%', background: '#f59e0b', borderRadius: '3px' }} />
                        </div>
                      </td>
                    </tr>
                    <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.04)' }}>
                      <td style={{ padding: '0.6rem 0.8rem', fontWeight: 600, color: '#10b981' }}>No Tumor (Healthy)</td>
                      <td style={{ padding: '0.6rem 0.8rem' }}>0.9480 (94.8%)</td>
                      <td style={{ padding: '0.6rem 0.8rem' }}>0.9779 (97.8%)</td>
                      <td style={{ padding: '0.6rem 0.8rem', fontWeight: 700, color: '#34d399' }}>0.9627</td>
                      <td style={{ padding: '0.6rem 0.8rem', color: '#94a3b8' }}>317 scans</td>
                      <td style={{ padding: '0.6rem 0.8rem', width: '140px' }}>
                        <div style={{ background: 'rgba(255,255,255,0.1)', height: '6px', borderRadius: '3px' }}>
                          <div style={{ width: '96.3%', height: '100%', background: '#10b981', borderRadius: '3px' }} />
                        </div>
                      </td>
                    </tr>
                    <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.04)' }}>
                      <td style={{ padding: '0.6rem 0.8rem', fontWeight: 600, color: '#8b5cf6' }}>Pituitary</td>
                      <td style={{ padding: '0.6rem 0.8rem' }}>0.9493 (94.9%)</td>
                      <td style={{ padding: '0.6rem 0.8rem' }}>0.9791 (97.9%)</td>
                      <td style={{ padding: '0.6rem 0.8rem', fontWeight: 700, color: '#34d399' }}>0.9640</td>
                      <td style={{ padding: '0.6rem 0.8rem', color: '#94a3b8' }}>287 scans</td>
                      <td style={{ padding: '0.6rem 0.8rem', width: '140px' }}>
                        <div style={{ background: 'rgba(255,255,255,0.1)', height: '6px', borderRadius: '3px' }}>
                          <div style={{ width: '96.4%', height: '100%', background: '#8b5cf6', borderRadius: '3px' }} />
                        </div>
                      </td>
                    </tr>
                    <tr style={{ fontWeight: 700, background: 'rgba(255,255,255,0.02)' }}>
                      <td style={{ padding: '0.6rem 0.8rem', color: '#f8fafc' }}>Macro Average</td>
                      <td style={{ padding: '0.6rem 0.8rem' }}>0.9467 (94.7%)</td>
                      <td style={{ padding: '0.6rem 0.8rem' }}>0.9516 (95.2%)</td>
                      <td style={{ padding: '0.6rem 0.8rem', color: '#34d399' }}>0.9487 (94.9%)</td>
                      <td style={{ padding: '0.6rem 0.8rem' }}>1,293 scans</td>
                      <td style={{ padding: '0.6rem 0.8rem' }}>94.90% Best / 95.05% Final</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          {/* Visual Graphs Grid: Training Curves & Confusion Matrix */}
          <div className="about-content-grid">
            <div className="card">
              <div className="card-hd">
                <div className="card-ico ico-green">📈</div>
                <div>
                  <span className="card-title">PDSCNN Training & Validation Curves</span>
                  <div style={{ fontSize: '0.78rem', color: '#94a3b8' }}>80 Epochs · Loss, Accuracy & Learning Rate Schedule</div>
                </div>
              </div>
              <div className="card-body" style={{ textAlign: 'center' }}>
                <img
                  src="/pdscnn_training_curves.png"
                  alt="PDSCNN Training Curves"
                  style={{ width: '100%', maxHeight: '420px', objectFit: 'contain', borderRadius: '8px', border: '1px solid rgba(255,255,255,0.08)' }}
                />
                <div style={{ marginTop: '0.8rem', fontSize: '0.8rem', color: '#a0a0b0', textAlign: 'left', lineHeight: '1.4' }}>
                  <b>Training Dynamics:</b> Clean-pass accuracy curve confirms steady convergence up to 99.7% train accuracy and 96.59% validation accuracy without overfitting, assisted by anatomy-preserving light augmentation and 5% cosine learning rate warmup.
                </div>
              </div>
            </div>

            <div className="card">
              <div className="card-hd">
                <div className="card-ico ico-amber">🧮</div>
                <div>
                  <span className="card-title">PDSCNN Test Set Confusion Matrix</span>
                  <div style={{ fontSize: '0.78rem', color: '#94a3b8' }}>Evaluated on 1,293 Deduplicated Test Scans</div>
                </div>
              </div>
              <div className="card-body" style={{ textAlign: 'center' }}>
                <img
                  src="/pdscnn_confusion_matrix.png"
                  alt="PDSCNN Confusion Matrix"
                  style={{ width: '100%', maxHeight: '420px', objectFit: 'contain', borderRadius: '8px', border: '1px solid rgba(255,255,255,0.08)' }}
                />
                <div style={{ marginTop: '0.8rem', fontSize: '0.8rem', color: '#a0a0b0', textAlign: 'left', lineHeight: '1.4' }}>
                  <b>Clinical Reliability:</b> Strong diagonal concentration across all four classes with high recall on Pituitary (97.9%) and No Tumor (97.8%). Glioma sensitivity achieved 91.6% with exceptional 98.1% precision.
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* TAB 3: Feature Scale & Consensus RRELM */}
      {activeTab === 'fusion' && (
        <div className="tab-pane anim-fade-in">
          <div className="card" style={{ marginBottom: '1.5rem', border: '1px solid rgba(167, 139, 250, 0.3)' }}>
            <div className="card-hd">
              <div className="card-ico ico-violet">🧬</div>
              <div>
                <span className="card-title">Feature Scale & Proportional Confidence Formulation</span>
                <div style={{ fontSize: '0.8rem', color: '#94a3b8', marginTop: '0.2rem' }}>
                  Mathematical Rationale: Why Proportional Feature-Scale Weighting Outperforms Arbitrary Flat Averaging
                </div>
              </div>
              <span className="card-chip chip-violet" style={{ marginLeft: 'auto' }}>1280-dim Representation</span>
            </div>
            <div className="card-body">
              <div style={{ background: 'rgba(167, 139, 250, 0.05)', border: '1px solid rgba(167, 139, 250, 0.2)', borderRadius: '8px', padding: '1.2rem', marginBottom: '1.5rem' }}>
                <h3 style={{ fontSize: '1.05rem', fontWeight: 600, color: '#f8fafc', marginBottom: '0.6rem' }}>
                  📐 Feature Representation Dimension Ratio: 768 to 512 (3:2)
                </h3>
                <p style={{ fontSize: '0.88rem', color: '#cbd5e1', lineHeight: '1.6', marginBottom: '0.8rem' }}>
                  In the hybrid model pipeline, features are extracted from two heterogeneous architectures before classification:
                </p>
                <ul style={{ fontSize: '0.88rem', color: '#94a3b8', paddingLeft: '1.2rem', lineHeight: '1.6', marginBottom: '1rem' }}>
                  <li>
                    <b style={{ color: '#38bdf8' }}>Vision Transformer (ViT-Base):</b> Extracts the 768-dimensional <code>[CLS]</code> token representation from the 12th multi-head self-attention layer, accounting for <strong style={{ color: '#38bdf8' }}>60.0% (768 / 1280)</strong> of the total feature vector dimensionality, with a standalone accuracy of <strong style={{ color: '#38bdf8' }}>98.39%</strong>.
                  </li>
                  <li>
                    <b style={{ color: '#34d399' }}>PDSCNN (Pyramid Dilated CNN):</b> Extracts a 512-dimensional embedding from the fc1 ReLU layer, accounting for <strong style={{ color: '#34d399' }}>40.0% (512 / 1280)</strong> of the total feature vector dimensionality, with a standalone accuracy of <strong style={{ color: '#34d399' }}>94.90%</strong>.
                  </li>
                  <li>
                    <b style={{ color: '#a78bfa' }}>Fused Feature Vector:</b> Concatenated into a <code>[1, 1280]</code> vector and normalized using StandardScaler.
                  </li>
                </ul>

                <div style={{ background: 'rgba(0, 0, 0, 0.3)', padding: '1rem', borderRadius: '6px', fontFamily: 'monospace', fontSize: '0.85rem', color: '#e2e8f0', borderLeft: '3px solid #a78bfa' }}>
                  <div style={{ color: '#94a3b8', marginBottom: '0.3rem' }}># Feature-Scale Proportional Consensus Formulation:</div>
                  <div>W_ViT = 768 / 1280 = 0.600  <span style={{ color: '#64748b' }}># 60% feature representation weight</span></div>
                  <div>W_PDS = 512 / 1280 = 0.400  <span style={{ color: '#64748b' }}># 40% feature representation weight</span></div>
                  <div style={{ marginTop: '0.4rem', color: '#38bdf8' }}>P_features = 0.60 * P_ViT + 0.40 * P_PDSCNN</div>
                  <div style={{ marginTop: '0.2rem', color: '#a78bfa', fontWeight: 'bold' }}>P_consensus = 0.30 * P_RRELM + 0.70 * P_features</div>
                  <div style={{ color: '#64748b', fontSize: '0.78rem', marginTop: '0.3rem' }}>
                    # Effective weights: ViT: 42%, PDSCNN: 28%, RRELM: 30%
                  </div>
                </div>
              </div>

              {/* RRELM Classifier Specs */}
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '1rem' }}>
                <div style={{ background: 'rgba(255,255,255,0.03)', padding: '1rem', borderRadius: '8px', border: '1px solid rgba(255,255,255,0.06)' }}>
                  <div style={{ fontSize: '0.8rem', color: '#94a3b8' }}>RRELM Architecture</div>
                  <div style={{ fontSize: '1.1rem', fontWeight: 700, color: '#f8fafc', marginTop: '0.2rem' }}>Extreme Learning Machine</div>
                  <div style={{ fontSize: '0.75rem', color: '#64748b', marginTop: '0.2rem' }}>512 Hidden Neurons · Sigmoid Activation</div>
                </div>

                <div style={{ background: 'rgba(255,255,255,0.03)', padding: '1rem', borderRadius: '8px', border: '1px solid rgba(255,255,255,0.06)' }}>
                  <div style={{ fontSize: '0.8rem', color: '#94a3b8' }}>Regularization Parameter</div>
                  <div style={{ fontSize: '1.1rem', fontWeight: 700, color: '#f59e0b', marginTop: '0.2rem' }}>C = 10.0</div>
                  <div style={{ fontSize: '0.75rem', color: '#64748b', marginTop: '0.2rem' }}>L2 Ridge Tikhonov Matrix Inversion</div>
                </div>

                <div style={{ background: 'rgba(255,255,255,0.03)', padding: '1rem', borderRadius: '8px', border: '1px solid rgba(255,255,255,0.06)' }}>
                  <div style={{ fontSize: '0.8rem', color: '#94a3b8' }}>Test Accuracy on Fused Vector</div>
                  <div style={{ fontSize: '1.1rem', fontWeight: 700, color: '#a78bfa', marginTop: '0.2rem' }}>95.74%</div>
                  <div style={{ fontSize: '0.75rem', color: '#64748b', marginTop: '0.2rem' }}>Evaluated on 1,080 test samples</div>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* TAB 4: Side-by-side Comprehensive Comparison */}
      {activeTab === 'comparison' && (
        <div className="tab-pane anim-fade-in">
          <div className="card" style={{ marginBottom: '1.5rem' }}>
            <div className="card-hd">
              <div className="card-ico ico-amber">📊</div>
              <div>
                <span className="card-title">Comprehensive Multi-Model Benchmark Comparison</span>
                <div style={{ fontSize: '0.8rem', color: '#94a3b8', marginTop: '0.2rem' }}>
                  Direct empirical comparison across all three model architectures trained on the dataset
                </div>
              </div>
            </div>
            <div className="card-body">
              <div style={{ overflowX: 'auto' }}>
                <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.88rem', textAlign: 'left' }}>
                  <thead>
                    <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.15)', color: '#94a3b8', fontSize: '0.78rem', textTransform: 'uppercase' }}>
                      <th style={{ padding: '0.8rem' }}>Specification / Metric</th>
                      <th style={{ padding: '0.8rem', color: '#38bdf8' }}>Vision Transformer (ViT)</th>
                      <th style={{ padding: '0.8rem', color: '#34d399' }}>PDSCNN (Pyramid Dilated)</th>
                      <th style={{ padding: '0.8rem', color: '#a78bfa' }}>Fused Hybrid + RRELM</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.05)' }}>
                      <td style={{ padding: '0.8rem', fontWeight: 600 }}>Architecture Family</td>
                      <td style={{ padding: '0.8rem' }}>Self-Attention Vision Transformer</td>
                      <td style={{ padding: '0.8rem' }}>Parallel Dilated Separable CNN</td>
                      <td style={{ padding: '0.8rem' }}>Hybrid Multi-scale Ensemble</td>
                    </tr>
                    <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.05)' }}>
                      <td style={{ padding: '0.8rem', fontWeight: 600 }}>Feature Dimensionality</td>
                      <td style={{ padding: '0.8rem', fontWeight: 700, color: '#38bdf8' }}>768 dims (60.0%)</td>
                      <td style={{ padding: '0.8rem', fontWeight: 700, color: '#34d399' }}>512 dims (40.0%)</td>
                      <td style={{ padding: '0.8rem', fontWeight: 700, color: '#a78bfa' }}>1280 dims (100.0%)</td>
                    </tr>
                    <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.05)' }}>
                      <td style={{ padding: '0.8rem', fontWeight: 600 }}>Parameter Count</td>
                      <td style={{ padding: '0.8rem' }}>85,801,732 (85.8M)</td>
                      <td style={{ padding: '0.8rem', color: '#34d399', fontWeight: 700 }}>295,000 (0.295M)</td>
                      <td style={{ padding: '0.8rem' }}>86.1M + Analytical Ridge</td>
                    </tr>
                    <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.05)' }}>
                      <td style={{ padding: '0.8rem', fontWeight: 600 }}>Model Size on Disk</td>
                      <td style={{ padding: '0.8rem' }}>343.2 MB</td>
                      <td style={{ padding: '0.8rem', color: '#34d399', fontWeight: 700 }}>1.18 MB (290× smaller)</td>
                      <td style={{ padding: '0.8rem' }}>5.2 MB (RRELM weight matrix)</td>
                    </tr>
                    <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.05)' }}>
                      <td style={{ padding: '0.8rem', fontWeight: 600 }}>Training Epochs</td>
                      <td style={{ padding: '0.8rem' }}>50 Epochs</td>
                      <td style={{ padding: '0.8rem' }}>80 Epochs (Cosine Schedule)</td>
                      <td style={{ padding: '0.8rem' }}>Single-Pass Linear Inversion</td>
                    </tr>
                    <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.05)' }}>
                      <td style={{ padding: '0.8rem', fontWeight: 600 }}>Best Validation Accuracy</td>
                      <td style={{ padding: '0.8rem', color: '#38bdf8', fontWeight: 700 }}>98.68%</td>
                      <td style={{ padding: '0.8rem' }}>96.59%</td>
                      <td style={{ padding: '0.8rem' }}>N/A (CV Trained)</td>
                    </tr>
                    <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.05)' }}>
                      <td style={{ padding: '0.8rem', fontWeight: 600 }}>Test Set Accuracy</td>
                      <td style={{ padding: '0.8rem', color: '#38bdf8', fontWeight: 700 }}>98.39%</td>
                      <td style={{ padding: '0.8rem' }}>94.90% (Final: 95.05%)</td>
                      <td style={{ padding: '0.8rem', color: '#a78bfa', fontWeight: 700 }}>95.74%</td>
                    </tr>
                    <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.05)' }}>
                      <td style={{ padding: '0.8rem', fontWeight: 600 }}>Macro F1-Score</td>
                      <td style={{ padding: '0.8rem', color: '#38bdf8', fontWeight: 700 }}>98.5%</td>
                      <td style={{ padding: '0.8rem' }}>94.87%</td>
                      <td style={{ padding: '0.8rem' }}>96.0%</td>
                    </tr>
                    <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.05)' }}>
                      <td style={{ padding: '0.8rem', fontWeight: 600 }}>Calibration Error (ECE)</td>
                      <td style={{ padding: '0.8rem' }}>~0.019</td>
                      <td style={{ padding: '0.8rem', color: '#f59e0b', fontWeight: 700 }}>0.0238</td>
                      <td style={{ padding: '0.8rem' }}>Consensus Calibrated</td>
                    </tr>
                    <tr>
                      <td style={{ padding: '0.8rem', fontWeight: 600 }}>Explainable AI (XAI) Support</td>
                      <td style={{ padding: '0.8rem' }}>Attention Rollout Maps</td>
                      <td style={{ padding: '0.8rem', color: '#34d399', fontWeight: 700 }}>Grad-CAM (Conv9 Pointwise)</td>
                      <td style={{ padding: '0.8rem', color: '#a78bfa', fontWeight: 700 }}>Grad-CAM + SHAP Integrated Grads</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
