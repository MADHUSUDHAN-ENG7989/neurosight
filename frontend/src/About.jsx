import React from 'react';
import ModelMetricsView from './ModelMetricsView';
import './index.css';

export default function About() {
  return (
    <div className="page about-page anim-fade-in" style={{ maxWidth: '1280px', margin: '0 auto', padding: '2rem 1.5rem' }}>
      <ModelMetricsView />
    </div>
  );
}
