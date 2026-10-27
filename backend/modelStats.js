const fs = require('fs');
const path = require('path');

let cachedStats = null;

function parseCsv(filePath) {
  if (!fs.existsSync(filePath)) return [];
  const text = fs.readFileSync(filePath, 'utf8').trim();
  const lines = text.split('\n').map(l => l.trim()).filter(Boolean);
  if (lines.length < 2) return [];
  const headers = lines[0].split(',').map(h => h.trim());
  return lines.slice(1).map(line => {
    const vals = line.split(',');
    const obj = {};
    headers.forEach((h, i) => {
      const num = parseFloat(vals[i]);
      obj[h] = Number.isFinite(num) ? num : vals[i];
    });
    return obj;
  });
}

function getModelStats() {
  if (cachedStats) return cachedStats;

  const projectRoot = path.resolve(__dirname, '..');
  const vitCsvPath = path.join(projectRoot, 'model', 'vit_finetuned', 'vit_history.csv');
  const pdsCsvPath = path.join(projectRoot, 'model', 'pdscnn_standalone_v3', 'training_history.csv');

  const vitHistory = parseCsv(vitCsvPath);
  const pdsHistory = parseCsv(pdsCsvPath);

  cachedStats = {
    overview: {
      title: "NeuroSight AI Hybrid Ensemble Architecture",
      fusedAccuracy: 95.74,
      vitAccuracy: 98.39,
      pdsAccuracy: 94.90,
      totalClasses: 4,
      classes: ["Glioma", "Meningioma", "No Tumor", "Pituitary"],
      featureScaleBreakdown: {
        totalDimensions: 1280,
        vitDimensions: 768,
        vitRatioPct: 60.0,
        pdsDimensions: 512,
        pdsRatioPct: 40.0,
        rationale: "ViT generates a 768-dimensional CLS representation (60% feature space) with 98.39% standalone test accuracy, while PDSCNN generates a 512-dimensional spatial embedding from its fc1 ReLU layer (40% feature space). The fused 1280-dim vector is normalized with StandardScaler and classified by the RRELM. Confidence is calibrated using this exact feature-scale proportion combined with the RRELM consensus."
      }
    },
    vit: {
      name: "Vision Transformer (ViT-Base)",
      arch: "google/vit-base-patch16-224-in21k",
      type: "Transformer / Self-Attention",
      parameters: 85801732,
      paramDisplay: "85.8M",
      featureDim: 768,
      featureScalePct: 60.0,
      epochsTrained: 50,
      batchSize: 64,
      testAccuracy: 98.39,
      bestValAccuracy: 98.68,
      macroPrecision: 98.5,
      macroRecall: 98.0,
      macroF1: 98.5,
      testSamples: 1364,
      trainSamples: 6363,
      valSamples: 1364,
      trainingCurvesImg: "/vit_training_curves.png",
      confusionMatrixImg: "/vit_confusion_matrix.png",
      classReport: [
        { name: "Glioma", precision: 1.00, recall: 0.98, f1: 0.99, support: 418 },
        { name: "Meningioma", precision: 0.97, recall: 0.98, f1: 0.98, support: 299 },
        { name: "No Tumor", precision: 0.98, recall: 0.99, f1: 0.99, support: 333 },
        { name: "Pituitary", precision: 0.99, recall: 0.97, f1: 0.98, support: 314 }
      ],
      confusionMatrix: {
        labels: ["Glioma", "Meningioma", "No Tumor", "Pituitary"],
        matrix: [
          [410, 6, 1, 1],
          [0, 293, 4, 2],
          [0, 2, 330, 1],
          [0, 2, 7, 305]
        ]
      },
      history: vitHistory
    },
    pdscnn: {
      name: "Pyramid Dilated Separable CNN (PDSCNN v3)",
      arch: "PDSCNN (Pyramid Dilated Separable Depthwise Convolutions)",
      type: "Convolutional Neural Network (CNN)",
      parameters: 295000,
      paramDisplay: "295K (1.18 MB)",
      featureDim: 512,
      featureScalePct: 40.0,
      epochsTrained: 80,
      batchSize: 32,
      testAccuracy: 94.90,
      finalTestAccuracy: 95.05,
      bestValAccuracy: 96.59,
      macroPrecision: 94.67,
      macroRecall: 95.16,
      macroF1: 94.87,
      ece: 0.0238,
      testSamples: 1293,
      trainSamples: 6030,
      valSamples: 1292,
      trainingCurvesImg: "/pdscnn_training_curves.png",
      confusionMatrixImg: "/pdscnn_confusion_matrix.png",
      classReport: [
        { name: "Glioma", precision: 0.9814, recall: 0.9156, f1: 0.9474, support: 403 },
        { name: "Meningioma", precision: 0.9082, recall: 0.9336, f1: 0.9207, support: 286 },
        { name: "No Tumor", precision: 0.9480, recall: 0.9779, f1: 0.9627, support: 317 },
        { name: "Pituitary", precision: 0.9493, recall: 0.9791, f1: 0.9640, support: 287 }
      ],
      confusionMatrix: {
        labels: ["Glioma", "Meningioma", "No Tumor", "Pituitary"],
        matrix: [
          [369, 21, 6, 7],
          [6, 267, 7, 6],
          [0, 5, 310, 2],
          [1, 1, 4, 281]
        ]
      },
      history: pdsHistory
    },
    rrelm: {
      name: "Fused RRELM Classifier",
      arch: "Robust Regularized Extreme Learning Machine",
      type: "Analytical Ridge Regression on Random Hidden Layer",
      hiddenUnits: 512,
      activation: "Sigmoid",
      regularizationC: 10.0,
      inputFeatures: 1280,
      testAccuracy: 95.74,
      macroPrecision: 96.0,
      macroRecall: 96.0,
      macroF1: 96.0,
      testSamples: 1080,
      classReport: [
        { name: "Glioma", precision: 0.98, recall: 0.91, f1: 0.94, support: 270 },
        { name: "Meningioma", precision: 0.92, recall: 0.96, f1: 0.94, support: 270 },
        { name: "No Tumor", precision: 0.96, recall: 0.97, f1: 0.97, support: 270 },
        { name: "Pituitary", precision: 0.98, recall: 0.99, f1: 0.99, support: 270 }
      ]
    }
  };

  return cachedStats;
}

module.exports = { getModelStats };
