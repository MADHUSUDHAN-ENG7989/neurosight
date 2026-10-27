require('dotenv').config();
const express = require('express');
const cors = require('cors');
const multer = require('multer');
const path = require('path');
const { execFile } = require('child_process');
const fs = require('fs');
const bcrypt = require('bcryptjs');
const jwt = require('jsonwebtoken');
const { DynamoDBClient } = require('@aws-sdk/client-dynamodb');
const { DynamoDBDocumentClient, PutCommand, GetCommand, ScanCommand } = require('@aws-sdk/lib-dynamodb');

const {
  register,
  httpRequestsTotal,
  httpRequestDuration,
  predictionCounter,
  predictionFailuresCounter,
  predictionDuration,
} = require('./metrics');
const { buildDashboardPayload } = require('./metrics-api');
const { getModelStats } = require('./modelStats');

const app = express();
const PORT = process.env.PORT || 5000;
const JWT_SECRET = process.env.JWT_SECRET || 'neurosight-secret-key-2026';
const PREDICT_TIMEOUT_MS = Number(process.env.PREDICT_TIMEOUT_MS || 300000);
const PYTHON_BIN = process.env.PYTHON_BIN || (process.platform === 'win32' ? 'python' : 'python3');

const ddbConfig = {
  region: process.env.AWS_REGION,
};
if (process.env.AWS_ACCESS_KEY_ID && process.env.AWS_SECRET_ACCESS_KEY) {
  ddbConfig.credentials = {
    accessKeyId: process.env.AWS_ACCESS_KEY_ID,
    secretAccessKey: process.env.AWS_SECRET_ACCESS_KEY,
  };
}
const ddbClient = new DynamoDBClient(ddbConfig);
const docClient = DynamoDBDocumentClient.from(ddbClient);

const USERS_TABLE = process.env.USERS_TABLE || 'NeuroSight_Users';
const LOGS_TABLE = process.env.LOGS_TABLE || 'NeuroSight_QueryLogs';

app.use(cors());
app.use(express.json());

const uploadDir = path.join(__dirname, 'uploads');
if (!fs.existsSync(uploadDir)) fs.mkdirSync(uploadDir);
app.use('/uploads', express.static(uploadDir));

app.use((req, res, next) => {
  if (req.path === '/metrics') return next();
  const end = httpRequestDuration.startTimer();
  res.on('finish', () => {
    const route = (req.route && (req.baseUrl + req.route.path)) || req.path;
    const labels = { method: req.method, route, status_code: String(res.statusCode) };
    httpRequestsTotal.inc(labels);
    end(labels);
  });
  next();
});

function authRequired(req, res, next) {
  const header = req.headers.authorization;
  if (!header) return res.status(401).json({ error: 'No token provided' });
  const token = header.split(' ')[1];
  try {
    req.user = jwt.verify(token, JWT_SECRET);
    next();
  } catch {
    res.status(401).json({ error: 'Invalid or expired token' });
  }
}

const storage = multer.diskStorage({
  destination: (req, file, cb) => cb(null, uploadDir),
  filename: (req, file, cb) => {
    const ext = path.extname(file.originalname) || '.jpg';
    cb(null, file.fieldname + '-' + Date.now() + ext);
  },
});
const upload = multer({ storage });

app.get('/api/health', (req, res) => {
  res.json({ status: 'ok', message: 'Backend is running and ready for the model!' });
});

app.get('/metrics', async (req, res) => {
  res.set('Content-Type', register.contentType);
  res.end(await register.metrics());
});

app.get('/api/metrics', authRequired, async (req, res) => {
  try {
    const payload = await buildDashboardPayload();
    res.json(payload);
  } catch (err) {
    console.error('Metrics error:', err);
    res.status(500).json({ ok: false, degraded: true, error: err.message });
  }
});

app.get('/api/model-stats', (req, res) => {
  try {
    const stats = getModelStats();
    res.json(stats);
  } catch (err) {
    console.error('Error fetching model stats:', err);
    res.status(500).json({ error: 'Failed to load model statistics' });
  }
});

app.post('/api/auth/register', async (req, res) => {
  const { email, password, name } = req.body;
  if (!email || !password || !name)
    return res.status(400).json({ error: 'Name, email and password are required.' });

  try {
    const existing = await docClient.send(new GetCommand({ TableName: USERS_TABLE, Key: { email } }));
    if (existing.Item) return res.status(409).json({ error: 'Email already registered.' });

    const passwordHash = await bcrypt.hash(password, 12);
    await docClient.send(new PutCommand({
      TableName: USERS_TABLE,
      Item: { email, name, passwordHash, createdAt: new Date().toISOString() },
    }));

    const token = jwt.sign({ email, name }, JWT_SECRET, { expiresIn: '2d' });
    res.status(201).json({ token, user: { email, name } });
  } catch (err) {
    console.error('Register error:', err);
    res.status(500).json({ error: 'Registration failed: ' + err.message });
  }
});

app.post('/api/auth/login', async (req, res) => {
  const { email, password } = req.body;
  if (!email || !password)
    return res.status(400).json({ error: 'Email and password are required.' });

  try {
    const result = await docClient.send(new GetCommand({ TableName: USERS_TABLE, Key: { email } }));
    if (!result.Item) return res.status(401).json({ error: 'Invalid email or password.' });

    const valid = await bcrypt.compare(password, result.Item.passwordHash);
    if (!valid) return res.status(401).json({ error: 'Invalid email or password.' });

    const token = jwt.sign({ email, name: result.Item.name }, JWT_SECRET, { expiresIn: '2d' });
    res.json({ token, user: { email, name: result.Item.name } });
  } catch (err) {
    console.error('Login error:', err);
    res.status(500).json({ error: 'Login failed: ' + err.message });
  }
});

app.post('/api/predict', authRequired, upload.single('image'), (req, res) => {
  if (!req.file) {
    predictionFailuresCounter.inc();
    return res.status(400).json({ error: 'No image uploaded' });
  }

  const imagePath = path.resolve(req.file.path);
  console.log('Received file for prediction:', imagePath);

  const pythonScript = path.join(__dirname, 'predict.py');
  const endTimer = predictionDuration.startTimer();
  execFile(
    PYTHON_BIN,
    [pythonScript, '--image_path', imagePath],
    { maxBuffer: 10 * 1024 * 1024, timeout: PREDICT_TIMEOUT_MS },
    (error, stdout, stderr) => {
      const elapsed = endTimer();
      if (error) {
        predictionFailuresCounter.inc();
        console.error('Execution error:', error);
        console.error('stderr:', stderr);
        return res.status(500).json({ error: 'Failed to process image through model' });
      }

      try {
        const lines = stdout.trim().split('\n').map(l => l.trim()).filter(Boolean);
        const result = JSON.parse(lines[lines.length - 1]);

        if (result.error) {
          predictionFailuresCounter.inc();
          return res.status(500).json({ error: result.error });
        }

        result.original = `uploads/${req.file.filename}`;
        result.success = true;
        predictionCounter.inc();

        const logEntry = {
          logId: `${Date.now()}-${Math.random().toString(36).substr(2, 6)}`,
          timestamp: new Date().toISOString(),
          filename: req.file.filename,
          prediction: result.prediction,
          confidence: String(result.confidence),
          userEmail: req.user.email,
          durationSeconds: elapsed,
        };

        docClient.send(new PutCommand({ TableName: LOGS_TABLE, Item: logEntry }))
          .then(() => console.log('Log saved to DynamoDB'))
          .catch(err => console.error('Failed to log to DynamoDB:', err.message));

        res.json(result);
      } catch (parseError) {
        predictionFailuresCounter.inc();
        console.error('Failed to parse Python output:', stdout);
        res.status(500).json({ error: 'Invalid response from model script' });
      }
    }
  );
});

app.get('/api/logs', authRequired, async (req, res) => {
  try {
    const result = await docClient.send(new ScanCommand({ TableName: LOGS_TABLE }));
    const logs = (result.Items || []).sort((a, b) => b.timestamp.localeCompare(a.timestamp));
    res.json({ logs });
  } catch (err) {
    console.error('Failed to fetch logs:', err);
    res.status(500).json({ error: 'Failed to fetch logs: ' + err.message });
  }
});

app.listen(PORT, () => {
  console.log(`Server is running on http://localhost:${PORT}`);
});
