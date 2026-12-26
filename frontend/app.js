// ============================================
// State
// ============================================
// Empty string = relative to whatever origin served this page. This works both
// locally (Flask serves the frontend at http://localhost:5000) and once deployed
// (Flask serves it from the real hosted URL) without any per-environment edits,
// since backend/app.py always serves the frontend and the API from the same origin.
const API_BASE = '';
const LANE_DIRECTIONS = { 1: 'North Approach', 2: 'East Approach', 3: 'South Approach', 4: 'West Approach' };

let configuredLanes = {};       // { laneId: { mode: 'video'|'camera'|'rtsp' } }
let analysisResults = {};
let socket = null;
let analysis_running = false;
let vehicleChart = null;
let trafficPieChart = null;

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    renderSourceGrid();
    setupAnalyzeButton();
    connectWebSocket();
    initializeCharts();
    document.getElementById('clear-logs-btn')?.addEventListener('click', clearLogs);
    document.getElementById('reset-btn')?.addEventListener('click', resetSystem);
    loadInitialStatus();
    addSystemLog('info', 'System initialized');
});

// ============================================
// Lane source configuration (video upload OR live camera/RTSP)
// ============================================
function renderSourceGrid() {
    const grid = document.getElementById('upload-grid');
    grid.innerHTML = '';

    for (let i = 1; i <= 4; i++) {
        const card = document.createElement('div');
        card.className = 'upload-card';
        card.id = `card${i}`;
        card.innerHTML = `
            <div class="lane-card-title">📹 Lane ${i} <span class="lane-direction">(${LANE_DIRECTIONS[i]})</span></div>

            <div class="source-tabs">
                <button class="source-tab active" data-mode="video" data-lane="${i}">Upload Video</button>
                <button class="source-tab" data-mode="camera" data-lane="${i}">Live Camera</button>
                <button class="source-tab" data-mode="rtsp" data-lane="${i}">RTSP Stream</button>
            </div>

            <div class="source-panel" id="panel-video-${i}">
                <label for="video${i}" class="upload-label">
                    <span class="upload-icon">📁</span>
                    <span>Choose video file</span>
                    <input type="file" id="video${i}" accept="video/*" class="video-input" data-lane="${i}">
                </label>
                <div class="video-preview" id="preview${i}"></div>
            </div>

            <div class="source-panel" id="panel-camera-${i}" style="display:none;">
                <label class="source-input-label">Camera device index</label>
                <input type="number" min="0" value="0" class="source-value-input" id="camera-index-${i}">
                <button class="connect-source-btn" data-lane="${i}" data-mode="camera">Connect Camera</button>
            </div>

            <div class="source-panel" id="panel-rtsp-${i}" style="display:none;">
                <label class="source-input-label">RTSP / HTTP stream URL</label>
                <input type="text" placeholder="rtsp://user:pass@host:554/stream" class="source-value-input" id="rtsp-url-${i}">
                <button class="connect-source-btn" data-lane="${i}" data-mode="rtsp">Connect Stream</button>
            </div>

            <div class="lane-status" id="lane-status-${i}">Not configured</div>
            <button class="remove-video-btn" id="remove${i}" data-lane="${i}" style="display: none;">Remove Source</button>
        `;
        grid.appendChild(card);
    }

    // Tab switching
    document.querySelectorAll('.source-tab').forEach(tab => {
        tab.addEventListener('click', () => {
            const lane = tab.dataset.lane;
            const mode = tab.dataset.mode;
            document.querySelectorAll(`#card${lane} .source-tab`).forEach(t => t.classList.remove('active'));
            tab.classList.add('active');
            ['video', 'camera', 'rtsp'].forEach(m => {
                const panel = document.getElementById(`panel-${m}-${lane}`);
                if (panel) panel.style.display = (m === mode) ? 'block' : 'none';
            });
        });
    });

    // Video file inputs
    for (let i = 1; i <= 4; i++) {
        const input = document.getElementById(`video${i}`);
        input.addEventListener('change', (e) => {
            const file = e.target.files[0];
            if (file) {
                const preview = document.getElementById(`preview${i}`);
                const video = document.createElement('video');
                video.src = URL.createObjectURL(file);
                video.controls = true;
                video.style.width = '100%';
                preview.innerHTML = '';
                preview.appendChild(video);
                uploadVideo(i, file);
            }
        });
    }

    // Camera/RTSP connect buttons
    document.querySelectorAll('.connect-source-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            const laneId = parseInt(btn.dataset.lane, 10);
            const mode = btn.dataset.mode;
            const value = mode === 'camera'
                ? document.getElementById(`camera-index-${laneId}`).value
                : document.getElementById(`rtsp-url-${laneId}`).value;
            connectLiveSource(laneId, mode, value);
        });
    });

    // Remove buttons (delegated after re-render since ids are stable per lane)
    for (let i = 1; i <= 4; i++) {
        document.getElementById(`remove${i}`)?.addEventListener('click', () => removeSource(i));
    }
}

async function uploadVideo(laneId, file) {
    const formData = new FormData();
    formData.append('video', file);
    formData.append('lane_id', laneId);

    setLaneStatus(laneId, 'Uploading...', false);

    try {
        const response = await fetch(`${API_BASE}/api/upload-video`, { method: 'POST', body: formData });
        if (response.ok) {
            const data = await response.json();
            configuredLanes[laneId] = { mode: 'video' };
            markLaneConfigured(laneId, `Video uploaded`);
            addSystemLog('success', `Lane ${laneId}: video uploaded (${data.video_url})`);
        } else {
            const error = await response.json();
            setLaneStatus(laneId, `Error: ${error.error || 'upload failed'}`, false);
            addSystemLog('error', `Lane ${laneId} upload failed: ${error.error}`);
        }
    } catch (error) {
        setLaneStatus(laneId, `Error: ${error.message}`, false);
        addSystemLog('error', `Lane ${laneId} upload error: ${error.message}`);
    }
    checkAllLanesConfigured();
}

async function connectLiveSource(laneId, mode, value) {
    if (!value) {
        setLaneStatus(laneId, 'Enter a source value first', false);
        return;
    }
    setLaneStatus(laneId, 'Connecting...', false);

    try {
        const response = await fetch(`${API_BASE}/api/set-camera-source`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ lane_id: laneId, source_type: mode, source: value }),
        });
        const data = await response.json();
        if (response.ok && data.success) {
            configuredLanes[laneId] = { mode };
            markLaneConfigured(laneId, `Live ${mode} connected`);
            addSystemLog('success', `Lane ${laneId}: connected to live ${mode} source`);
        } else {
            setLaneStatus(laneId, `Error: ${data.error || 'connect failed'}`, false);
            addSystemLog('error', `Lane ${laneId} ${mode} connect failed: ${data.error}`);
        }
    } catch (error) {
        setLaneStatus(laneId, `Error: ${error.message}`, false);
        addSystemLog('error', `Lane ${laneId} ${mode} connect error: ${error.message}`);
    }
    checkAllLanesConfigured();
}

function markLaneConfigured(laneId, message) {
    const card = document.getElementById(`card${laneId}`);
    card?.classList.add('has-video');
    setLaneStatus(laneId, message, true);
    const removeBtn = document.getElementById(`remove${laneId}`);
    if (removeBtn) removeBtn.style.display = 'block';
}

function setLaneStatus(laneId, text, ok) {
    const el = document.getElementById(`lane-status-${laneId}`);
    if (!el) return;
    el.textContent = text;
    el.className = 'lane-status' + (ok ? ' ok' : '');
}

async function removeSource(laneId) {
    if (!confirm(`Remove the configured source for Lane ${laneId}?`)) return;

    if (analysis_running) {
        try {
            await fetch(`${API_BASE}/api/stop-analysis`, { method: 'POST' });
            analysis_running = false;
        } catch (error) {
            console.error('Error stopping analysis:', error);
        }
    }

    delete configuredLanes[laneId];

    try {
        const response = await fetch(`${API_BASE}/api/remove-video/${laneId}`, { method: 'DELETE' });
        if (response.ok) {
            addSystemLog('info', `Lane ${laneId} source removed`);
            const resultsSection = document.getElementById('results-section');
            const uploadSection = document.getElementById('upload-section');
            if (resultsSection && resultsSection.style.display !== 'none') {
                resultsSection.style.display = 'none';
                uploadSection.style.display = 'block';
            }
        }
    } catch (error) {
        addSystemLog('error', `Error removing Lane ${laneId} source: ${error.message}`);
    }

    renderSourceGrid();
    checkAllLanesConfigured();
}

function checkAllLanesConfigured() {
    const allConfigured = Object.keys(configuredLanes).length === 4;
    const analyzeBtn = document.getElementById('analyze-btn');
    analyzeBtn.disabled = !allConfigured;
}

// ============================================
// Analysis control
// ============================================
function setupAnalyzeButton() {
    document.getElementById('analyze-btn').addEventListener('click', startAnalysis);
}

async function startAnalysis() {
    const analyzeBtn = document.getElementById('analyze-btn');
    analyzeBtn.disabled = true;
    analyzeBtn.textContent = 'Analyzing...';

    document.getElementById('upload-section').style.display = 'none';
    document.getElementById('results-section').style.display = 'block';

    try {
        const response = await fetch(`${API_BASE}/api/start-analysis`, { method: 'POST' });
        if (response.ok) {
            analysis_running = true;
            updateAnalysisStatus('Analyzing videos...');
            addSystemLog('success', 'Analysis started for all lanes');
        } else {
            const error = await response.json();
            addSystemLog('error', `Could not start analysis: ${error.error}`);
        }
    } catch (error) {
        console.error('Error starting analysis:', error);
        analysis_running = false;
    }
}

function resultsVisible() {
    return document.getElementById('results-section').style.display !== 'none';
}

async function resetSystem() {
    if (!confirm('Stop analysis and clear all 4 lanes so you can upload new videos?')) return;

    const resetBtn = document.getElementById('reset-btn');
    resetBtn.disabled = true;
    try {
        const response = await fetch(`${API_BASE}/api/reset`, { method: 'POST' });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
    } catch (error) {
        addSystemLog('error', `Reset failed: ${error.message}`);
        resetBtn.disabled = false;
        return;
    }

    analysis_running = false;
    configuredLanes = {};

    document.getElementById('video-grid').innerHTML = '';
    document.getElementById('traffic-lights').innerHTML = '';
    document.getElementById('controller-phase').textContent = '-';
    updateEmergencyBanner([]);
    if (vehicleChart) {
        vehicleChart.data.labels = [];
        vehicleChart.data.datasets.forEach(ds => { ds.data = []; });
        vehicleChart.update('none');
    }
    if (trafficPieChart) {
        trafficPieChart.data.datasets[0].data = [0, 0, 0, 0];
        trafficPieChart.update('none');
    }

    const analyzeBtn = document.getElementById('analyze-btn');
    analyzeBtn.textContent = 'Start Analysis';
    document.getElementById('results-section').style.display = 'none';
    document.getElementById('upload-section').style.display = 'block';
    renderSourceGrid();
    checkAllLanesConfigured();
    resetBtn.disabled = false;
    window.scrollTo({ top: 0, behavior: 'smooth' });
    addSystemLog('info', 'System reset: configure the 4 lanes again');
}

async function loadInitialStatus() {
    try {
        const response = await fetch(`${API_BASE}/api/status`);
        const data = await response.json();

        document.getElementById('firebase-status').textContent = data.firebase_enabled ? 'Connected' : 'Not configured';

        if (data.analysis_running && data.lanes && data.lanes.length > 0) {
            analysis_running = true;
            document.getElementById('upload-section').style.display = 'none';
            document.getElementById('results-section').style.display = 'block';
            updateAnalysisResults({ status: 'running', lanes: data.lanes, signal_controller: data.signal_controller });
        }
    } catch (error) {
        console.error('Could not load initial status:', error);
    }
}

// ============================================
// WebSocket
// ============================================
function connectWebSocket() {
    socket = io(API_BASE || window.location.origin, { transports: ['websocket', 'polling'] });

    socket.on('connect', () => {
        setConnectionState(true);
        addSystemLog('success', 'Connected to server');
    });

    socket.on('disconnect', () => {
        setConnectionState(false);
        addSystemLog('error', 'Disconnected from server');
    });

    socket.on('connect_error', (err) => {
        setConnectionState(false);
        addSystemLog('error', `Connection error: ${err.message}`);
    });

    socket.on('analysis_update', (data) => {
        if (!resultsVisible()) return;  // e.g. a last update arriving just after Reset
        if (data.status === 'running') analysis_running = true;
        updateAnalysisResults(data);
    });

    socket.on('traffic_data', (data) => {
        if (!resultsVisible()) return;
        updateTrafficCharts(data);
    });

    socket.on('system_log', (log) => {
        addSystemLog(log.level, log.message, log.timestamp);
    });
}

function setConnectionState(isConnected) {
    const dot = document.getElementById('conn-dot');
    const text = document.getElementById('conn-text');
    if (!dot || !text) return;
    dot.className = 'conn-dot' + (isConnected ? ' online' : ' offline');
    text.textContent = isConnected ? 'Connected to backend' : 'Disconnected from backend';
}

// ============================================
// Charts
// ============================================
function initializeCharts() {
    const vehicleCtx = document.getElementById('vehicle-chart');
    if (vehicleCtx && window.Chart) {
        vehicleChart = new Chart(vehicleCtx, {
            type: 'line',
            data: {
                labels: [],
                datasets: [
                    { label: 'Lane 1', data: [], borderColor: '#2196F3', backgroundColor: 'rgba(33, 150, 243, 0.1)' },
                    { label: 'Lane 2', data: [], borderColor: '#4CAF50', backgroundColor: 'rgba(76, 175, 80, 0.1)' },
                    { label: 'Lane 3', data: [], borderColor: '#FF9800', backgroundColor: 'rgba(255, 152, 0, 0.1)' },
                    { label: 'Lane 4', data: [], borderColor: '#9C27B0', backgroundColor: 'rgba(156, 39, 176, 0.1)' },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: { beginAtZero: true, title: { display: true, text: 'Vehicle Count (density)' } },
                    x: { title: { display: true, text: 'Time' } },
                },
            },
        });
    }

    const pieCtx = document.getElementById('traffic-pie-chart');
    if (pieCtx && window.Chart) {
        trafficPieChart = new Chart(pieCtx, {
            type: 'doughnut',
            data: {
                labels: ['Lane 1', 'Lane 2', 'Lane 3', 'Lane 4'],
                datasets: [{ data: [0, 0, 0, 0], backgroundColor: ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0'] }],
            },
            options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: 'bottom' } } },
        });
    }
}

function updateTrafficCharts(data) {
    if (!data || !data.lanes) return;
    const now = new Date().toLocaleTimeString();

    if (vehicleChart) {
        vehicleChart.data.labels.push(now);
        [1, 2, 3, 4].forEach((laneId, idx) => {
            vehicleChart.data.datasets[idx].data.push(data.lanes[laneId] || 0);
        });
        if (vehicleChart.data.labels.length > 20) {
            vehicleChart.data.labels.shift();
            vehicleChart.data.datasets.forEach(ds => ds.data.shift());
        }
        vehicleChart.update('none');
    }

    if (trafficPieChart) {
        const values = [1, 2, 3, 4].map(id => data.lanes[id] || 0);
        if (values.some(v => v > 0)) {
            trafficPieChart.data.datasets[0].data = values;
            trafficPieChart.update('none');
        }
    }
}

// ============================================
// System logs
// ============================================
function addSystemLog(level, message, timestamp = null) {
    const logsContainer = document.getElementById('system-logs');
    if (!logsContainer) return;

    const logEntry = document.createElement('div');
    logEntry.className = 'log-entry';
    const time = timestamp || new Date().toLocaleTimeString();
    logEntry.innerHTML = `
        <span class="log-time">${time}</span>
        <span class="log-level ${level}">[${level.toUpperCase()}]</span>
        <span class="log-message">${escapeHtml(message)}</span>
    `;
    logsContainer.appendChild(logEntry);
    logsContainer.scrollTop = logsContainer.scrollHeight;
    while (logsContainer.children.length > 150) {
        logsContainer.removeChild(logsContainer.firstChild);
    }
}

function clearLogs() {
    const logsContainer = document.getElementById('system-logs');
    if (logsContainer) {
        logsContainer.innerHTML = '';
        addSystemLog('info', 'Logs cleared');
    }
}

function escapeHtml(str) {
    const div = document.createElement('div');
    div.textContent = str;
    return div.innerHTML;
}

// ============================================
// Analysis results rendering
// ============================================
function updateAnalysisResults(data) {
    analysisResults = data;

    if (data.lanes) {
        updateVideoGrid(data.lanes);
    }
    updateStatistics(data);
    updateTrafficLights(data);
    updateEmergencyBanner(data.lanes || []);
    updateControllerPhase(data.signal_controller);
}

function updateControllerPhase(controller) {
    const el = document.getElementById('controller-phase');
    if (!el || !controller) return;
    const emergencyTag = controller.is_emergency_phase ? ' 🚨 EMERGENCY' : '';
    el.textContent = `Lane ${controller.active_lane}: ${controller.phase}${emergencyTag}`;
}

function updateEmergencyBanner(lanes) {
    const anyEmergency = lanes.some(l => l.emergency_vehicle);
    const emergencyStatus = document.getElementById('emergency-status');
    const noEmergency = document.getElementById('no-emergency');
    if (!emergencyStatus || !noEmergency) return;

    if (anyEmergency) {
        const lanesWithEmergency = lanes.filter(l => l.emergency_vehicle).map(l => l.lane_id).join(', ');
        emergencyStatus.textContent = `🚨 YES (Lane ${lanesWithEmergency})`;
        emergencyStatus.style.display = 'inline-block';
        noEmergency.style.display = 'none';
    } else {
        emergencyStatus.style.display = 'none';
        noEmergency.style.display = 'inline-block';
    }
}

const PHASE_LABELS = { GREEN: '🟢 GREEN', YELLOW: '🟡 YELLOW', RED_CLEARANCE: '🔴 CLEARANCE', RED: '🔴 RED' };
const PHASE_BADGE_EMOJI = { GREEN: '🟢', YELLOW: '🟡', RED_CLEARANCE: '🟥', RED: '🔴' };
const PHASE_CLASS = { GREEN: 'green', YELLOW: 'yellow', RED_CLEARANCE: 'red-clearance', RED: 'red' };

function laneCardHtml(lane) {
    const phase = lane.phase || 'RED';
    const phaseClass = PHASE_CLASS[phase] || 'red';
    const emergencyClass = lane.emergency_vehicle ? ' emergency' : '';
    const streamUrl = `${API_BASE}/api/stream/${lane.lane_id}`;

    return `
        <div class="video-header">
            <span class="video-title">Lane ${lane.lane_id} <small>(${lane.direction || ''})</small></span>
            <div class="traffic-light-indicator ${phaseClass}" id="light-indicator-${lane.lane_id}" title="${phase}">${PHASE_BADGE_EMOJI[phase] || '⚪'}</div>
        </div>
        <div class="video-container" id="video-container-${lane.lane_id}">
            <img id="video-${lane.lane_id}" src="${streamUrl}" alt="Lane ${lane.lane_id} live detection feed" />
            <div class="video-overlay" id="overlay-${lane.lane_id}">
                <div>Vehicles: ${lane.vehicle_count}</div>
                ${lane.emergency_vehicle ? '<div class="overlay-emergency">🚨 EMERGENCY VEHICLE</div>' : ''}
            </div>
        </div>
        <div class="video-stats" id="stats-${lane.lane_id}">
            <div class="stat-box">
                <div class="stat-label">Vehicle Count</div>
                <div class="stat-value vehicles" id="vehicle-count-${lane.lane_id}">${lane.vehicle_count}</div>
            </div>
            <div class="stat-box">
                <div class="stat-label">Detections</div>
                <div class="stat-value" style="color: #2196F3;" id="detections-${lane.lane_id}">${(lane.detection_boxes || []).length}</div>
            </div>
            <div class="stat-box">
                <div class="stat-label">Signal Phase</div>
                <div class="stat-value" id="signal-status-${lane.lane_id}" style="color: ${phaseColor(phase)};">${phase}</div>
            </div>
            <div class="stat-box">
                <div class="stat-label">Green Time</div>
                <div class="stat-value" style="color: #667eea;" id="green-time-${lane.lane_id}">${lane.green_time}s</div>
            </div>
        </div>
    `;
}

function phaseColor(phase) {
    return { GREEN: '#4CAF50', YELLOW: '#FF9800', RED_CLEARANCE: '#f44336', RED: '#f44336' }[phase] || '#f44336';
}

function updateVideoGrid(lanes) {
    const grid = document.getElementById('video-grid');
    const existingCards = grid.querySelectorAll('.video-analysis-card');

    if (existingCards.length === 0) {
        lanes.forEach(lane => {
            const card = document.createElement('div');
            card.className = `video-analysis-card ${lane.is_green ? 'green-light' : 'red-light'}${lane.emergency_vehicle ? ' emergency' : ''}`;
            card.id = `video-card-${lane.lane_id}`;
            card.innerHTML = laneCardHtml(lane);
            grid.appendChild(card);
        });
        return;
    }

    lanes.forEach(lane => {
        const card = document.getElementById(`video-card-${lane.lane_id}`);
        if (!card) return;
        card.className = `video-analysis-card ${lane.is_green ? 'green-light' : 'red-light'}${lane.emergency_vehicle ? ' emergency' : ''}`;

        const phase = lane.phase || 'RED';
        const phaseClass = PHASE_CLASS[phase] || 'red';
        const lightIndicator = document.getElementById(`light-indicator-${lane.lane_id}`);
        if (lightIndicator) {
            lightIndicator.className = `traffic-light-indicator ${phaseClass}`;
            lightIndicator.textContent = PHASE_BADGE_EMOJI[phase] || '⚪';
            lightIndicator.title = phase;
        }

        const overlay = document.getElementById(`overlay-${lane.lane_id}`);
        if (overlay) {
            overlay.innerHTML = `<div>Vehicles: ${lane.vehicle_count}</div>${lane.emergency_vehicle ? '<div class="overlay-emergency">🚨 EMERGENCY VEHICLE</div>' : ''}`;
        }

        const vehicleCountEl = document.getElementById(`vehicle-count-${lane.lane_id}`);
        if (vehicleCountEl) vehicleCountEl.textContent = lane.vehicle_count;

        const detectionsEl = document.getElementById(`detections-${lane.lane_id}`);
        if (detectionsEl) detectionsEl.textContent = (lane.detection_boxes || []).length;

        const signalStatusEl = document.getElementById(`signal-status-${lane.lane_id}`);
        if (signalStatusEl) {
            signalStatusEl.textContent = phase;
            signalStatusEl.style.color = phaseColor(phase);
        }

        const greenTimeEl = document.getElementById(`green-time-${lane.lane_id}`);
        if (greenTimeEl) greenTimeEl.textContent = `${lane.green_time}s`;
    });
}

function updateTrafficLights(data) {
    const lightsContainer = document.getElementById('traffic-lights');
    lightsContainer.innerHTML = '';

    const lanes = data.lanes || analysisResults.lanes || [];

    lanes.forEach(lane => {
        const phase = lane.phase || 'RED';
        const phaseClass = PHASE_CLASS[phase] || 'red';
        const lightItem = document.createElement('div');
        lightItem.className = `traffic-light-item ${phaseClass}${lane.emergency_vehicle ? ' emergency' : ''}`;

        let reason = 'Lower traffic';
        if (lane.emergency_vehicle) reason = 'Emergency vehicle priority';
        else if (lane.is_green) reason = 'Highest traffic density';

        lightItem.innerHTML = `
            <div class="light-name">Lane ${lane.lane_id} (${lane.direction || ''})</div>
            <div class="light-status">${PHASE_LABELS[phase] || phase}</div>
            <div class="light-info">${reason}</div>
            <div class="light-info">Vehicles: ${lane.vehicle_count}</div>
            <div class="light-info">Green Time: ${lane.green_time}s</div>
        `;

        lightsContainer.appendChild(lightItem);
    });
}

function updateStatistics(data) {
    const statsGrid = document.getElementById('stats-grid');
    statsGrid.innerHTML = '';

    const lanes = data.lanes || [];
    const totalVehicles = lanes.reduce((sum, lane) => sum + lane.vehicle_count, 0);
    const greenLights = lanes.filter(lane => lane.is_green).length;
    const emergencyLanes = lanes.filter(lane => lane.emergency_vehicle).length;

    const stats = [
        { label: 'Total Vehicles', value: totalVehicles },
        { label: 'Green Signals', value: greenLights },
        { label: 'Red Signals', value: lanes.length - greenLights },
        { label: 'Emergency Lanes', value: emergencyLanes },
        { label: 'Active Detections', value: lanes.reduce((sum, lane) => sum + (lane.detection_boxes?.length || 0), 0) },
    ];

    stats.forEach(stat => {
        const card = document.createElement('div');
        card.className = 'stat-card';
        card.innerHTML = `
            <div class="stat-card-label">${stat.label}</div>
            <div class="stat-card-value">${stat.value}</div>
        `;
        statsGrid.appendChild(card);
    });
}

function updateAnalysisStatus(status) {
    document.getElementById('analysis-status').textContent = status;
}
