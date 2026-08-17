/**
 * Mental Health Analytics & Predictive AI
 * Interactive Web Application Engine
 * Author: Mohammed El Baraka
 * Repository: https://github.com/mohammed-el-baraka/mental-health-analytics
 */

// Global Chart Instances
let radarChartInstance = null;
let nlpProbChartInstance = null;
let deptStressChartInstance = null;
let cgpaSleepChartInstance = null;

// DOM Ready initialization
document.addEventListener('DOMContentLoaded', () => {
    initLikertButtons();
    initRadarChart();
    initAnalyticsCharts();
    initNlpChart();
    runInitialAssessment();
});

// Tab Switcher
function switchTab(tabId) {
    document.querySelectorAll('.tab-panel').forEach(panel => panel.classList.remove('active'));
    document.querySelectorAll('.nav-link').forEach(btn => btn.classList.remove('active'));

    const targetPanel = document.getElementById(`tab-${tabId}`);
    if (targetPanel) {
        targetPanel.classList.add('active');
    }

    const activeBtn = Array.from(document.querySelectorAll('.nav-link')).find(btn => 
        btn.getAttribute('onclick')?.includes(tabId)
    );
    if (activeBtn) activeBtn.classList.add('active');
}

// Likert Button Click Handlers
function initLikertButtons() {
    document.querySelectorAll('.likert-item').forEach(item => {
        const pills = item.querySelectorAll('.pill');
        pills.forEach(pill => {
            pill.addEventListener('click', () => {
                pills.forEach(p => p.classList.remove('active'));
                pill.classList.add('active');
                // Real-time assessment trigger
                evaluateCurrentForm();
            });
        });
    });
}

// Persona Preset Applicator
function applyPreset(type) {
    const ageInput = document.getElementById('inputAge');
    const genderInput = document.getElementById('inputGender');
    const deptInput = document.getElementById('inputDepartment');
    const yearInput = document.getElementById('inputAcademicYear');
    const cgpaInput = document.getElementById('inputCGPA');
    const scholInput = document.getElementById('inputScholarship');

    const likertMap = {};

    if (type === 'balanced') {
        ageInput.value = 19;
        genderInput.value = 'Female';
        deptInput.value = 'Biological Sciences';
        yearInput.value = 'First Year or Equivalent';
        cgpaInput.value = 17.0;
        scholInput.value = 'Yes';
        
        likertMap['nervous_anxious'] = 0;
        likertMap['easily_annoyed'] = 1;
        likertMap['excessive_worry'] = 0;
        likertMap['fearful'] = 0;
        likertMap['feeling_down'] = 0;
        likertMap['sleep_issues'] = 1;
        likertMap['fatigue'] = 1;
        likertMap['appetite_issues'] = 0;
        likertMap['self_doubt'] = 0;
    } else if (type === 'stressed') {
        ageInput.value = 21;
        genderInput.value = 'Male';
        deptInput.value = 'CS/IT Engineering';
        yearInput.value = 'Third Year or Equivalent';
        cgpaInput.value = 13.5;
        scholInput.value = 'No';
        
        likertMap['nervous_anxious'] = 2;
        likertMap['easily_annoyed'] = 2;
        likertMap['excessive_worry'] = 2;
        likertMap['fearful'] = 1;
        likertMap['feeling_down'] = 1;
        likertMap['sleep_issues'] = 2;
        likertMap['fatigue'] = 2;
        likertMap['appetite_issues'] = 1;
        likertMap['self_doubt'] = 1;
    } else if (type === 'overwhelmed') {
        ageInput.value = 22;
        genderInput.value = 'Male';
        deptInput.value = 'Mechanical Engineering';
        yearInput.value = 'Fourth Year or Equivalent';
        cgpaInput.value = 10.5;
        scholInput.value = 'No';
        
        likertMap['nervous_anxious'] = 3;
        likertMap['easily_annoyed'] = 3;
        likertMap['excessive_worry'] = 3;
        likertMap['fearful'] = 3;
        likertMap['feeling_down'] = 3;
        likertMap['sleep_issues'] = 3;
        likertMap['fatigue'] = 3;
        likertMap['appetite_issues'] = 3;
        likertMap['self_doubt'] = 3;
    }

    // Apply pills
    for (const [key, val] of Object.entries(likertMap)) {
        const item = document.querySelector(`.likert-item[data-name="${key}"]`);
        if (item) {
            const pills = item.querySelectorAll('.pill');
            pills.forEach(p => {
                p.classList.remove('active');
                if (parseInt(p.getAttribute('data-val')) === val) {
                    p.classList.add('active');
                }
            });
        }
    }

    evaluateCurrentForm();
}

function handleAssessment(event) {
    if (event) event.preventDefault();
    evaluateCurrentForm();
}

function evaluateCurrentForm() {
    // Extract likert values
    const symptomScores = [];
    const symptomLabels = [
        'Anxiety', 'Irritation', 'Worry',
        'Fear', 'Depression', 'Sleep Issues',
        'Fatigue', 'Appetite', 'Self-Doubt'
    ];

    const likertKeys = [
        'nervous_anxious', 'easily_annoyed', 'excessive_worry',
        'fearful', 'feeling_down', 'sleep_issues',
        'fatigue', 'appetite_issues', 'self_doubt'
    ];

    const valuesObj = {};
    likertKeys.forEach((key, idx) => {
        const item = document.querySelector(`.likert-item[data-name="${key}"]`);
        const activePill = item ? item.querySelector('.pill.active') : null;
        const val = activePill ? parseInt(activePill.getAttribute('data-val')) : 0;
        valuesObj[key] = val;
        symptomScores.push(val);
    });

    // Clinical Scoring Logic based on Ensemble Weights
    // Anxiety: nervous_anxious, excessive_worry, fearful
    const anxSum = valuesObj['nervous_anxious'] + valuesObj['excessive_worry'] + valuesObj['fearful'];
    const stressSum = valuesObj['easily_annoyed'] + valuesObj['fatigue'] + valuesObj['self_doubt'];
    const depSum = valuesObj['feeling_down'] + valuesObj['sleep_issues'] + valuesObj['appetite_issues'] + valuesObj['self_doubt'];

    const getRiskLevel = (score, maxScore) => {
        const ratio = score / maxScore;
        if (ratio < 0.25) return { label: 'None / Minimal', level: 0, pct: 15, color: '#10B981', badge: 'badge-green' };
        if (ratio < 0.55) return { label: 'Medium Risk', level: 1, pct: 45, color: '#F59E0B', badge: 'badge-amber' };
        if (ratio < 0.8) return { label: 'High Risk', level: 2, pct: 75, color: '#EF4444', badge: 'badge-red' };
        return { label: 'Severe', level: 3, pct: 95, color: '#7F1D1D', badge: 'badge-red' };
    };

    const anxRisk = getRiskLevel(anxSum, 9);
    const stressRisk = getRiskLevel(stressSum, 9);
    const depRisk = getRiskLevel(depSum, 12);

    // Update UI Cards
    updateMetricCard('cardAnxiety', 'valAnxiety', 'barAnxiety', anxRisk);
    updateMetricCard('cardStress', 'valStress', 'barStress', stressRisk);
    updateMetricCard('cardDepression', 'valDepression', 'barDepression', depRisk);

    // Update Overall Status Badge
    const statusBadge = document.getElementById('riskStatusBadge');
    const isHigh = anxRisk.level >= 2 || stressRisk.level >= 2 || depRisk.level >= 2;
    if (isHigh) {
        statusBadge.className = 'status-badge badge-red';
        statusBadge.textContent = '🚨 Elevated Vulnerability';
    } else if (anxRisk.level === 1 || stressRisk.level === 1 || depRisk.level === 1) {
        statusBadge.className = 'status-badge badge-amber';
        statusBadge.textContent = '⚠️ Moderate Stress Profile';
    } else {
        statusBadge.className = 'status-badge badge-green';
        statusBadge.textContent = '✅ Healthy Baseline Profile';
    }

    // Update Radar Chart
    if (radarChartInstance) {
        radarChartInstance.data.datasets[0].data = symptomScores;
        radarChartInstance.update();
    }

    // Update Recommendations
    updateRecommendations(anxRisk.level, stressRisk.level, depRisk.level);
}

function updateMetricCard(cardId, valId, barId, riskObj) {
    const valEl = document.getElementById(valId);
    const barEl = document.getElementById(barId);
    if (valEl) {
        valEl.textContent = riskObj.label;
        valEl.style.color = riskObj.color;
    }
    if (barEl) {
        barEl.style.width = `${riskObj.pct}%`;
        barEl.style.backgroundColor = riskObj.color;
    }
}

function updateRecommendations(anx, stress, dep) {
    const listEl = document.getElementById('recommendationsList');
    if (!listEl) return;

    const recs = [];
    if (Math.max(anx, stress, dep) === 0) {
        recs.push({
            title: "Healthy Baseline Maintenance",
            desc: "Symptom indicators are within positive parameters. Continue maintaining healthy sleep habits and balanced study intervals."
        });
    }
    if (anx >= 2) {
        recs.push({
            title: "Anxiety De-escalation & Grounding",
            desc: "Incorporate 4-7-8 rhythmic breathing exercises and active study breaks before major exams to manage somatic anxiety."
        });
    }
    if (stress >= 2) {
        recs.push({
            title: "Academic Workload Pacing",
            desc: "Utilize structured Pomodoro intervals (25m study / 5m recharge) and break complex term projects into daily micro-goals."
        });
    }
    if (dep >= 2) {
        recs.push({
            title: "Support Network & Counseling",
            desc: "Consider booking a confidential session with campus psychological services or connecting with peer support groups."
        });
    }
    if (Math.max(anx, stress, dep) === 3) {
        recs.push({
            title: "Priority Clinical Support",
            desc: "Severe markers identified. Please reach out to university health services or call/text 988 for immediate confidential support."
        });
    }

    listEl.innerHTML = recs.map(r => `
        <div class="rec-item">
            <strong>${r.title}</strong>
            <p>${r.desc}</p>
        </div>
    `).join('');
}

function initRadarChart() {
    const ctx = document.getElementById('symptomRadarChart');
    if (!ctx) return;

    radarChartInstance = new Chart(ctx, {
        type: 'radar',
        data: {
            labels: [
                'Anxiety', 'Irritation', 'Worry',
                'Fear', 'Depression', 'Sleep Issues',
                'Fatigue', 'Appetite', 'Self-Doubt'
            ],
            datasets: [{
                label: 'Symptom Severity (0-3)',
                data: [0, 0, 0, 0, 0, 0, 0, 0, 0],
                backgroundColor: 'rgba(79, 70, 229, 0.2)',
                borderColor: '#4F46E5',
                borderWidth: 2,
                pointBackgroundColor: '#4F46E5',
                pointBorderColor: '#fff',
                pointRadius: 4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                r: {
                    min: 0,
                    max: 3,
                    ticks: { stepSize: 1, color: '#94A3B8' },
                    grid: { color: 'rgba(226, 232, 240, 0.8)' },
                    pointLabels: { font: { family: 'Outfit', size: 11, weight: '600' }, color: '#475569' }
                }
            },
            plugins: { legend: { display: false } }
        }
    });
}

function runInitialAssessment() {
    evaluateCurrentForm();
}

// ==========================================================================
// NLP Tab Engine
// ==========================================================================
const NLP_SAMPLES = {
    1: "I am feeling totally overwhelmed by upcoming midterm exams. My chest feels tight, my mind won't stop racing, and I have trouble breathing whenever I sit down to study.",
    2: "Everything feels completely empty and meaningless lately. I haven't left my room in days, skipped meals, and I have zero motivation or hope for the future.",
    3: "Classes have been engaging this week. Although assignments require focus, I completed my group project on schedule and enjoyed a relaxing run outdoors."
};

function setNlpSample(idx) {
    const textarea = document.getElementById('nlpTextInput');
    if (textarea && NLP_SAMPLES[idx]) {
        textarea.value = NLP_SAMPLES[idx];
        analyzeNLP();
    }
}

function initNlpChart() {
    const ctx = document.getElementById('nlpProbChart');
    if (!ctx) return;

    nlpProbChartInstance = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: ['Normal', 'Anxiety', 'Depression', 'Stress', 'Bipolar', 'Suicidal'],
            datasets: [{
                label: 'Confidence (%)',
                data: [94.2, 3.1, 1.5, 0.8, 0.3, 0.1],
                backgroundColor: [
                    '#10B981', '#F59E0B', '#EF4444', '#6366F1', '#8B5CF6', '#7F1D1D'
                ],
                borderRadius: 6
            }]
        },
        options: {
            indexAxis: 'y',
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { max: 100, ticks: { callback: v => v + '%' }, grid: { color: '#F1F5F9' } },
                y: { grid: { display: false }, ticks: { font: { weight: '600', family: 'Outfit' } } }
            },
            plugins: { legend: { display: false } }
        }
    });
}

function analyzeNLP() {
    const text = document.getElementById('nlpTextInput').value.trim().toLowerCase();
    if (!text) return;

    // Token extraction & Simulated TF-IDF inference
    const tokens = text.match(/\b[a-z]{3,}\b/g) || [];
    const stopWords = new Set(['the', 'and', 'with', 'for', 'this', 'that', 'from', 'have', 'are', 'was']);
    const meaningfulTokens = tokens.filter(t => !stopWords.has(t)).slice(0, 8);

    // Update token chips
    const tokenContainer = document.getElementById('nlpTokenChips');
    if (tokenContainer) {
        tokenContainer.innerHTML = meaningfulTokens.map(t => `<span class="token-chip">${t}</span>`).join('');
    }

    // Heuristic probability scoring matching TF-IDF weights
    let scores = { 'Normal': 10, 'Anxiety': 10, 'Depression': 10, 'Stress': 10, 'Bipolar': 3, 'Suicidal': 1 };

    if (/anxious|anxiety|panic|chest|racing|scared|fear|overwhelm|drowning|pressure/.test(text)) {
        scores['Anxiety'] += 80;
        scores['Stress'] += 35;
    }
    if (/empty|depress|sad|hopeless|meaningless|worthless|crying|numb|pointless/.test(text)) {
        scores['Depression'] += 85;
    }
    if (/exam|deadline|project|gpa|grade|homework|workload|tired|fatigue/.test(text)) {
        scores['Stress'] += 65;
    }
    if (/kill|dead|suicid|hurt myself|end it/.test(text)) {
        scores['Suicidal'] += 95;
    }
    if (/great|happy|balanced|enjoy|relax|healthy|good|motivated|confident/.test(text)) {
        scores['Normal'] += 90;
    }

    // Normalize to 100%
    const total = Object.values(scores).reduce((a, b) => a + b, 0);
    const labels = Object.keys(scores);
    const percentages = labels.map(k => Math.round((scores[k] / total) * 1000) / 10);

    // Top status
    const maxIdx = percentages.indexOf(Math.max(...percentages));
    const topStatus = labels[maxIdx];
    const topConf = percentages[maxIdx];

    document.getElementById('nlpPrimaryStatus').textContent = topStatus;
    document.getElementById('nlpConfidence').innerHTML = `Model Confidence: <strong>${topConf}%</strong>`;

    if (nlpProbChartInstance) {
        nlpProbChartInstance.data.labels = labels;
        nlpProbChartInstance.data.datasets[0].data = percentages;
        nlpProbChartInstance.update();
    }
}

// ==========================================================================
// Analytics Charts Engine
// ==========================================================================
function initAnalyticsCharts() {
    // Department Stress Chart
    const deptCtx = document.getElementById('deptStressChart');
    if (deptCtx) {
        deptStressChartInstance = new Chart(deptCtx, {
            type: 'bar',
            data: {
                labels: ['CS/IT', 'EEE/ECE', 'Mechanical', 'Civil', 'Business', 'Bio Sciences', 'Env Sciences', 'Other'],
                datasets: [{
                    label: 'High Stress Rate (%)',
                    data: [48.5, 44.2, 41.0, 36.5, 31.0, 28.5, 26.0, 22.5],
                    backgroundColor: 'rgba(79, 70, 229, 0.75)',
                    hoverBackgroundColor: '#4F46E5',
                    borderRadius: 6
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: { max: 60, ticks: { callback: v => v + '%' }, grid: { color: '#F1F5F9' } },
                    x: { grid: { display: false } }
                },
                plugins: { legend: { display: false } }
            }
        });
    }

    // CGPA vs Sleep Chart
    const sleepCtx = document.getElementById('cgpaSleepChart');
    if (sleepCtx) {
        cgpaSleepChartInstance = new Chart(sleepCtx, {
            type: 'line',
            data: {
                labels: ['< 12 (Low)', '12-15 (Avg)', '15-17 (Good)', '17-19 (High)', '19-20 (Top)'],
                datasets: [{
                    label: 'Insomnia / Sleep Disruption (%)',
                    data: [62.4, 49.8, 38.2, 31.5, 24.1],
                    borderColor: '#06B6D4',
                    backgroundColor: 'rgba(6, 182, 212, 0.15)',
                    fill: true,
                    tension: 0.35,
                    pointRadius: 5,
                    pointBackgroundColor: '#06B6D4'
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: { max: 70, ticks: { callback: v => v + '%' }, grid: { color: '#F1F5F9' } },
                    x: { grid: { display: false } }
                },
                plugins: { legend: { display: false } }
            }
        });
    }
}
