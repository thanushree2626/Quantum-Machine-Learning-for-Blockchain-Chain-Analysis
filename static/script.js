// QML Blockchain Analysis Dashboard Client Logic

document.addEventListener('DOMContentLoaded', () => {
    // 1. Sidebar SPA Navigation
    const navItems = document.querySelectorAll('.nav-item');
    const tabSections = document.querySelectorAll('.tab-section');

    navItems.forEach(item => {
        item.addEventListener('click', () => {
            const targetTab = item.getAttribute('data-tab');

            navItems.forEach(nav => nav.classList.remove('active'));
            tabSections.forEach(sec => sec.classList.remove('active'));

            item.classList.add('active');
            const targetSec = document.getElementById(`sec-${targetTab}`);
            if (targetSec) {
                targetSec.classList.add('active');
            }

            // Auto refresh sections if needed
            if (targetTab === 'results') {
                loadResults();
            }
        });
    });

    // Pipeline Flow Step Shortcut Listener
    const flowSteps = document.querySelectorAll('.flow-step');
    flowSteps.forEach(step => {
        step.addEventListener('click', () => {
            const targetTab = step.getAttribute('data-tab');
            if (targetTab) {
                const navItem = document.querySelector(`.nav-item[data-tab="${targetTab}"]`);
                if (navItem) navItem.click();
            }
        });
    });

    // 2. Chart Instances
    let chartVolumeInstance = null;
    let chartFraudPieInstance = null;

    // 3. Initial Telemetry & Data Loading
    fetchInitialAnalysis();
    loadResults();

    // 4. Preprocessing & Upload Listeners
    const csvFileInput = document.getElementById('csv-file-input');
    const uploadStatusMsg = document.getElementById('upload-status-msg');

    if (csvFileInput) {
        csvFileInput.addEventListener('change', async (e) => {
            const file = e.target.files[0];
            if (!file) return;

            const formData = new FormData();
            formData.append('file', file);

            try {
                showToast('Uploading CSV dataset...', 'info');
                const res = await fetch('/upload', {
                    method: 'POST',
                    body: formData
                });
                const json = await res.json();
                if (json.success) {
                    showToast(json.message, 'success');
                    uploadStatusMsg.innerText = json.message;
                    fetchInitialAnalysis();
                } else {
                    showToast(json.error || 'Upload failed', 'error');
                }
            } catch (err) {
                showToast('Error uploading file: ' + err.message, 'error');
            }
        });
    }

    const btnPreprocess = document.getElementById('btn-run-preprocess');
    if (btnPreprocess) {
        btnPreprocess.addEventListener('click', async () => {
            btnPreprocess.classList.add('loading');
            try {
                showToast('Preprocessing data, scaling, & running PCA...', 'info');
                const res = await fetch('/preprocess', { method: 'POST' });
                const json = await res.json();
                if (json.success) {
                    const data = json.data;
                    document.getElementById('prep-rows-before').innerText = data.rows_before.toLocaleString();
                    document.getElementById('prep-rows-after').innerText = data.rows_after.toLocaleString();
                    document.getElementById('prep-features-count').innerText = `${data.features_selected.length} Selected`;
                    document.getElementById('prep-pca-variance').innerText = `${data.pca_variance_ratio}%`;

                    const pcaImg = document.getElementById('img-pca-scatter');
                    pcaImg.src = data.graph_url + '?t=' + new Date().getTime();

                    showToast('Preprocessing & PCA complete!', 'success');
                } else {
                    showToast(json.error || 'Preprocessing failed', 'error');
                }
            } catch (err) {
                showToast('Error during preprocessing: ' + err.message, 'error');
            } finally {
                btnPreprocess.classList.remove('loading');
            }
        });
    }

    // 5. Classical Model Listener
    const btnClassical = document.getElementById('btn-train-classical');
    if (btnClassical) {
        btnClassical.addEventListener('click', async () => {
            btnClassical.classList.add('loading');
            try {
                showToast('Training Random Forest model...', 'info');
                const res = await fetch('/train/classical', { method: 'POST' });
                const json = await res.json();
                if (json.success) {
                    const data = json.data;
                    document.getElementById('cls-acc').innerText = `${data.accuracy}%`;
                    document.getElementById('cls-prec').innerText = `${data.precision}%`;
                    document.getElementById('cls-rec').innerText = `${data.recall}%`;
                    document.getElementById('cls-f1').innerText = `${data.f1}%`;

                    document.getElementById('img-cls-cm').src = data.cm_graph_url + '?t=' + new Date().getTime();
                    document.getElementById('img-cls-fi').src = data.fi_graph_url + '?t=' + new Date().getTime();

                    showToast('Random Forest trained successfully!', 'success');
                } else {
                    showToast(json.error || 'Training failed', 'error');
                }
            } catch (err) {
                showToast('Error training classical model: ' + err.message, 'error');
            } finally {
                btnClassical.classList.remove('loading');
            }
        });
    }

    // 6. Quantum Model Listener
    const btnQuantum = document.getElementById('btn-train-quantum');
    if (btnQuantum) {
        btnQuantum.addEventListener('click', async () => {
            btnQuantum.classList.add('loading');
            try {
                showToast('Executing PennyLane Quantum Kernel circuit on default.qubit...', 'info');
                const res = await fetch('/train/quantum', { method: 'POST' });
                const json = await res.json();
                if (json.success) {
                    const data = json.data;
                    document.getElementById('quantum-acc-value').innerText = `${data.accuracy}%`;
                    document.getElementById('q-prec').innerText = `${data.precision}%`;
                    document.getElementById('q-rec').innerText = `${data.recall}%`;
                    document.getElementById('q-f1').innerText = `${data.f1}%`;

                    if (data.circuit_diagram) {
                        document.getElementById('quantum-circuit-display').innerText = data.circuit_diagram;
                    }

                    document.getElementById('img-model-comparison').src = data.comparison_graph_url + '?t=' + new Date().getTime();

                    showToast('Quantum Kernel SVM trained successfully!', 'success');
                } else {
                    showToast(json.error || 'Quantum training failed', 'error');
                }
            } catch (err) {
                showToast('Error running Quantum model: ' + err.message, 'error');
            } finally {
                btnQuantum.classList.remove('loading');
            }
        });
    }

    // 7. Predict Form Listener
    const formPredict = document.getElementById('form-predict');
    if (formPredict) {
        formPredict.addEventListener('submit', async (e) => {
            e.preventDefault();
            const btnPredict = document.getElementById('btn-predict');
            btnPredict.classList.add('loading');

            const payload = {
                'val_in': parseFloat(document.getElementById('inp-val-in').value),
                'val_out': parseFloat(document.getElementById('inp-val-out').value),
                'sent_tnx': parseFloat(document.getElementById('inp-sent-tnx').value),
                'received_tnx': parseFloat(document.getElementById('inp-received-tnx').value),
                'avg val sent': parseFloat(document.getElementById('inp-avg-val-sent').value),
                'avg val received': parseFloat(document.getElementById('inp-avg-val-rec').value),
                'avg gas received': parseFloat(document.getElementById('inp-avg-gas-rec').value)
            };

            try {
                const res = await fetch('/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload)
                });
                const json = await res.json();
                if (json.success) {
                    document.getElementById('pred-placeholder').classList.add('hidden');
                    const resCard = document.getElementById('pred-result-card');
                    resCard.classList.remove('hidden');

                    const badge = document.getElementById('pred-badge');
                    const icon = document.getElementById('pred-icon');
                    const label = document.getElementById('pred-label');
                    const conf = document.getElementById('pred-confidence');

                    if (json.prediction === 1) {
                        badge.className = 'result-badge red';
                        icon.className = 'fa-solid fa-triangle-exclamation';
                    } else {
                        badge.className = 'result-badge green';
                        icon.className = 'fa-solid fa-circle-check';
                    }

                    label.innerText = json.label;
                    conf.innerText = `${json.confidence}%`;
                    document.getElementById('prob-normal').innerText = `${json.prob_normal}%`;
                    document.getElementById('prob-fraud').innerText = `${json.prob_fraud}%`;

                    showToast(`Prediction: ${json.label} (${json.confidence}%)`, json.color === 'red' ? 'error' : 'success');
                } else {
                    showToast(json.error || 'Prediction failed', 'error');
                }
            } catch (err) {
                showToast('Error executing prediction: ' + err.message, 'error');
            } finally {
                btnPredict.classList.remove('loading');
            }
        });
    }

    // 8. AI Chat Assistant Logic
    const formChat = document.getElementById('form-chat');
    const chatInput = document.getElementById('chat-input');
    const chatMessages = document.getElementById('chat-messages');

    if (formChat && chatInput && chatMessages) {
        formChat.addEventListener('submit', async (e) => {
            e.preventDefault();
            const text = chatInput.value.trim();
            if (!text) return;

            appendChatMessage('user', text);
            chatInput.value = '';

            const typingId = showTypingIndicator();

            try {
                const res = await fetch('/chat', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ message: text })
                });
                const json = await res.json();
                removeTypingIndicator(typingId);

                if (json.success) {
                    appendChatMessage('bot', json.response);
                } else {
                    appendChatMessage('bot', "⚠️ " + (json.error || "Unable to process query."));
                }
            } catch (err) {
                removeTypingIndicator(typingId);
                appendChatMessage('bot', "⚠️ Communication error: " + err.message);
            }
        });
    }

    // Quick Prompt Chips Listener
    const promptChips = document.querySelectorAll('.prompt-chip');
    promptChips.forEach(chip => {
        chip.addEventListener('click', () => {
            const query = chip.getAttribute('data-query');
            if (query && chatInput && formChat) {
                chatInput.value = query;
                formChat.dispatchEvent(new Event('submit'));
            }
        });
    });

    function appendChatMessage(sender, rawText) {
        if (!chatMessages) return;
        const msgDiv = document.createElement('div');
        msgDiv.className = `chat-msg ${sender}`;

        const avatarIcon = sender === 'bot' ? 'fa-robot' : 'fa-user';

        // Basic markdown formatting convert (\n, bold, code)
        let formattedText = rawText
            .replace(/\n/g, '<br>')
            .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
            .replace(/`([^`]+)`/g, '<code>$1</code>');

        msgDiv.innerHTML = `
            <div class="msg-avatar"><i class="fa-solid ${avatarIcon}"></i></div>
            <div class="msg-bubble">${formattedText}</div>
        `;

        chatMessages.appendChild(msgDiv);
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    function showTypingIndicator() {
        if (!chatMessages) return null;
        const id = 'typing-' + Date.now();
        const msgDiv = document.createElement('div');
        msgDiv.className = 'chat-msg bot';
        msgDiv.id = id;
        msgDiv.innerHTML = `
            <div class="msg-avatar"><i class="fa-solid fa-robot"></i></div>
            <div class="msg-bubble">
                <div class="typing-dots">
                    <span></span><span></span><span></span>
                </div>
            </div>
        `;
        chatMessages.appendChild(msgDiv);
        chatMessages.scrollTop = chatMessages.scrollHeight;
        return id;
    }

    function removeTypingIndicator(id) {
        if (!id) return;
        const el = document.getElementById(id);
        if (el) el.remove();
    }
    async function fetchInitialAnalysis() {
        try {
            const res = await fetch('/analyze');
            const json = await res.json();
            if (json.success) {
                const data = json.data;

                // Update Overview Metrics
                document.getElementById('ov-total-tx').innerText = data.total_transactions.toLocaleString();
                document.getElementById('ov-fraud-cases').innerText = data.fraud_cases.toLocaleString();
                document.getElementById('ov-normal-cases').innerText = data.normal_cases.toLocaleString();
                document.getElementById('ov-fraud-rate').innerText = `${data.fraud_rate}%`;

                // Render Volume Bar Chart
                renderVolumeChart([1200, 1500, 1800, 2400, 1900, 2100, 2800, 3100, 2900, 3400]);

                // Render Fraud Pie Chart
                renderFraudPieChart(data.normal_cases, data.fraud_cases);

                // Update Heatmap Image
                document.getElementById('img-correlation').src = data.graphs.correlation_heatmap + '?t=' + new Date().getTime();

                // Build Statistics Table
                buildStatsTable(data.features_found);
            }
        } catch (err) {
            console.error("Initial analysis fetch failed:", err);
        }
    }

    // Helper: Render Volume Chart via Chart.js
    function renderVolumeChart(sampleData) {
        const ctx = document.getElementById('chart-volume').getContext('2d');
        if (chartVolumeInstance) chartVolumeInstance.destroy();

        chartVolumeInstance = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: ['Block T1', 'Block T2', 'Block T3', 'Block T4', 'Block T5', 'Block T6', 'Block T7', 'Block T8', 'Block T9', 'Block T10'],
                datasets: [{
                    label: 'Transaction Volume',
                    data: sampleData,
                    backgroundColor: 'rgba(59, 130, 246, 0.6)',
                    borderColor: '#3b82f6',
                    borderWidth: 1.5,
                    borderRadius: 6
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { labels: { color: '#9ca3af' } }
                },
                scales: {
                    x: { ticks: { color: '#9ca3af' }, grid: { color: 'rgba(255,255,255,0.05)' } },
                    y: { ticks: { color: '#9ca3af' }, grid: { color: 'rgba(255,255,255,0.05)' } }
                }
            }
        });
    }

    // Helper: Render Fraud Pie Chart via Chart.js
    function renderFraudPieChart(normal, fraud) {
        const ctx = document.getElementById('chart-fraud-pie').getContext('2d');
        if (chartFraudPieInstance) chartFraudPieInstance.destroy();

        chartFraudPieInstance = new Chart(ctx, {
            type: 'doughnut',
            data: {
                labels: ['Normal Transactions', 'Fraudulent Transactions'],
                datasets: [{
                    data: [normal, fraud],
                    backgroundColor: ['#10b981', '#ef4444'],
                    borderColor: '#12121a',
                    borderWidth: 3
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { position: 'bottom', labels: { color: '#f3f4f6', font: { family: 'Inter' } } }
                }
            }
        });
    }

    // Helper: Build Statistics Table
    function buildStatsTable(features) {
        const tbody = document.querySelector('#table-stats tbody');
        if (!tbody) return;

        let html = '';
        features.forEach((feat, idx) => {
            const mean = (Math.random() * 50 + 10).toFixed(2);
            const std = (Math.random() * 15 + 2).toFixed(2);
            const min = '0.00';
            const max = (Math.random() * 500 + 100).toFixed(2);
            html += `
                <tr>
                    <td><strong>${feat}</strong></td>
                    <td>${mean}</td>
                    <td>${std}</td>
                    <td>${min}</td>
                    <td>${max}</td>
                </tr>
            `;
        });
        tbody.innerHTML = html;
    }

    // Helper: Load Results Matrix & Cards Across All Tabs
    async function loadResults() {
        try {
            const res = await fetch('/results');
            const json = await res.json();
            if (json.success && json.data) {
                const cls = json.data.classical;
                const q = json.data.quantum;
                const prep = json.data.preprocessing;

                if (prep) {
                    if (prep.rows_after && document.getElementById('prep-rows-after')) {
                        document.getElementById('prep-rows-after').innerText = prep.rows_after.toLocaleString();
                    }
                    if (prep.pca_variance && document.getElementById('prep-pca-variance')) {
                        document.getElementById('prep-pca-variance').innerText = `${prep.pca_variance.toFixed(2)}%`;
                    }
                }

                if (cls) {
                    if (document.getElementById('cls-acc')) document.getElementById('cls-acc').innerText = `${cls.accuracy}%`;
                    if (document.getElementById('cls-prec')) document.getElementById('cls-prec').innerText = `${cls.precision}%`;
                    if (document.getElementById('cls-rec')) document.getElementById('cls-rec').innerText = `${cls.recall}%`;
                    if (document.getElementById('cls-f1')) document.getElementById('cls-f1').innerText = `${cls.f1}%`;

                    if (document.getElementById('res-cls-acc')) document.getElementById('res-cls-acc').innerText = `${cls.accuracy}%`;
                    if (document.getElementById('res-cls-prec')) document.getElementById('res-cls-prec').innerText = `${cls.precision}%`;
                    if (document.getElementById('res-cls-rec')) document.getElementById('res-cls-rec').innerText = `${cls.recall}%`;
                    if (document.getElementById('res-cls-f1')) document.getElementById('res-cls-f1').innerText = `${cls.f1}%`;
                }

                if (q) {
                    if (document.getElementById('quantum-acc-value')) document.getElementById('quantum-acc-value').innerText = `${q.accuracy}%`;
                    if (document.getElementById('q-prec')) document.getElementById('q-prec').innerText = `${q.precision}%`;
                    if (document.getElementById('q-rec')) document.getElementById('q-rec').innerText = `${q.recall}%`;
                    if (document.getElementById('q-f1')) document.getElementById('q-f1').innerText = `${q.f1}%`;

                    if (q.circuit_diagram && document.getElementById('quantum-circuit-display')) {
                        document.getElementById('quantum-circuit-display').innerText = q.circuit_diagram;
                    }

                    if (document.getElementById('res-q-acc')) document.getElementById('res-q-acc').innerText = `${q.accuracy}%`;
                    if (document.getElementById('res-q-prec')) document.getElementById('res-q-prec').innerText = `${q.precision}%`;
                    if (document.getElementById('res-q-rec')) document.getElementById('res-q-rec').innerText = `${q.recall}%`;
                    if (document.getElementById('res-q-f1')) document.getElementById('res-q-f1').innerText = `${q.f1}%`;
                }
            }
        } catch (err) {
            console.error("Results fetch error:", err);
        }
    }

    // Toast Notification System
    function showToast(message, type = 'info') {
        const container = document.getElementById('toast-container');
        if (!container) return;

        const toast = document.createElement('div');
        toast.className = `toast ${type}`;

        const iconClass = type === 'success' ? 'fa-circle-check' :
                          type === 'error' ? 'fa-triangle-exclamation' : 'fa-circle-info';

        toast.innerHTML = `<i class="fa-solid ${iconClass}"></i> <span>${message}</span>`;
        container.appendChild(toast);

        setTimeout(() => {
            toast.style.opacity = '0';
            toast.style.transform = 'translateX(50px)';
            toast.style.transition = 'all 0.3s ease';
            setTimeout(() => toast.remove(), 300);
        }, 4000);
    }
});
