// ==========================================
// AUTHENTICATED DASHBOARD API REQUESTS
// ==========================================

async function authenticatedFetch(url, options = {}) {

    const target = new URL(
        url,
        window.location.href
    );

    if (target.origin !== window.location.origin) {

        throw new Error(
            "External API requests are not allowed."
        );

    }

    const method = (
        options.method || "GET"
    ).toUpperCase();

    const headers = new Headers(
        options.headers || {}
    );

    const protectedMethods = [
        "POST",
        "PUT",
        "PATCH",
        "DELETE"
    ];

    if (protectedMethods.includes(method)) {

        const tokenResponse = await fetch(
            "/api/auth/csrf",
            {
                credentials: "same-origin",
                cache: "no-store"
            }
        );

        if (!tokenResponse.ok) {

            throw new Error(
                "Unable to obtain security token."
            );

        }

        const tokenData = await tokenResponse.json();

        if (!tokenData.csrf_token) {

            throw new Error(
                "Security token is missing."
            );

        }

        headers.set(
            "X-CSRF-Token",
            tokenData.csrf_token
        );

    }

    const response = await fetch(target.href, {

        ...options,

        headers: headers,

        credentials: "same-origin"

    });

    if (response.status === 401) {

        window.location.replace("/login");

        throw new Error(
            "Session expired. Please sign in again."
        );

    }

    return response;

}

// ==========================================
// END OF AUTHENTICATED API REQUESTS
// ==========================================
"use strict";

// ==========================================
// NIDS DASHBOARD - FRONTEND JAVASCRIPT
// ==========================================

const API = {
    health: "/api/health",
    overview: "/api/overview",
    metrics: "/api/metrics",
    traffic: "/api/traffic",
    explain: "/api/explain",
    comparison: "/api/model-comparison",
    predict: "/api/predict"
};

let trafficChart = null;
let categoryChart = null;
let comparisonChart = null;
let importanceChart = null;

let trafficPage = 1;
const trafficPageSize = 10;
let trafficRows = [];
let predictionHistory = [];

// ==========================================
// HELPER FUNCTIONS
// ==========================================

function byId(id) {
    return document.getElementById(id);
}

function formatNumber(value) {
    const number = Number(value);

    return Number.isFinite(number)
        ? Math.round(number).toLocaleString("en-IN")
        : "--";
}

function formatPercent(value) {
    const number = Number(value);

    return Number.isFinite(number)
        ? `${number.toFixed(2)}%`
        : "--";
}

function escapeHTML(value) {
    return String(value ?? "").replace(/[&<>"']/g, character => {
        const replacements = {
            "&": "&amp;",
            "<": "&lt;",
            ">": "&gt;",
            '"': "&quot;",
            "'": "&#39;"
        };

        return replacements[character];
    });
}

async function getJSON(url, options = {}) {
    const response = await authenticatedFetch(url, {
        ...options,
        headers: {
            Accept: "application/json",
            ...(options.headers || {})
        }
    });

    if (!response.ok) {
        throw new Error(
            `Request failed: ${url} (${response.status})`
        );
    }

    const data = await response.json();

    if (data && data.status === "error") {
        throw new Error(data.message || "API returned an error.");
    }

    return data;
}

function setText(id, value) {
    const element = byId(id);

    if (element) {
        element.textContent = value;
    }
}

function showAlert(message, type = "error") {
    let box = byId("alert-box");

    if (!box) {
        box = document.createElement("div");
        box.id = "alert-box";
        box.setAttribute("role", "alert");
        box.style.padding = "12px";
        box.style.margin = "12px 0";
        box.style.borderRadius = "8px";

        const main = document.querySelector("main") ||
            document.querySelector(".main-content") ||
            document.body;

        main.prepend(box);
    }

    box.textContent = message;
    box.dataset.type = type;
    box.style.color = type === "success" ? "#37d6a0" : "#ff657d";
    box.classList.remove("hidden");
}

function hideAlert() {
    const box = byId("alert-box");

    if (box) {
        box.textContent = "";
        box.classList.add("hidden");
    }
}

function updateServerStatus(message, connected = false) {
    const status = byId("server-status");

    if (status) {
        status.textContent = message;
        status.dataset.connected = String(connected);
    }
}

function destroyChart(chart) {
    if (chart) {
        chart.destroy();
    }
}

// ==========================================
// CHART.JS
// ==========================================

function ensureChartJS() {
    if (window.Chart) {
        return Promise.resolve(window.Chart);
    }

    if (window.__nidsChartLoading) {
        return window.__nidsChartLoading;
    }

    window.__nidsChartLoading = new Promise((resolve, reject) => {
        const script = document.createElement("script");

        script.src =
            "https://cdn.jsdelivr.net/npm/chart.js@4.4.8/dist/chart.umd.min.js";

        script.onload = () => {
            if (window.Chart) {
                resolve(window.Chart);
            } else {
                window.__nidsChartLoading = null;
                reject(new Error("Chart.js could not initialize."));
            }
        };

        script.onerror = () => {
            window.__nidsChartLoading = null;

            reject(
                new Error(
                    "Chart.js could not load. Check your internet connection."
                )
            );
        };

        document.head.appendChild(script);
    });

    return window.__nidsChartLoading;
}

function showChartNote(canvasId, message) {
    const canvas = byId(canvasId);

    if (!canvas || !canvas.parentElement) {
        return;
    }

    let note = canvas.parentElement.querySelector(".chart-error-note");

    if (!note) {
        note = document.createElement("p");
        note.className = "chart-error-note";
        note.style.color = "#ffb86b";
        note.style.fontSize = "13px";

        canvas.parentElement.appendChild(note);
    }

    note.textContent = message;
}

function normalizePercentage(value) {
    const number = Number(value);

    if (!Number.isFinite(number)) {
        return NaN;
    }

    return number >= 0 && number <= 1
        ? number * 100
        : number;
}

// ==========================================
// OVERVIEW CARDS
// ==========================================


async function loadOverview(datasetId = selectedDatasetId) {

    const requestId = datasetSelectionRequestId;

    const data = await getJSON(
        `${API.overview}?dataset=${encodeURIComponent(datasetId)}`
    );

    if (
        requestId !== datasetSelectionRequestId ||
        datasetId !== selectedDatasetId
    ) {
        return null;
    }

    setText("total-records", formatNumber(data.total_records));

    setText("normal-count", formatNumber(data.normal_count));

    setText(
        "normal-percent",
        `${Number(data.normal_percentage).toFixed(
    datasetId === "bot_iot" ? 4 : 2
)}% of total traffic`
    );

    setText("attack-count", formatNumber(data.attack_count));

    setText(
        "attack-percent",
        `${Number(data.attack_percentage).toFixed(
    datasetId === "bot_iot" ? 4 : 2
)}% of total traffic`
    );

    setText("feature-count", formatNumber(data.feature_count));

    const badge = document.querySelector(".badge");

    if (badge && data.dataset) {
        badge.textContent = `${data.dataset} DATASET`;
    }

    return data;
}

// ==========================================
// ATTACK CATEGORY DATA
// ==========================================

function getCategoryData(data) {
    const categories =
        data.attack_categories ??
        data.categories ??
        data.category_counts ??
        data.distribution ??
        data.summary?.attack_categories ??
        {};

    if (Array.isArray(categories)) {
        const labels = [];
        const values = [];

        categories.forEach(item => {
            labels.push(
                String(
                    item.category ??
                    item.attack_cat ??
                    item.label ??
                    item.name ??
                    "Unknown"
                )
            );

            values.push(
                Number(item.count ?? item.total ?? item.value ?? 0)
            );
        });

        return { labels, values };
    }

    if (categories && typeof categories === "object") {
        return {
            labels: Object.keys(categories),
            values: Object.values(categories).map(value => Number(value) || 0)
        };
    }

    return { labels: [], values: [] };
}

// ==========================================
// TRAFFIC DISTRIBUTION CHART
// ==========================================

 /*{
    await ensureChartJS();

    const overview = await getJSON(API.overview);

    const normal = Numbeasync function loadTrafficCharts()r(overview.normal_count || 0);
    const attack = Number(overview.attack_count || 0); CHANGED*/


async function loadTrafficCharts(
    datasetId = selectedDatasetId
) {

    const requestId = datasetSelectionRequestId;

    await ensureChartJS();

    const categoryURL =
        datasetId === "bot_iot"
            ? "/api/datasets/bot_iot/categories"
            : API.traffic;

    const [overview, trafficData] = await Promise.all([
        getJSON(
            `${API.overview}?dataset=${encodeURIComponent(datasetId)}`
        ),
        getJSON(categoryURL)
    ]);

    if (
        requestId !== datasetSelectionRequestId ||
        datasetId !== selectedDatasetId
    ) {
        return;
    }   

    const normal = Number(overview.normal_count || 0);
    const attack = Number(overview.attack_count || 0);

    const trafficCanvas = byId("traffic-chart");

    if (trafficCanvas) {
        destroyChart(trafficChart);

        trafficChart = new window.Chart(trafficCanvas, {
            type: "doughnut",

            data: {
                labels: ["Normal Traffic", "Attack Traffic"],

                datasets: [{
                    data: [normal, attack],

                    backgroundColor: [
                        "#37d6a0",
                        "#ff657d"
                    ],

                    borderColor: [
                        "#101725",
                        "#101725"
                    ],

                    borderWidth: 3,
                    hoverOffset: 8
                }]
            },

            options: {
                responsive: true,
                maintainAspectRatio: false,

                plugins: {
                    legend: {
                        position: "bottom",

                        labels: {
                            color: "#edf3ff",
                            padding: 18
                        }
                    },

                    tooltip: {
                        callbacks: {
                            label(context) {
                                const value = Number(context.raw || 0);

                                const total =
                                    context.dataset.data.reduce(
                                        (sum, item) => sum + Number(item || 0),
                                        0
                                    );

                                const percentage = total
                                    ? (value / total * 100).toFixed(2)
                                    : "0.00";

                                return `${context.label}: ${value.toLocaleString()} (${percentage}%)`;
                            }
                        }
                    }
                }
            }
        });
    }

    const categoryData = getCategoryData(trafficData);

    const categoryCanvas = byId("category-chart");

    if (!categoryCanvas) {
        return;
    }

    destroyChart(categoryChart);

    if (!categoryData.labels.length) {
        showChartNote(
            "category-chart",
            "Attack category data is not available from the API."
        );

        return;
    }

    categoryChart = new window.Chart(categoryCanvas, {
        type: "bar",

        data: {
            labels: categoryData.labels,

            datasets: [{
                label: "Traffic Records",
                data: categoryData.values,
                backgroundColor: "#55a7ff",
                borderRadius: 5
            }]
        },

        options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,

            plugins: {
                legend: {
                    display: false
                }
            },

            scales: {
                x: {
                    beginAtZero: true,

                    ticks: {
                        color: "#8c9ab0"
                    },

                    grid: {
                        color: "#222e40"
                    }
                },

                y: {
                    ticks: {
                        color: "#edf3ff"
                    },

                    grid: {
                        display: false
                    }
                }
            }
        }
    });
}

// ==========================================
// MODEL PERFORMANCE
// ==========================================

function renderConfusionMatrix(matrix) {
    const container = byId("confusion-matrix");

    if (!container) {
        return;
    }

    if (
        !Array.isArray(matrix) ||
        matrix.length < 2 ||
        !Array.isArray(matrix[0]) ||
        !Array.isArray(matrix[1]) ||
        matrix[0].length < 2 ||
        matrix[1].length < 2
    ) {
        container.textContent = "Confusion matrix data is unavailable.";
        return;
    }

    container.innerHTML = `
        <div class="table-wrapper">
            <table class="data-table confusion-table">
                <thead>
                    <tr>
                        <th>Actual / Predicted</th>
                        <th>Normal</th>
                        <th>Attack</th>
                    </tr>
                </thead>

                <tbody>
                    <tr>
                        <th>Normal</th>
                        <td>${formatNumber(matrix[0][0])}</td>
                        <td>${formatNumber(matrix[0][1])}</td>
                    </tr>

                    <tr>
                        <th>Attack</th>
                        <td>${formatNumber(matrix[1][0])}</td>
                        <td>${formatNumber(matrix[1][1])}</td>
                    </tr>
                </tbody>
            </table>
        </div>
    `;
}

function renderClassificationReport(report) {
    const container = byId("classification-report-body");

    if (!container) {
        return;
    }

    if (!report || typeof report !== "object") {
        container.innerHTML =
            '<tr><td colspan="5">Classification report unavailable.</td></tr>';

        return;
    }

    const rows = Object.entries(report)
        .filter(([, values]) =>
            values &&
            typeof values === "object" &&
            (
                "precision" in values ||
                "recall" in values ||
                "f1-score" in values ||
                "f1_score" in values
            )
        )
        .map(([name, values]) => {
            const precision = normalizePercentage(values.precision);
            const recall = normalizePercentage(values.recall);

            const f1 = normalizePercentage(
                values["f1-score"] ?? values.f1_score
            );

            return `
                <tr>
                    <td>${escapeHTML(name)}</td>
                    <td>${formatPercent(precision)}</td>
                    <td>${formatPercent(recall)}</td>
                    <td>${formatPercent(f1)}</td>
                    <td>${formatNumber(values.support)}</td>
                </tr>
            `;
        });

    container.innerHTML = rows.length
        ? rows.join("")
        : '<tr><td colspan="5">No classification metrics available.</td></tr>';
}


async function loadMetrics(datasetId = selectedDatasetId) {

    const requestId = datasetSelectionRequestId;

    const button = byId("metrics-btn");

    if (button) {
        button.disabled = true;
        button.textContent = "Loading Metrics...";
    }

    try {

        const data = await getJSON(
            `${API.metrics}?dataset=${encodeURIComponent(datasetId)}`
        );

        if (
            requestId !== datasetSelectionRequestId ||
            datasetId !== selectedDatasetId
        ) {
            return null;
        }

        const isBot = datasetId === "bot_iot";

        const datasetName = isBot
            ? "BoT-IoT"
            : "UNSW-NB15";

        function metricPercent(value) {

            const number = Number(value);

            if (!Number.isFinite(number)) {
                return "N/A";
            }

            return isBot
                ? `${(number * 100).toFixed(4)}%`
                : `${number.toFixed(2)}%`;
        }

        setText(
            "metric-accuracy",
            metricPercent(data.accuracy)
        );

        setText(
            "metric-precision",
            metricPercent(data.precision)
        );

        setText(
            "metric-recall",
            metricPercent(data.recall)
        );

        setText(
            "metric-f1",
            metricPercent(data.f1_score ?? data.f1)
        );

        renderConfusionMatrix(data.confusion_matrix);

        renderClassificationReport(
            data.classification_report
        );

        const balancedAccuracy =
            data.balanced_accuracy ??
            data.classification_report?.["macro avg"]?.recall;

        const macroF1 =
            data.macro_f1 ??
            data.classification_report?.["macro avg"]?.["f1-score"];

        const extraPercent = value =>
            value == null
                ? "N/A"
                : `${(Number(value) * 100).toFixed(4)}%`;

        setText(
            "metrics-note",
            `${datasetName} | Binary Random Forest | ` +
            `Balanced Accuracy: ${extraPercent(balancedAccuracy)} | ` +
            `Macro F1: ${extraPercent(macroF1)}. ` +
            (data.note || "Metrics based on the test dataset.")
        );

        return data;

    } finally {

        if (button) {
            button.disabled = false;
            button.textContent = "Calculate Metrics";
        }
    }
}


        

// ==========================================
// EXPLAINABLE AI
// ==========================================

async function loadExplanation() {

    const datasetId = selectedDatasetId;
    const requestId = datasetSelectionRequestId;

    const data = await getJSON(
        `${API.explain}?dataset=${encodeURIComponent(datasetId)}`
    );

    if (
        datasetId !== selectedDatasetId ||
        requestId !== datasetSelectionRequestId
    ) {
        return;
    }

    const container = byId("explanation-container");

    const raw =
        data.feature_importance ??
        data.importances ??
        data.features ??
        data.top_features ??
        [];

    const items = Array.isArray(raw)
        ? raw
        : Object.entries(raw).map(([feature, importance]) => ({
            feature,
            importance
        }));

    const normalized = items.map(item => ({
        feature: item.feature ?? item.name ?? item[0] ?? "Feature",

        importance: Number(
            item.importance ?? item.value ?? item[1] ?? 0
        )
    })).sort((a, b) => b.importance - a.importance);

    if (container) {
        if (!normalized.length) {
            container.textContent =
                "Feature importance data is not available.";

        } else {
            container.innerHTML = `
                <div class="table-wrapper">
                    <table class="data-table">
                        <thead>
                            <tr>
                                <th>Feature</th>
                                <th>Importance</th>
                            </tr>
                        </thead>

                        <tbody>
                            ${normalized.slice(0, 15).map(item => `
                                <tr>
                                    <td>${escapeHTML(item.feature)}</td>
                                    <td>${item.importance.toFixed(5)}</td>
                                </tr>
                            `).join("")}
                        </tbody>
                    </table>
                </div>
            `;
        }
    }

    const canvas = byId("importance-chart");

    if (canvas && normalized.length) {
        await ensureChartJS();

        destroyChart(importanceChart);

        importanceChart = new window.Chart(canvas, {
            type: "bar",

            data: {
                labels: normalized.slice(0, 12).map(item => item.feature),

                datasets: [{
                    label: "Feature Importance",

                    data: normalized.slice(0, 12).map(
                        item => item.importance
                    ),

                    backgroundColor: "#a78bfa"
                }]
            },

            options: {
                indexAxis: "y",
                responsive: true,
                maintainAspectRatio: false,

                plugins: {
                    legend: {
                        display: false
                    }
                },

                scales: {
                    x: {
                        beginAtZero: true,

                        ticks: {
                            color: "#8c9ab0"
                        }
                    },

                    y: {
                        ticks: {
                            color: "#edf3ff"
                        }
                    }
                }
            }
        });
    }

    setText(
        "explain-note",
        data.note ||
        "Feature importance indicates which input features influence model predictions. It does not prove causation."
    );
}

// ==========================================
// MODEL COMPARISON
// ==========================================

let comparisonRequestId = 0;

async function loadModelComparison() {

    const requestId = ++comparisonRequestId;

    const datasetId = selectedDatasetId;

    const isBot = datasetId === "bot_iot";

    const datasetName = isBot
        ? "BoT-IoT"
        : "UNSW-NB15";

    const selector = byId("comparison-task");

    const container = byId(
        "model-comparison-container"
    );

    if (selector) {

        selector.disabled = !isBot;

        if (!isBot) {
            selector.value = "binary";
        }
    }

    const task = selector?.value || "binary";

    const isMulti = task === "multiclass";

    if (container) {
        container.textContent =
            "Loading model comparison...";
    }

    destroyChart(comparisonChart);
    comparisonChart = null;

    try {

        const data = await getJSON(
            `${API.comparison}?dataset=${encodeURIComponent(datasetId)}&task=${encodeURIComponent(task)}`
        );

        if (
            requestId !== comparisonRequestId ||
            datasetId !== selectedDatasetId
        ) {
            return;
        }

        const models = data.models || [];

        if (!models.length) {
            throw new Error(
                "Comparison results unavailable."
            );
        }

        const percent = value => {

            if (
                value == null ||
                !Number.isFinite(Number(value))
            ) {
                return "N/A";
            }

            return `${(Number(value) * 100).toFixed(isBot ? 4 : 2)}%`;
        };

        setText(
            "comparison-dataset-note",
            `${datasetName} | ${isMulti ? "Multiclass" : "Binary"} Classification | Test dataset evaluation`
        );

        if (container) {

            container.innerHTML = `
                <div class="table-wrapper">
                    <table class="data-table">

                        <thead>
                            <tr>
                                <th>Model</th>
                                <th>Accuracy</th>
                                <th>${isMulti ? "Macro Precision" : "Attack Precision"}</th>
                                <th>${isMulti ? "Macro Recall" : "Attack Recall"}</th>
                                <th>${isMulti ? "Macro F1" : "Attack F1"}</th>

                                ${isBot ? `
                                    <th>Balanced Accuracy</th>
                                    ${!isMulti ? "<th>Macro F1</th>" : ""}
                                    <th>Training Time (s)</th>
                                ` : ""}
                            </tr>
                        </thead>

                        <tbody>

                            ${models.map(model => `
                                <tr>
                                    <td>${escapeHTML(model.Model)}</td>

                                    <td>${percent(model.Accuracy)}</td>

                                    <td>${percent(
                                        model[isMulti
                                            ? "Macro Precision"
                                            : "Attack Precision"]
                                    )}</td>

                                    <td>${percent(
                                        model[isMulti
                                            ? "Macro Recall"
                                            : "Attack Recall"]
                                    )}</td>

                                    <td>${percent(
                                        model[isMulti
                                            ? "Macro F1"
                                            : "Attack F1"]
                                    )}</td>

                                    ${isBot ? `
                                        <td>${percent(model["Balanced Accuracy"])}</td>

                                        ${!isMulti
                                            ? `<td>${percent(model["Macro F1"])}</td>`
                                            : ""}

                                        <td>${Number(model["Training Time"]).toFixed(3)}</td>
                                    ` : ""}
                                </tr>
                            `).join("")}

                        </tbody>

                    </table>
                </div>
            `;
        }

        const canvas = byId(
            "model-comparison-chart"
        );

        if (canvas) {

            await ensureChartJS();

            if (
                requestId !== comparisonRequestId ||
                datasetId !== selectedDatasetId
            ) {
                return;
            }

            const datasets = [{
                label: "Accuracy (%)",
                data: models.map(
                    m => Number(m.Accuracy) * 100
                ),
                backgroundColor: "#55a7ff"
            }];

            if (isBot) {

                datasets.push({
                    label: "Macro F1 (%)",
                    data: models.map(
                        m => Number(m["Macro F1"]) * 100
                    ),
                    backgroundColor: "#a78bfa"
                });

                datasets.push({
                    label: "Balanced Accuracy (%)",
                    data: models.map(
                        m => Number(m["Balanced Accuracy"]) * 100
                    ),
                    backgroundColor: "#34d399"
                });
            }

            comparisonChart = new window.Chart(
                canvas,
                {
                    type: "bar",

                    data: {
                        labels: models.map(m => m.Model),
                        datasets: datasets
                    },

                    options: {
                        responsive: true,
                        maintainAspectRatio: false,

                        plugins: {
                            legend: {
                                labels: {
                                    color: "#cbd5e1"
                                }
                            }
                        },

                        scales: {
                            y: {
                                beginAtZero: true,
                                max: 100,
                                ticks: {
                                    color: "#94a3b8"
                                }
                            },

                            x: {
                                ticks: {
                                    color: "#94a3b8"
                                }
                            }
                        }
                    }
                }
            );
        }

    } catch (error) {

        if (requestId !== comparisonRequestId) {
            return;
        }

        if (container) {
            container.textContent =
                "Unable to load model comparison.";
        }

        console.error(error);
    }
}


// ==========================================
// INTRUSION DETECTION / PREDICTION
// ==========================================

async function handlePrediction(event) {
    event.preventDefault();

    const indexInput = byId("row-index");
    const resultContainer = byId("prediction-result");

    if (!indexInput || !resultContainer) {
        return;
    }

   
    const datasetId = selectedDatasetId;

    const datasetName = datasetId === "bot_iot"
        ? "BoT-IoT"
        : "UNSW-NB15";

    const totalRecords = datasetId === "bot_iot"
        ? 733705
        : 82332;

    const index = Number(indexInput.value);

    if (
        indexInput.value.trim() === "" ||
        !Number.isInteger(index) ||
        index < 0 ||
        index >= totalRecords
    ) {
        showAlert(
            `Enter a test record index between 0 and ${totalRecords - 1}.`
        );
        return;
    }
    hideAlert();

    resultContainer.textContent = "Analyzing network record...";

    try {
        const data = await getJSON(API.predict, {
            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
    index: index,
    dataset_id: datasetId
})
        });
                if (datasetId !== selectedDatasetId) {
            await loadUserHistory();
            return;
        }

        const prediction =
            data.prediction ??
            data.result?.prediction ??
            data.label ??
            "Unknown";

        const category =
            data.attack_category ??
            data.attack_cat ??
            data.category ??
            "Not provided";

        const confidenceValue =
            data.confidence_percentage ??
            data.confidence;

        let confidence = "Not provided";

        if (
            confidenceValue !== null &&
            confidenceValue !== undefined &&
            Number.isFinite(Number(confidenceValue))
        ) {
            confidence = formatPercent(
                normalizePercentage(confidenceValue)
            );
        }

        /*resultContainer.innerHTML = `
            <div class="prediction-summary">
                <h3>Prediction: ${escapeHTML(prediction)}</h3>

                <p>Test record index: ${formatNumber(index)}</p>

                <p>Attack category: ${escapeHTML(category)}</p>

                <p>Confidence: ${escapeHTML(confidence)}</p>
            </div>
        `;*/
        const severity = data.severity ?? "Unknown";

const severityColors = {
    Low: "#37d6a0",
    Medium: "#fbbf24",
    High: "#ff657d"
};

const severityColor =
    severityColors[severity] ?? "#94a3b8";

const actualLabel = data.actual_label ?? "Unknown";

const categoryConfidence =
    data.category_confidence_percentage != null
        ? formatPercent(data.category_confidence_percentage)
        : "Not available";

const isCorrect =
    String(prediction).toLowerCase() ===
    String(actualLabel).toLowerCase();

const correctness =
    actualLabel === "Unknown"
        ? "Not available"
        : isCorrect
            ? "Correct Prediction"
            : "Incorrect Prediction";

const predicted = String(prediction).toLowerCase();
const actual = String(actualLabel).toLowerCase();

const isAttack = predicted === "attack";

let validationType = "Not available";
let validationMessage = "Actual traffic label is unavailable.";

if (["normal", "attack"].includes(predicted) &&
    ["normal", "attack"].includes(actual)) {

    if (isAttack && actual === "attack") {
        validationType = "True Positive";
        validationMessage = "Malicious traffic correctly detected.";
    } else if (!isAttack && actual === "normal") {
        validationType = "True Negative";
        validationMessage = "Normal traffic correctly identified.";
    } else if (isAttack && actual === "normal") {
        validationType = "False Positive";
        validationMessage = "Normal traffic incorrectly classified as an attack.";
    } else {
        validationType = "False Negative";
        validationMessage = "Malicious traffic was not detected.";
    }
}

function confidenceGauge(label, value, color) {

    const available =
        value != null &&
        value !== "" &&
        Number.isFinite(Number(value));

    const percent = available
        ? Math.max(0, Math.min(100, Number(value)))
        : 0;

    return `
        <div class="nids-result-card nids-gauge-card">

            <span class="nids-card-label">
                ${escapeHTML(label)}
            </span>

            <div class="nids-gauge"
                style="--progress:${percent}%;
                       --gauge-color:${color};">

                <div class="nids-gauge-center">
                    <strong>
                        ${available ? percent.toFixed(2) + "%" : "N/A"}
                    </strong>
                    <small>Confidence</small>
                </div>

            </div>

            <small>Model probability estimate</small>

        </div>
    `;
}

resultContainer.innerHTML = `

<div class="nids-prediction-dashboard">

    <div class="nids-result-heading">

        <div>
            <span class="nids-card-label">
                ANALYSIS COMPLETED
            </span>

            <h2>Network Threat Assessment</h2>

            <p>${datasetName} · Record #${formatNumber(index)}</p>
        </div>

        <span class="nids-status-pill">
            ● Analysis Complete
        </span>

    </div>

    <div class="nids-result-grid">

        <div class="nids-result-card">

            <span class="nids-card-label">
                TRAFFIC CLASSIFICATION
            </span>

            <h2 style="color:${
                isAttack ? "#ff657d" :
                predicted === "normal" ? "#37d6a0" : "#94a3b8"
            }">
                ${escapeHTML(prediction)}
            </h2>

            <p>Random Forest binary detection</p>

        </div>

        <div class="nids-result-card">

            <span class="nids-card-label">
                ATTACK CATEGORY
            </span>

            <h2>${escapeHTML(category)}</h2>

            <p>Multiclass classification</p>

        </div>

        <div class="nids-result-card">

            <span class="nids-card-label">
                THREAT SEVERITY
            </span>

            <h2 style="color:${severityColor}">
                ${escapeHTML(severity)}
            </h2>

            <div class="nids-severity-track">

                ${["Low", "Medium", "High"].map(level => `
                    <span style="background:${
                        severity === level
                            ? severityColors[level]
                            : "#263449"
                    }"></span>
                `).join("")}

            </div>

        </div>

    </div>

    <div class="nids-confidence-grid">

        ${confidenceGauge(
            "Binary Classification",
            data.confidence_percentage ??
                (confidenceValue != null
                    ? normalizePercentage(confidenceValue)
                    : null),
            "#60a5fa"
        )}

        ${confidenceGauge(
            "Attack Category",
            data.category_confidence_percentage,
            "#a78bfa"
        )}

    </div>

    <div class="nids-result-card">

        <h3>Prediction Validation</h3>

        <div class="nids-validation-grid">

            <div>
                <span class="nids-card-label">
                    PREDICTED TRAFFIC
                </span>

                <h2>${escapeHTML(prediction)}</h2>

                <p>${escapeHTML(category)}</p>
            </div>

            <div>
                <span class="nids-card-label">
                    ACTUAL TRAFFIC
                </span>

                <h2>${escapeHTML(actualLabel)}</h2>

                <p>
                    ${escapeHTML(
                        data.actual_category ?? "Unknown"
                    )}
                </p>
            </div>

        </div>

        <div class="nids-validation-banner"
            style="--validation-color:${
                validationType.startsWith("True")
                    ? "#37d6a0"
                    : validationType.startsWith("False")
                        ? "#fbbf24"
                        : "#94a3b8"
            }">

            <strong>${escapeHTML(validationType)}</strong>

            <p>${escapeHTML(validationMessage)}</p>

        </div>

    </div>

    <div class="nids-result-card nids-description-card">

        <span class="nids-card-label">
            THREAT INTELLIGENCE
        </span>

        <h3>Attack Description</h3>

        <p>${escapeHTML(
            data.description ?? "Not available"
        )}</p>

    </div>

    <div class="nids-result-card nids-recommendation-card">

        <span class="nids-card-label">
            SECURITY RESPONSE
        </span>

        <h3>Recommended Action</h3>

        <p>${escapeHTML(
            data.recommendation ?? "Not available"
        )}</p>

        <small>
            Verify the suspected threat before taking action.
        </small>

    </div>

    <p class="nids-result-note">
        ${escapeHTML(data.note ??
            "Model confidence does not guarantee prediction accuracy.")}
    </p>

</div>
`;



    
await loadUserHistory();

    } catch (error) {
        resultContainer.textContent =
            `Prediction failed: ${error.message}`;

        showAlert(`Prediction failed: ${error.message}`);
    }
}

// ==========================================
// PREDICTION HISTORY
// 
let historyRequestId = 0;

async function loadUserHistory() {

    const requestId = ++historyRequestId;

    try {

        const data = await getJSON("/api/history");

        if (requestId !== historyRequestId) {
            return;
        }

        if (
            data.status !== "success" ||
            !Array.isArray(data.records)
        ) {
            throw new Error(
                "Unable to load prediction history."
            );
        }

        predictionHistory = data.records.map(item => ({

            ...item,

            time: item.time
                ? new Date(
                    item.time.replace(" ", "T") + "Z"
                  ).toLocaleString()
                : ""

        }));

        renderHistory();

    } catch (error) {

        if (requestId !== historyRequestId) {
            return;
        }

        predictionHistory = [];

        renderHistory();

        const body = byId("history-body");

        if (body) {

            body.innerHTML =
                '<tr><td colspan="5">' +
                'Unable to load prediction history.' +
                '</td></tr>';

        }

        console.error(
            "History loading failed:",
            error
        );

    }

}

function renderHistory() {

    const body = byId("history-body");

    if (!body) {
        return;
    }

    if (!predictionHistory.length) {

        body.innerHTML =
            '<tr><td colspan="6">No prediction history available.</td></tr>';

        return;
    }

    body.innerHTML = predictionHistory.map(item => `
        <tr>
            <td>${escapeHTML(item.time)}</td>

            <td>${escapeHTML(
                item.dataset_id === "bot_iot"
                    ? "BoT-IoT"
                    : item.dataset_id === "unsw"
                        ? "UNSW-NB15"
                        : "Unknown"
            )}</td>

            <td>${formatNumber(item.index)}</td>

            <td>${escapeHTML(item.prediction)}</td>

            <td>${escapeHTML(item.category)}</td>

            <td>${escapeHTML(item.confidence)}</td>
        </tr>
    `).join("");
}


// ==========================================
// TRAFFIC ANALYTICS TABLE
// ==========================================

// ==========================================
// SERVER-SIDE TRAFFIC PAGINATION
// ==========================================

let trafficRequestId = 0;

async function loadTrafficTable() {

    trafficPage = 1;

    await renderTrafficTable();

}


async function renderTrafficTable() {
        const datasetId = selectedDatasetId;

    const container = byId(
        "traffic-table-container"
    );

    if (!container) {
        return;
    }

    const requestId = ++trafficRequestId;

    const search = (
        byId("traffic-search")?.value || ""
    ).trim();

    const previousButton = byId("traffic-prev");

    const nextButton = byId("traffic-next");

    if (previousButton) {
        previousButton.disabled = true;
    }

    if (nextButton) {
        nextButton.disabled = true;
    }

    container.textContent =
        "Loading network traffic records...";

    try {

        const params = new URLSearchParams({
    dataset: datasetId,
    page: String(trafficPage),
    page_size: String(trafficPageSize),
    search: search
});

        const data = await getJSON(
            `${API.traffic}?${params.toString()}`
        );

        // Ignore outdated search responses
        if (requestId !== trafficRequestId) {
            return;
        }

        trafficRows = Array.isArray(data.records)
            ? data.records
            : [];

        trafficPage = Number(data.page);

        const totalPages = Number(
            data.total_pages
        );

        const filteredRecords = Number(
            data.filtered_records
        );

        const totalRecords = Number(
            data.total_records
        );

        const rows = trafficRows;

        if (!rows.length) {

            container.textContent =
                "No matching traffic records found.";

        } else {

            const columns = Object.keys(rows[0]);

            const start =
                (trafficPage - 1) * trafficPageSize + 1;

            const end =
                start + rows.length - 1;

            container.innerHTML = `

                <div style="margin:15px 0;
                            font-size:14px;">

                    Showing
                    <strong>
                        ${start.toLocaleString()}
                        -
                        ${end.toLocaleString()}
                    </strong>

                    of

                    <strong>
                        ${filteredRecords.toLocaleString()}
                    </strong>

                    matching records

                    <span style="opacity:0.7;">
                        (${totalRecords.toLocaleString()}
                        total records)
                    </span>

                </div>

                <div class="table-wrapper">

                    <table class="data-table">

                        <thead>

                            <tr>

                                ${columns.map(column => `
                                    <th>
                                        ${escapeHTML(column)}
                                    </th>
                                `).join("")}

                            </tr>

                        </thead>

                        <tbody>

                            ${rows.map(row => `

                                <tr>

                                    ${columns.map(column => `

                                        <td>
                                            ${escapeHTML(
                                                row[column] ?? ""
                                            )}
                                        </td>

                                    `).join("")}

                                </tr>

                            `).join("")}

                        </tbody>

                    </table>

                </div>

            `;

        }

        setText(
            "traffic-page-info",
            `Page ${trafficPage.toLocaleString()} of ${totalPages.toLocaleString()}`
        );

        setText(
            "traffic-page-label",
            String(trafficPage)
        );

        if (previousButton) {

            previousButton.disabled =
                !data.has_previous;

        }

        if (nextButton) {

            nextButton.disabled =
                !data.has_next;

        }

    } catch (error) {

        if (requestId !== trafficRequestId) {
            return;
        }

        container.textContent =
            "Traffic records could not be loaded: "
            + error.message;

        setText(
            "traffic-page-info",
            "Unable to load records"
        );

    }

}

// ==========================================
// NAVIGATION
// ==========================================

function setupNavigation() {
    const navItems = document.querySelectorAll(
        ".sidebar [data-page]"
    );

    const pageMap = {
        overview: "page-overview",
        detection: "page-detection",
        performance: "page-performance",
        explain: "page-explain",
        traffic: "page-traffic",
        history: "page-history"
    };

    navItems.forEach(item => {
        item.addEventListener("click", () => {
            const pageId = pageMap[item.dataset.page];

            const page = pageId
                ? byId(pageId)
                : null;

            if (!page) {
                console.warn(
                    "Page element not found:",
                    pageId
                );

                return;
            }

            document.querySelectorAll(".page").forEach(section => {
                section.classList.remove("active");
            });

            page.classList.add("active");

            navItems.forEach(nav => {
                nav.classList.remove("active");
            });

            item.classList.add("active");

            setText(
                "page-title",
                item.textContent.trim()
            );

            const subtitles = {
                overview:
                    "Monitor network traffic and detect potential threats.",

                detection:
                    "Analyze network records and identify potential intrusions.",

                performance:
                    "Evaluate the model using labeled test data.",

                explain:
                    "Understand which features influence model predictions.",

                traffic:
                    "Explore network traffic records.",

                history:
                    "Review predictions made during this session."
            };

            setText(
                "page-subtitle",
                subtitles[item.dataset.page] || ""
            );

            hideAlert();

            if (pageId === "page-performance") {
                loadMetrics().catch(error => {
                    showAlert(
                        `Could not load metrics: ${error.message}`
                    );
                });

                loadModelComparison();
            }

            if (pageId === "page-explain") {
                loadExplanation().catch(error => {
                    showAlert(
                        `Could not load explanation: ${error.message}`
                    );
                });
            }

            if (pageId === "page-traffic") {
                loadTrafficTable();
            }

            if (pageId === "page-history") {
    loadUserHistory();
}
            
        });
    });
}

// ==========================================
// EVENT LISTENERS
// ==========================================

function setupEvents() {
    byId("refresh-dashboard")?.addEventListener(
        "click",
        refreshDashboard
    );

    byId("metrics-btn")?.addEventListener("click", async () => {
        hideAlert();

        try {
            await loadMetrics();
        } catch (error) {
            showAlert(
                `Could not load metrics: ${error.message}`
            );
        }
    });

    byId("explain-btn")?.addEventListener("click", async () => {
        hideAlert();

        try {
            await loadExplanation();
        } catch (error) {
            showAlert(
                `Could not load explanation: ${error.message}`
            );
        }
    });

    byId("prediction-form")?.addEventListener(
        "submit",
        handlePrediction
    );

    byId("traffic-search-form")?.addEventListener(
        "submit",
        event => {
            event.preventDefault();
            trafficPage = 1;
            renderTrafficTable();
        }
    );

    let trafficSearchTimer;

    byId("traffic-search")?.addEventListener("input", () => {

        clearTimeout(trafficSearchTimer);

    trafficRequestId++;

    trafficPage = 1;

    trafficSearchTimer = setTimeout(() => {

        renderTrafficTable();

    }, 400);

});

    byId("traffic-prev")?.addEventListener("click", () => {
        trafficPage = Math.max(1, trafficPage - 1);
        renderTrafficTable();
    });

    byId("traffic-next")?.addEventListener("click", () => {
        trafficPage++;
        renderTrafficTable();
    });

   byId("clear-history")?.addEventListener(
    "click",
    async () => {

        if (!confirm(
            "Are you sure you want to clear your prediction history?"
        )) {
            return;
        }

        const button = byId("clear-history");

        button.disabled = true;

        try {

            const data = await getJSON(
                "/api/history/clear",
                {
                    method: "POST",
                    headers: {
                        "Content-Type": "application/json"
                    },
                    body: JSON.stringify({})
                }
            );

            if (data.status !== "success") {
                throw new Error(
                    data.message || "Unable to clear history."
                );
            }

            await loadUserHistory();

        } catch (error) {

            alert(error.message);

        } finally {

            button.disabled = false;

        }

    }
);
}
// ==========================================
// BACKEND HEALTH CHECK
// ==========================================

async function checkBackend() {
    const data = await getJSON(API.health);

    const connected = Boolean(
        data.model_loaded &&
        data.dataset_loaded
    );

    if (!connected) {
        throw new Error(
            "Backend is reachable, but the model or dataset is not loaded."
        );
    }

    updateServerStatus(
        "Connected · Model and dataset ready",
        true
    );

    return data;
}

// ==========================================
// DASHBOARD REFRESH
// ==========================================


async function refreshDashboard() {

    hideAlert();

    const button = byId("refresh-dashboard");

    if (button) {
        button.disabled = true;
        button.textContent = "Refreshing...";
    }

    try {

        await checkBackend();

        await loadSelectedDataset(selectedDatasetId);

        await loadUserHistory();

        console.info("Dashboard refresh completed.");

    } catch (error) {

        showAlert(
            `Dashboard error: ${error.message}`
        );

        console.error(error);

    } finally {

        if (button) {
            button.disabled = false;
            button.textContent = "↻ Refresh Data";
        }
    }
}
// ==========================================
// INITIALIZATION
// ==========================================

document.addEventListener("DOMContentLoaded", () => {
    setupNavigation();

setupEvents();

loadUserHistory();

refreshDashboard();

    console.info(
        "NIDS Dashboard JavaScript initialized."
    );
});
// ==========================================
// DYNAMIC LIME EXPLANATION
// ==========================================

async function generateDynamicLime() {

    const input = document.getElementById(
        "dynamic-xai-index"
    );

    const button = document.getElementById(
        "dynamic-lime-button"
    );

    const container = document.getElementById(
        "dynamic-xai-result"
    );

    const index = Number(input.value);
const datasetId = selectedDatasetId;
const requestId = datasetSelectionRequestId;

const maxIndex = datasetId === "bot_iot"
    ? 733704
    : 82331;

    if (
        input.value.trim() === "" ||
        !Number.isInteger(index) ||
        index < 0 ||
        index > maxIndex
    ) {
        container.textContent =
            `Enter a valid record index from 0 to ${maxIndex}.`;

        return;
    }

    button.disabled = true;

const shapButton = byId("dynamic-shap-button");

if (shapButton) {
    shapButton.disabled = true;
}

button.textContent = "Generating...";

container.textContent =
    "Calculating LIME explanation. Please wait...";

    try {

        const data = await getJSON(
            "/api/explain/lime",
            {
                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body: JSON.stringify({
    index: index,
    dataset_id: datasetId
})
                
            }
        );
if (
    datasetId !== selectedDatasetId ||
    requestId !== datasetSelectionRequestId
) {
    return;
}
        const features = data.features || [];

        const maxWeight = Math.max(
            ...features.map(
                item => Math.abs(item.weight)
            ),
            0.000001
        );

        const predictionColor =
            data.prediction === "Attack"
                ? "#ef4444"
                : "#22c55e";

        container.innerHTML = `

            <div style="padding:16px;
                        margin-bottom:20px;
                        border:1px solid #64748b;
                        border-radius:10px;">

                <h3>Explanation Result</h3>

                <p>
                    Record Index:
                    <strong>${data.index}</strong>
                </p>

                <p>
                    Prediction:
                    <strong style="color:${predictionColor}">
                        ${escapeHTML(data.prediction)}
                    </strong>
                </p>

                <p>
                    Actual Label:
                    <strong>
                        ${escapeHTML(data.actual_label)}
                    </strong>
                </p>

                <p>
                    Attack Probability:
                    <strong>
                        ${data.attack_probability_percentage}%
                    </strong>
                </p>

                <p>
                    Local Fidelity (R²):
                    <strong>${data.local_fidelity}</strong>
                </p>

            </div>

            <h3>Feature Contributions</h3>

            <p style="margin:12px 0;">

                <span style="color:#ef4444;">
                    ● Supports Attack
                </span>

                &nbsp;&nbsp;

                <span style="color:#22c55e;">
                    ● Supports Normal
                </span>

            </p>

            ${features.map(item => {

                const weight = Number(item.weight);

                const width =
                    Math.abs(weight) / maxWeight * 100;

                const color =
                    weight >= 0
                        ? "#ef4444"
                        : "#22c55e";

                return `

                    <div style="margin:16px 0;">

                        <div style="display:flex;
                                    justify-content:space-between;
                                    gap:10px;">

                            <span>
                                ${escapeHTML(item.feature)}
                            </span>

                            <strong style="color:${color};">
                                ${weight.toFixed(6)}
                            </strong>

                        </div>

                        <div style="height:12px;
                                    display:flex;
                                    margin-top:8px;
                                    background:rgba(128,128,128,0.15);
                                    border-radius:6px;">

                            <div style="width:50%;
                                        display:flex;
                                        justify-content:flex-end;">

                                ${weight < 0 ? `
                                    <div style="
                                        width:${width}%;
                                        background:#22c55e;
                                        border-radius:4px;">
                                    </div>
                                ` : ""}

                            </div>

                            <div style="width:50%;
                                        border-left:1px solid #94a3b8;">

                                ${weight > 0 ? `
                                    <div style="
                                        width:${width}%;
                                        height:100%;
                                        background:#ef4444;
                                        border-radius:4px;">
                                    </div>
                                ` : ""}

                            </div>

                        </div>

                    </div>

                `;

            }).join("")}

            <p class="note">
                ${escapeHTML(data.note)}
            </p>

        `;

        } catch (error) {

        if (
            datasetId !== selectedDatasetId ||
            requestId !== datasetSelectionRequestId
        ) {
            return;
        }

        container.textContent =
            "Explanation failed: " + error.message;

    } finally {
        button.disabled = false;

        if (shapButton) {
            shapButton.disabled = false;
        }

        button.textContent =
            "Generate LIME Explanation";
    }
}




// ==========================================
// DYNAMIC SHAP EXPLANATION
// ==========================================

async function generateDynamicShap() {

    const input = document.getElementById(
        "dynamic-xai-index"
    );

    const button = document.getElementById(
        "dynamic-shap-button"
    );

    const limeButton = document.getElementById(
        "dynamic-lime-button"
    );

    const container = document.getElementById(
        "dynamic-xai-result"
    );

    const index = Number(input.value);
const datasetId = selectedDatasetId;
const requestId = datasetSelectionRequestId;

const maxIndex = datasetId === "bot_iot"
    ? 733704
    : 82331;

    if (
        input.value.trim() === "" ||
        !Number.isInteger(index) ||
        index < 0 ||
        index > maxIndex
    ) {
        container.textContent =
            `Enter a valid record index from 0 to ${maxIndex}.`;

        return;
    }

    button.disabled = true;

    if (limeButton) {
        limeButton.disabled = true;
    }

    button.textContent = "Generating SHAP...";

    container.textContent =
        "Calculating SHAP values. Please wait...";

    try {

        const data = await getJSON(
            "/api/explain/shap",
            {
                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body: JSON.stringify({
    index: index,
    dataset_id: datasetId
})
            }
        );
if (
    datasetId !== selectedDatasetId ||
    requestId !== datasetSelectionRequestId
) {
    return;
}
        const features = data.features || [];

        const maxWeight = Math.max(
            ...features.map(
                item => Math.abs(item.weight)
            ),
            0.000001
        );

        const predictionColor =
            data.prediction === "Attack"
                ? "#ef4444"
                : "#22c55e";

        container.innerHTML = `

            <div style="padding:20px;
                        border:1px solid #64748b;
                        border-radius:12px;
                        margin-bottom:20px;">

                <h3>SHAP Explanation Result</h3>

                <p>
                    Record Index:
                    <strong>${data.index}</strong>
                </p>

                <p>
                    Prediction:
                    <strong style="color:${predictionColor}">
                        ${escapeHTML(data.prediction)}
                    </strong>
                </p>

                <p>
                    Actual Label:
                    <strong>
                        ${escapeHTML(data.actual_label)}
                    </strong>
                </p>

                <p>
                    Baseline Attack Probability:
                    <strong>
                        ${(data.base_value * 100).toFixed(4)}%
                    </strong>
                </p>

                <p>
                    Total SHAP Contribution:
                    <strong>
                        ${(data.total_shap_contribution * 100).toFixed(4)}
                        percentage points
                    </strong>
                </p>

                <p>
                    Final Attack Probability:
                    <strong>
                        ${data.attack_probability_percentage}%
                    </strong>
                </p>

                <p>
                    Reconstructed Probability:
                    <strong>
                        ${(data.reconstructed_attack_probability * 100).toFixed(4)}%
                    </strong>
                </p>

            </div>

            <h3>SHAP Feature Contributions</h3>

            <p style="margin:15px 0;">

                <span style="color:#ef4444;">
                    ● Supports Attack
                </span>

                &nbsp;&nbsp;

                <span style="color:#22c55e;">
                    ● Supports Normal
                </span>

            </p>

            ${features.map(item => {

                const weight = Number(item.weight);

                const width =
                    Math.abs(weight) / maxWeight * 100;

                const color =
                    weight >= 0
                        ? "#ef4444"
                        : "#22c55e";

                return `

                    <div style="margin:18px 0;">

                        <div style="display:flex;
                                    justify-content:space-between;
                                    gap:12px;">

                            <span>
                                ${escapeHTML(item.feature)}

                                <small style="opacity:0.7;">
                                    (Value:
                                    ${escapeHTML(item.feature_value)})
                                </small>
                            </span>

                            <strong style="color:${color};">
                                ${weight > 0 ? "+" : ""}
                                ${weight.toFixed(6)}
                            </strong>

                        </div>

                        <div style="display:flex;
                                    height:14px;
                                    margin-top:8px;
                                    background:rgba(128,128,128,0.15);
                                    border-radius:6px;">

                            <div style="width:50%;
                                        display:flex;
                                        justify-content:flex-end;">

                                ${weight < 0 ? `
                                    <div style="
                                        width:${width}%;
                                        background:#22c55e;
                                        border-radius:4px;">
                                    </div>
                                ` : ""}

                            </div>

                            <div style="width:50%;
                                        border-left:1px solid #94a3b8;">

                                ${weight > 0 ? `
                                    <div style="
                                        width:${width}%;
                                        height:100%;
                                        background:#ef4444;
                                        border-radius:4px;">
                                    </div>
                                ` : ""}

                            </div>

                        </div>

                    </div>

                `;

            }).join("")}

            <p class="note">
                ${escapeHTML(data.note)}
            </p>

        `;

    } catch (error) {
               if (
            datasetId !== selectedDatasetId ||
            requestId !== datasetSelectionRequestId
        ) {
            return;
        } 

        container.textContent =
            "SHAP explanation failed: " + error.message;

    } finally {

        button.disabled = false;

        if (limeButton) {
            limeButton.disabled = false;
        }

        button.textContent =
            "Generate SHAP Explanation";

    }

}

// ==========================================
// DOWNLOAD PREDICTION HISTORY AS CSV
// ==========================================
async function downloadPredictionHistory() {

    const button = byId("download-history");

    if (button) {

        button.disabled = true;
        button.textContent = "Downloading...";

    }

    try {

        const response = await authenticatedFetch(
            "/api/history/download"
        );

        if (!response.ok) {

            throw new Error(
                "Unable to download prediction history."
            );

        }

        const blob = await response.blob();

        const url = URL.createObjectURL(blob);

        const link = document.createElement("a");

        link.href = url;

        link.download =
            "NIDS_Prediction_History_" +
            new Date().toISOString().slice(0, 10) +
            ".csv";

        document.body.appendChild(link);

        link.click();

        link.remove();

        setTimeout(() => {
            URL.revokeObjectURL(url);
        }, 1000);

    } catch (error) {

        alert(error.message);

    } finally {

        if (button) {

            button.disabled = false;
            button.textContent = "Download CSV";

        }

    }

}



    const headers = [
        "Time",
        "Record Index",
        "Prediction",
        "Attack Category",
        "Confidence"
    ];

    function csvEscape(value) {

        let text = String(value ?? "");

        if (/^[\s]*[=+\-@]/.test(text)) {
            text = "'" + text;
        }

        return '"' + text.replace(/"/g, '""') + '"';

    }

    const rows = predictionHistory.map(item => [

        item.time,

        item.index,

        item.prediction,

        item.category,

        item.confidence

    ]);

    const csvContent = [

        headers,

        ...rows

    ].map(row =>

        row.map(csvEscape).join(",")

    ).join("\r\n");

    const blob = new Blob(

        ["\uFEFF", csvContent],

        { type: "text/csv;charset=utf-8;" }

    );

    const url = URL.createObjectURL(blob);

    const link = document.createElement("a");

    const date = new Date()
        .toISOString()
        .slice(0, 10);

    link.href = url;

    link.download =
        `NIDS_Prediction_History_${date}.csv`;

    document.body.appendChild(link);

    link.click();

    link.remove();

    setTimeout(() => URL.revokeObjectURL(url), 1000);

// ==========================================
// AUTHENTICATED USER PROFILE
// ==========================================

let authenticatedUser = null;

async function loadUserProfile() {

    const nameElement =
        document.getElementById("profile-name");

    const emailElement =
        document.getElementById("profile-email");

    const avatarElement =
        document.getElementById("user-avatar");

    const statusElement =
        document.getElementById("profile-status");

    const logoutButton =
        document.getElementById("logout-btn");

    const profileCard =
        document.querySelector(".user-profile-card");

    try {

        const response = await authenticatedFetch(
            "/api/auth/me"
        );

        const data = await response.json();

        if (
            !response.ok ||
            data.status !== "success" ||
            !data.user
        ) {

            throw new Error(
                "Unable to load user profile."
            );

        }

        authenticatedUser = data.user;

        const fullName =
            authenticatedUser.full_name || "User";

        const email =
            authenticatedUser.email || "";

        const initials = fullName
            .trim()
            .split(/\s+/)
            .slice(0, 2)
            .map(word => word.charAt(0))
            .join("")
            .toUpperCase();

        nameElement.textContent = fullName;

        nameElement.title = fullName;

        emailElement.textContent = email;

        emailElement.title = email;

        avatarElement.textContent =
            initials || "U";

        statusElement.textContent =
            "Authenticated";

        profileCard.classList.add(
            "is-authenticated"
        );

        logoutButton.disabled = false;

    } catch (error) {

        authenticatedUser = null;

        nameElement.textContent =
            "Profile unavailable";

        emailElement.textContent =
            "Unable to verify account";

        statusElement.textContent =
            "Not verified";

        profileCard.classList.remove(
            "is-authenticated"
        );

        console.error(
            "Profile loading error:",
            error
        );

    }

}


// ==========================================
// SECURE LOGOUT
// ==========================================

async function logoutUser() {

    const confirmed = window.confirm(
        "Are you sure you want to sign out?"
    );

    if (!confirmed) {
        return;
    }

    const button =
        document.getElementById("logout-btn");

    button.disabled = true;

    button.textContent = "Signing Out...";

    try {

        const response = await authenticatedFetch(
            "/api/auth/logout",
            {
                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body: JSON.stringify({})
            }
        );

        const data = await response.json();

        if (
            !response.ok ||
            data.status !== "success"
        ) {

            throw new Error(
                data.message || "Logout failed."
            );

        }

        authenticatedUser = null;

        window.location.replace("/login");

    } catch (error) {

        alert(
            error.message ||
            "Unable to sign out."
        );

        button.disabled = false;

        button.textContent = "Sign Out";

    }

}


// ==========================================
// INITIALIZE USER PROFILE
// ==========================================

document.addEventListener(
    "DOMContentLoaded",
    () => {

        loadUserProfile();

        const logoutButton =
            document.getElementById("logout-btn");

        if (logoutButton) {

            logoutButton.addEventListener(
                "click",
                logoutUser
            );

        }

    }
);


// Recheck authentication when restoring a page

window.addEventListener("pageshow", event => {

    if (event.persisted) {

        window.location.reload();

    }

});

// ==========================================
// END OF USER PROFILE AND LOGOUT
// ==========================================


// ==========================================
// CSV UPLOAD AND TRAFFIC ANALYSIS
// ==========================================

let csvPredictionResults = [];
let analyzedCSVFile = null;
let analyzedCSVDatasetId = null;
async function handleCSVUpload(event) {

    event.preventDefault();

    const fileInput = document.getElementById("csv-file");

    const status = document.getElementById("csv-status");

    const resultsPanel = document.getElementById("csv-results");

    const button = document.getElementById("csv-analyze-btn");

    resultsPanel.hidden = true;

    csvPredictionResults = [];

    const file = fileInput.files[0];

    if (!file) {
        status.textContent = "Please select a CSV file.";
        return;
    }

    if (!file.name.toLowerCase().endsWith(".csv")) {
        status.textContent = "Only CSV files are supported.";
        return;
    }

    if (file.size > 5 * 1024 * 1024) {
        status.textContent = "Maximum file size is 5 MB.";
        return;
    }

    const datasetId = selectedDatasetId;
const requestId = datasetSelectionRequestId;

const formData = new FormData();

formData.append("file", file);
formData.append("dataset_id", datasetId);

    button.disabled = true;

    button.textContent = "Analyzing...";

    status.textContent = "Processing uploaded network traffic...";

    try {

        const response = await authenticatedFetch(
            "/api/predict-csv",
            {
                method: "POST",
                body: formData
            }
        );

        const data = await response.json();

        if (!response.ok || data.status !== "success") {
            throw new Error(
                data.message || "CSV analysis failed."
            );
        }

        if (
    datasetId !== selectedDatasetId ||
    requestId !== datasetSelectionRequestId
) {
    return;
}

csvPredictionResults = data.results;
analyzedCSVFile = file;
analyzedCSVDatasetId = datasetId;

document.getElementById("csv-xai-index").max =
    data.total_records;

document.getElementById("csv-xai-index").value = 1;

document.getElementById("csv-xai-result").textContent = "";

        document.getElementById("csv-total").textContent =
            data.total_records;

        document.getElementById("csv-normal").textContent =
            data.normal_count;

        document.getElementById("csv-attacks").textContent =
            data.attack_count;

        document.getElementById("csv-high").textContent =
            data.severity_counts.High || 0;

        document.getElementById("csv-input-type").textContent =
            `Input: ${data.input_type} | Features: ${data.feature_count}`;

        const tbody = document.getElementById("csv-results-body");

        tbody.innerHTML = data.results.map(record => {

            const severity = String(record.severity).toLowerCase();

            const severityClass = [
                "low", "medium", "high"
            ].includes(severity) ? severity : "unknown";

            return `
                <tr>

                    <td>${record.index + 1}</td>

                    <td class="${
                        record.prediction === "Attack"
                            ? "csv-attack"
                            : "csv-normal"
                    }">
                        ${escapeHTML(record.prediction)}
                    </td>

                    <td>
                        ${escapeHTML(record.attack_category)}
                    </td>

                    <td>
                        ${Number(
                            record.confidence_percentage
                        ).toFixed(2)}%
                    </td>

                    <td>
                        <span class="csv-severity ${severityClass}">
                            ${escapeHTML(record.severity)}
                        </span>
                    </td>

                    <td>
                        ${escapeHTML(record.recommendation)}
                    </td>

                </tr>
            `;

        }).join("");

        resultsPanel.hidden = false;

        status.textContent =
            `Analysis completed successfully. ${data.total_records} records processed.`;

    } catch (error) {

        status.textContent = "Error: " + error.message;

    } finally {

        button.disabled = false;

        button.textContent = "Analyze Uploaded Traffic";

    }

}


// ==========================================
// DOWNLOAD CSV ANALYSIS REPORT
// ==========================================

function downloadCSVReport() {

    if (!csvPredictionResults.length) {
        return;
    }

    const headers = [
        "Record",
        "Prediction",
        "Attack Category",
        "Confidence (%)",
        "Severity",
        "Recommendation"
    ];

    function csvValue(value) {

        let text = String(value ?? "");

        if (/^\s*[=+\-@]/.test(text)) {
            text = "'" + text;
        }

        return '"' + text.replace(/"/g, '""') + '"';
    }

    const rows = csvPredictionResults.map(record => [
        record.index + 1,
        record.prediction,
        record.attack_category,
        record.confidence_percentage,
        record.severity,
        record.recommendation
    ]);

    const content = [headers, ...rows]
        .map(row => row.map(csvValue).join(","))
        .join("\r\n");

    const blob = new Blob(
        ["\uFEFF", content],
        { type: "text/csv;charset=utf-8;" }
    );

    const url = URL.createObjectURL(blob);

    const link = document.createElement("a");

    link.href = url;

    link.download = "NIDS_Traffic_Analysis.csv";

    document.body.appendChild(link);

    link.click();

    link.remove();

    setTimeout(() => URL.revokeObjectURL(url), 1000);

}


// ==========================================
// INITIALIZE CSV UPLOAD
// ==========================================

function initializeCSVUpload() {

    const form = document.getElementById("csv-upload-form");

    const downloadButton =
        document.getElementById("csv-download-btn");

    if (form) {
        form.addEventListener("submit", handleCSVUpload);
    }

    if (downloadButton) {
        downloadButton.addEventListener(
            "click",
            downloadCSVReport
        );
    }

}

if (document.readyState === "loading") {

    document.addEventListener(
        "DOMContentLoaded",
        initializeCSVUpload
    );

} else {

    initializeCSVUpload();

}

// ==========================================
// EXPLAIN UPLOADED NETWORK RECORDS
// ==========================================

async function explainCSVRecord(method) {

    const result = document.getElementById("csv-xai-result");

    const shapButton = document.getElementById("csv-shap-btn");

    const limeButton = document.getElementById("csv-lime-btn");

    const uploadButton = document.getElementById("csv-analyze-btn");

    const index = Number(
        document.getElementById("csv-xai-index").value
    ) - 1;

    if (!analyzedCSVFile || !csvPredictionResults.length) {

        result.textContent = "Analyze a CSV file first.";

        return;
    }

    if (
        !Number.isInteger(index) ||
        index < 0 ||
        index >= csvPredictionResults.length
    ) {

        result.textContent = "Enter a valid record number.";

        return;
    }

    const formData = new FormData();

    formData.append("file", analyzedCSVFile);
    formData.append("dataset_id", analyzedCSVDatasetId);

    formData.append("index", index);

    formData.append("method", method);

    shapButton.disabled = true;

    limeButton.disabled = true;

    uploadButton.disabled = true;

    result.textContent =
        `Generating ${method.toUpperCase()} explanation...`;

    try {

        const response = await authenticatedFetch(
            "/api/explain-csv",
            {
                method: "POST",
                body: formData
            }
        );

        const data = await response.json();

        if (!response.ok || data.status !== "success") {

            throw new Error(
                data.message || "Explanation failed."
            );
        }

        const maxWeight = Math.max(
            ...data.features.map(
                item => Math.abs(item.weight)
            ),
            0.000001
        );

        result.innerHTML = `

            <h3>${escapeHTML(data.method)} Explanation</h3>

            <p>Record Number: ${data.index + 1}</p>

            <p>
                Prediction:
                <strong>${escapeHTML(data.prediction)}</strong>
            </p>

            <p>
                Attack Probability:
                ${data.attack_probability_percentage}%
            </p>

            <p>
                Confidence:
                ${data.confidence_percentage}%
            </p>

            <h3>Feature Contributions</h3>

            <p class="csv-attack">Red: Supports Attack</p>

            <p class="csv-normal">Green: Supports Normal</p>

            ${data.features.map(item => {

                const weight = Number(item.weight);

                const width =
                    Math.abs(weight) / maxWeight * 100;

                const color = weight > 0
                    ? "#ff657d"
                    : weight < 0
                        ? "#37d6a0"
                        : "#94a3b8";

                return `

                    <div class="csv-xai-feature">

                        <div class="csv-xai-label">

                            <span>
                                ${escapeHTML(item.feature)}
                            </span>

                            <strong style="color:${color}">
                                ${weight.toFixed(6)}
                            </strong>

                        </div>

                        <div class="csv-xai-track">

                            <div style="
                                width:${width}%;
                                background:${color};
                                height:100%;
                                border-radius:5px;
                            "></div>

                        </div>

                        <small>
                            ${escapeHTML(item.direction)}
                        </small>

                    </div>

                `;

            }).join("")}

            <p>
                This explanation describes the binary
                Random Forest prediction, not the
                multiclass attack category.
            </p>

        `;

    } catch (error) {

        result.textContent = "Error: " + error.message;

    } finally {

        shapButton.disabled = false;

        limeButton.disabled = false;

        uploadButton.disabled = false;

    }

}

function initializeCSVExplainability() {

    document.getElementById("csv-shap-btn")
        ?.addEventListener("click", () => {
            explainCSVRecord("shap");
        });

    document.getElementById("csv-lime-btn")
        ?.addEventListener("click", () => {
            explainCSVRecord("lime");
        });

}

if (document.readyState === "loading") {

    document.addEventListener(
        "DOMContentLoaded",
        initializeCSVExplainability
    );

} else {

    initializeCSVExplainability();

}

// ==========================================
// NETWORK RECORD NAVIGATION
// ==========================================

function initializeRecordNavigation() {

    const input = document.getElementById("row-index");

    if (!input) return;

    const getMaximum = () => Number(input.max || 82331);

    function currentIndex() {

        const value = Number(input.value);

        return Number.isInteger(value)
            ? Math.max(0, Math.min(getMaximum(), value))
            : 0;
    }

    document.getElementById("nids-prev-record")
        ?.addEventListener("click", () => {

            input.value = Math.max(0, currentIndex() - 1);

        });

    document.getElementById("nids-next-record")
        ?.addEventListener("click", () => {

            input.value = Math.min(
                getMaximum(),
                currentIndex() + 1
            );

        });

    document.getElementById("nids-random-record")
        ?.addEventListener("click", () => {

            input.value = Math.floor(
                Math.random() * (getMaximum() + 1)
            );

        });

}

if (document.readyState === "loading") {

    document.addEventListener(
        "DOMContentLoaded",
        initializeRecordNavigation
    );

} else {

    initializeRecordNavigation();

}

// ==========================================
// MULTI-DATASET SELECTION
// ==========================================

let selectedDatasetId = "unsw";
let selectedDatasetStats = null;
let datasetSelectionRequestId = 0;

async function initializeDatasetSelector() {

    const selector = document.getElementById(
        "dataset-select"
    );

    const status = document.getElementById(
        "dataset-status"
    );

    if (!selector || !status) return;

    try {

        const response = await authenticatedFetch(
            "/api/datasets"
        );

        if (!response.ok) {
            throw new Error("Dataset API failed");
        }

        const data = await response.json();

        if (data.status !== "success") {
            throw new Error("Unable to load datasets");
        }

        selector.replaceChildren();

        data.datasets.forEach(dataset => {

            const option = document.createElement(
                "option"
            );

            option.value = dataset.id;
            option.textContent = dataset.name;
            option.disabled = !dataset.available;

            selector.appendChild(option);

        });

        selector.value = data.default_dataset;

        selector.addEventListener(
            "change",
            async function () {

                await loadSelectedDataset(
                    this.value
                );

            }
        );

        await loadSelectedDataset(
            selector.value
        );

        selector.disabled = false;

    } catch (error) {

        status.textContent =
            "Unable to load datasets";

        status.style.color = "#f87171";

        console.error(error);

    }
}


async function loadSelectedDataset(datasetId) {

    const requestId = ++datasetSelectionRequestId;

    const status = document.getElementById(
        "dataset-status"
    );

    const summary = document.getElementById(
        "dataset-summary"
    );

    status.textContent = "Loading statistics...";
    status.style.color = "#94a3b8";
    summary.textContent = "";

    try {

        const response = await authenticatedFetch(
            `/api/datasets/${encodeURIComponent(datasetId)}/stats`
        );

        if (!response.ok) {
            throw new Error("Statistics API failed");
        }

        const data = await response.json();

        if (requestId !== datasetSelectionRequestId) {
            return;
        }

        if (data.status !== "success") {
            throw new Error("Unable to load statistics");
        }

        selectedDatasetId = datasetId;
        updatePredictionDatasetUI(datasetId);
        selectedDatasetStats = data;

        status.textContent =
            "Dataset preview loaded";

        status.style.color = "#34d399";

        const details = [
    `Records: ${Number(data.total_records).toLocaleString()}`,
    `Features: ${data.features}`,
    `Categories: ${data.category_count}`,
    `Normal: ${Number(data.normal_records).toLocaleString()}`,
    `Attack: ${Number(data.attack_records).toLocaleString()}`,
    "Prediction model: Random Forest"
];

        summary.replaceChildren();

        details.forEach(detail => {

            const line = document.createElement("div");

            line.textContent = detail;

            summary.appendChild(line);

        });

        console.log(
            "Selected dataset preview:",
            selectedDatasetStats
        );

        // Refresh Overview cards and charts
                // Refresh all dataset-specific modules

        await loadOverview(datasetId);

        if (requestId !== datasetSelectionRequestId) {
            return;
        }

        await loadTrafficCharts(datasetId);

        if (requestId !== datasetSelectionRequestId) {
            return;
        }

        await loadMetrics(datasetId);

        if (requestId !== datasetSelectionRequestId) {
            return;
        }

        await loadModelComparison();

        if (requestId !== datasetSelectionRequestId) {
            return;
        }

        await loadTrafficTable();

        if (requestId !== datasetSelectionRequestId) {
            return;
        }

        updateXAIReports(datasetId);

        await loadExplanation();

        if (requestId !== datasetSelectionRequestId) {
            return;
        }

        status.textContent = "Dataset modules loaded";
        status.style.color = "#34d399";
        
    } catch (error) {

        if (requestId !== datasetSelectionRequestId) {
            return;
        }

        selectedDatasetStats = null;

        status.textContent =
            "Dataset statistics unavailable";

        status.style.color = "#f87171";

        console.error(error);

    }
}


document.addEventListener(
    "DOMContentLoaded",
    initializeDatasetSelector
);

function updatePredictionDatasetUI(datasetId) {

    const totalRecords = datasetId === "bot_iot"
        ? 733705
        : 82332;

    const maximum = totalRecords - 1;

    const input = byId("row-index");

    if (input) {

        input.max = String(maximum);

        const current = Number(input.value);

        if (
            !Number.isInteger(current) ||
            current < 0 ||
            current > maximum
        ) {
            input.value = "0";
        }
    }

    setText(
        "prediction-record-count",
        formatNumber(totalRecords)
    );

    setText(
        "prediction-index-range",
        `Select any network record from 0 to ${maximum}.`
    );

    const result = byId("prediction-result");

    if (result) {
        result.textContent =
            "Select a record and run intrusion detection.";
    }
}
function downloadActiveComparison() {

    const datasetId = selectedDatasetId;

    const task = datasetId === "bot_iot"
        ? byId("comparison-task")?.value || "binary"
        : "binary";

    window.location.href =
        `/api/model-comparison/download?dataset=${encodeURIComponent(datasetId)}&task=${encodeURIComponent(task)}`;
}

function updateXAIReports(datasetId) {

    const isBot = datasetId === "bot_iot";
        setText(
        "dynamic-xai-range",
        isBot
            ? "Available test record indices: 0–733704."
            : "Available test record indices: 0–82331."
    );

    const shapImage = byId("static-shap-image");
    const limeImage = byId("static-lime-image");
    const limeLink = byId("static-lime-link");
    const input = byId("dynamic-xai-index");
    const result = byId("dynamic-xai-result");

    if (shapImage) {
        shapImage.src = isBot
            ? "/api/xai/bot_iot/shap_summary.png"
            : "/api/xai/shap_summary_new.png";
    }

    if (limeImage) {
        limeImage.src = isBot
            ? "/api/xai/bot_iot/lime_attack.png"
            : "/api/xai/lime_explanation_new.png";
    }

    if (limeLink) {
        limeLink.href = isBot
            ? "/api/xai/bot_iot/lime_attack.html"
            : "/api/xai/lime_explanation_new.html";
    }

    if (input) {

        input.max = isBot ? "733704" : "82331";
        input.value = "0";
    }

    if (result) {
        result.textContent = "";
    }

    setText(
        "static-shap-note",
        isBot
            ? "SHAP contributions across 100 sampled BoT-IoT records."
            : "SHAP contributions across 50 sampled UNSW-NB15 records."
    );

    setText(
        "static-lime-note",
        isBot
            ? "Precomputed LIME explanation for a BoT-IoT attack record."
            : "Precomputed LIME explanation for UNSW-NB15 record 0."
    );
}