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

async function loadOverview() {
    const data = await getJSON(API.overview);

    setText("total-records", formatNumber(data.total_records));

    setText("normal-count", formatNumber(data.normal_count));

    setText(
        "normal-percent",
        `${formatPercent(data.normal_percentage)} of total traffic`
    );

    setText("attack-count", formatNumber(data.attack_count));

    setText(
        "attack-percent",
        `${formatPercent(data.attack_percentage)} of total traffic`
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

async function loadTrafficCharts() {
    await ensureChartJS();

    const overview = await getJSON(API.overview);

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

    let categoryData = { labels: [], values: [] };

    try {
        const trafficData = await getJSON(API.traffic);
        categoryData = getCategoryData(trafficData);
    } catch (error) {
        console.warn("Traffic category data unavailable:", error.message);
    }

    if (!categoryData.labels.length) {
        categoryData = getCategoryData(overview);
    }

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

async function loadMetrics() {
    const button = byId("metrics-btn");

    if (button) {
        button.disabled = true;
        button.textContent = "Loading Metrics...";
    }

    try {
        const data = await getJSON(API.metrics);

        setText(
            "metric-accuracy",
            formatPercent(normalizePercentage(data.accuracy))
        );

        setText(
            "metric-precision",
            formatPercent(normalizePercentage(data.precision))
        );

        setText(
            "metric-recall",
            formatPercent(normalizePercentage(data.recall))
        );

        setText(
            "metric-f1",
            formatPercent(normalizePercentage(data.f1_score ?? data.f1))
        );

        renderConfusionMatrix(data.confusion_matrix);

        renderClassificationReport(data.classification_report);

        setText(
            "metrics-note",
            data.note || "Metrics are based on the supplied test split."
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
    const data = await getJSON(API.explain);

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

async function loadModelComparison() {
    const container = byId("model-comparison-container");

    try {
        const data = await getJSON(API.comparison);

        
        const models = (
    data.models ??
    data.results ??
    data.comparison ??
    []
).map(item => ({
    ...item,
    model: item.Model ?? item.model ?? item.model_name ?? item.name,
    accuracy: item.Accuracy ?? item.accuracy,
    precision: item["Attack Precision"] ?? item.precision,
    recall: item["Attack Recall"] ?? item.recall,
    f1_score: item["Attack F1"] ?? item.f1_score ?? item.f1
}));

        if (!Array.isArray(models) || !models.length) {
            if (container) {
                container.textContent =
                    data.message ||
                    "Model comparison results are not available.";
            }

            return;
        }

        if (container) {
            container.innerHTML = `
                <div class="table-wrapper">
                    <table class="data-table">
                        <thead>
                            <tr>
                                <th>Model</th>
                                <th>Accuracy</th>
                                <th>Precision</th>
                                <th>Recall</th>
                                <th>F1 Score</th>
                            </tr>
                        </thead>

                        <tbody>
                            ${models.map(model => `
                                <tr>
                                    <td>${escapeHTML(
                                        model.model ??
                                        model.model_name ??
                                        model.name ??
                                        "Model"
                                    )}</td>

                                    <td>${formatPercent(
                                        normalizePercentage(model.accuracy)
                                    )}</td>

                                    <td>${formatPercent(
                                        normalizePercentage(model.precision)
                                    )}</td>

                                    <td>${formatPercent(
                                        normalizePercentage(model.recall)
                                    )}</td>

                                    <td>${formatPercent(
                                        normalizePercentage(
                                            model.f1_score ?? model.f1
                                        )
                                    )}</td>
                                </tr>
                            `).join("")}
                        </tbody>
                    </table>
                </div>
            `;
        }

        const canvas = byId("model-comparison-chart");

        if (canvas) {
            await ensureChartJS();

            destroyChart(comparisonChart);

            comparisonChart = new window.Chart(canvas, {
                type: "bar",

                data: {
                    labels: models.map(model =>
                        model.model ??
                        model.model_name ??
                        model.name ??
                        "Model"
                    ),

                    datasets: [{
                        label: "Accuracy (%)",

                        data: models.map(model =>
                            normalizePercentage(model.accuracy)
                        ),

                        backgroundColor: "#55a7ff"
                    }]
                },

                options: {
                    responsive: true,
                    maintainAspectRatio: false,

                    plugins: {
                        legend: {
                            display: false
                        }
                    },

                    scales: {
                        y: {
                            beginAtZero: true,
                            max: 100
                        }
                    }
                }
            });
        }
    } catch (error) {
        console.warn("Model comparison error:", error.message);

        if (container) {
            container.textContent =
                "Model comparison data could not be loaded. Check the backend comparison API.";
        }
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

    const index = Number(indexInput.value);

    if (!Number.isInteger(index) || index < 0 || index >= 82332) {
        showAlert("Enter a test record index between 0 and 82331.");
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

            body: JSON.stringify({ index })
        });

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

resultContainer.innerHTML = `
    <div class="prediction-summary">

        <h3>Prediction: ${escapeHTML(prediction)}</h3>

        <p><strong>Test Record Index:</strong>
            ${formatNumber(index)}</p>

        <p><strong>Attack Category:</strong>
            ${escapeHTML(category)}</p>

        <p><strong>Binary Confidence:</strong>
            ${escapeHTML(confidence)}</p>

        <p><strong>Category Confidence:</strong>
            ${escapeHTML(categoryConfidence)}</p>

        <p><strong>Actual Traffic Label:</strong>
            ${escapeHTML(actualLabel)}</p>

        <p><strong>Actual Category:</strong>
            ${escapeHTML(data.actual_category ?? "Unknown")}</p>

        <p><strong>Prediction Correctness:</strong>
            ${escapeHTML(correctness)}</p>

        <p><strong>Severity:</strong>
            <span style="color:${severityColor};
                         font-weight:bold;">
                ${escapeHTML(severity)}
            </span>
        </p>

        <hr style="margin:16px 0; opacity:0.2;">

        <h4>Attack Description</h4>

        <p>${escapeHTML(
            data.description ?? "Not available"
        )}</p>

        <h4>Security Recommendation</h4>

        <p>${escapeHTML(
            data.recommendation ?? "Not available"
        )}</p>

        <p style="font-size:12px; opacity:0.7;">
            ${escapeHTML(data.note ?? "")}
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
            '<tr><td colspan="5">No prediction history available.</td></tr>';

        return;
    }

    body.innerHTML = predictionHistory.map(item => `
        <tr>
            <td>${escapeHTML(item.time)}</td>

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

    updateServerStatus("Checking connection...");

    const button = byId("refresh-dashboard");

    if (button) {
        button.disabled = true;
        button.textContent = "Refreshing...";
    }

    try {
        await checkBackend();

        await loadOverview();

        try {
            await loadTrafficCharts();
        } catch (error) {
            console.error(
                "Traffic charts could not load:",
                error
            );

            showChartNote(
                "traffic-chart",
                `Chart error: ${error.message}`
            );
        }

        try {
            await loadMetrics();
        } catch (error) {
            console.warn(
                "Metrics could not load:",
                error.message
            );
        }

        console.info(
            "NIDS dashboard refresh completed."
        );

    } catch (error) {
        updateServerStatus(
            "Connection error",
            false
        );

        showAlert(
            `Dashboard error: ${error.message}`
        );

        console.error(
            "Dashboard refresh failed:",
            error
        );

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

    if (
        input.value.trim() === "" ||
        !Number.isInteger(index) ||
        index < 0 ||
        index > 82331
    ) {
        container.textContent =
            "Enter a valid record index from 0 to 82331.";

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
                    index: index
                })
            }
        );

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

    if (
        input.value.trim() === "" ||
        !Number.isInteger(index) ||
        index < 0 ||
        index > 82331
    ) {
        container.textContent =
            "Enter a valid record index from 0 to 82331.";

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
                    index: index
                })
            }
        );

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