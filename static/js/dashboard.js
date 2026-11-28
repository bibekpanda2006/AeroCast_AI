
const stationSelect = document.getElementById("stationSelect");
const dateSelect = document.getElementById("dateSelect");
const loadButton = document.getElementById("loadButton");

const currentPM25 = document.getElementById("currentPM25");
const predictedPM25 = document.getElementById("predictedPM25");
const weatherValue = document.getElementById("weatherValue");
const observationInfo = document.getElementById("observationInfo");
const forecastInfo = document.getElementById("forecastInfo");
const weatherInfo = document.getElementById("weatherInfo");
const actualPM25 = document.getElementById("actualPM25");
const actualInfo = document.getElementById("actualInfo");
const message = document.getElementById("dashboardMessage");

let historyChart = null;
let forecastChart = null;

function showMessage(text, isError = false) {
    message.textContent = text;
    message.style.color = isError ? "#dc3545" : "#64748b";
}

async function fetchJSON(url) {
    const response = await fetch(url);
    const data = await response.json();

    if (!response.ok) {
        throw new Error(data.error || "Unable to retrieve data");
    }

    return data;
}

// --------------------------------------------------
// 1. LOAD MONITORING STATIONS
// --------------------------------------------------

async function loadStations() {
    try {
        showMessage("Loading monitoring stations...");

        const data = await fetchJSON("/api/stations");

        stationSelect.innerHTML = "";

        data.stations.forEach(station => {
            const option = document.createElement("option");
            option.value = station;
            option.textContent = station;
            stationSelect.appendChild(option);
        });

        await Promise.all([
            loadStationSummary(),
            loadModelInfo()
        ]);

        await loadObservations();

    } catch (error) {
        showMessage(error.message, true);
    }
}

// --------------------------------------------------
// 2. LOAD HISTORICAL OBSERVATION OPTIONS
// --------------------------------------------------

async function loadObservations() {
    try {
        const station = stationSelect.value;

        if (!station) return;

        showMessage("Loading historical observation range...");

        const data = await fetchJSON(
            `/api/observations?station=${encodeURIComponent(station)}`
        );

        // Dataset timestamps are timezone-naive historical timestamps.
        // Keep their original clock time; do not convert using toISOString().
        const firstDate = data.first_observation.slice(0, 16);
        const lastDate = data.last_observation.slice(0, 16);

        dateSelect.min = firstDate;
        dateSelect.max = lastDate;
        dateSelect.step = 3600;

        const preferredDate = "2019-09-01T12:00";

        if (
            preferredDate >= firstDate &&
            preferredDate <= lastDate
        ) {
            dateSelect.value = preferredDate;
        } else {
            dateSelect.value = lastDate;
        }

        showMessage(
            `${station}: ${Number(data.available_records).toLocaleString("en-IN")} historical records available.`
        );

        await Promise.all([
            loadForecast(),
            loadHistory()
        ]);

    } catch (error) {
        showMessage(error.message, true);
    }
}


// --------------------------------------------------
// 3. LOAD ONE-HOUR FORECAST
// --------------------------------------------------

async function loadForecast() {
    try {
        loadButton.disabled = true;
        showMessage("Calculating one-hour historical forecast...");

        const station = stationSelect.value;
        const timestamp = dateSelect.value;

        const url =
            `/api/forecast?station=${encodeURIComponent(station)}` +
            `&timestamp=${encodeURIComponent(timestamp)}`;

        const data = await fetchJSON(url);
        populateScenarioWeather(data);

        currentPM25.textContent =
            `${Number(data.current_pm25).toFixed(2)} µg/m³`;

        predictedPM25.textContent =
            `${Number(data.predicted_pm25).toFixed(2)} µg/m³`;

        weatherValue.textContent =
            `${Number(data.temperature).toFixed(1)} °C`;

        observationInfo.textContent =
            `${data.station} · ${data.observation_time}`;

        forecastInfo.textContent =
            `Predicted for ${data.forecast_time}`;

        weatherInfo.textContent =
            `Humidity: ${data.relative_humidity}% | Wind: ${data.wind_speed}`;

        if (data.actual_next_hour_pm25 !== null &&
            data.actual_next_hour_pm25 !== undefined) {

            actualPM25.textContent =
                `${Number(data.actual_next_hour_pm25).toFixed(2)} µg/m³`;

            actualInfo.textContent = "Recorded next-hour observation";

        } else {
            actualPM25.textContent = "N/A";
            actualInfo.textContent = "No recorded next-hour value";
        }

        updateForecastChart(
            Number(data.predicted_pm25),
            data.actual_next_hour_pm25
        );

        showMessage(
            `${data.model} | Historical research data | Calibration α = ${data.alpha}`
        );

    } catch (error) {
        showMessage(error.message, true);
    } finally {
        loadButton.disabled = false;
    }
}

// --------------------------------------------------
// 4. MULTI-STATION COMPARISON
// --------------------------------------------------

async function loadStationSummary() {
    try {
        const data = await fetchJSON("/api/station-summary");

        const container = document.getElementById("stationComparison");
        container.innerHTML = "";

        data.stations.forEach(station => {
            const card = document.createElement("div");
            card.className = "col-md-4";

            const inner = document.createElement("div");
            inner.className = "station-stat-card h-100";

            const title = document.createElement("h5");
            title.textContent = station.station;

            const latest = document.createElement("h3");
            latest.textContent =
                `${Number(station.latest_pm25).toFixed(2)} µg/m³`;

            const latestLabel = document.createElement("p");
            latestLabel.textContent = "Latest historical PM2.5";

            const stats = document.createElement("div");
            stats.className = "station-details";

            stats.innerHTML = `
                <div><span>Historical mean</span><strong>${Number(station.mean_pm25).toFixed(2)}</strong></div>
                <div><span>Historical maximum</span><strong>${Number(station.max_pm25).toFixed(2)}</strong></div>
                <div><span>Records</span><strong>${Number(station.records).toLocaleString("en-IN")}</strong></div>
            `;

            const date = document.createElement("small");
            date.textContent = `Last observation: ${station.latest_observation}`;

            inner.append(title, latest, latestLabel, stats, date);
            card.appendChild(inner);
            container.appendChild(card);
        });

    } catch (error) {
        console.error("Station summary error:", error);
        document.getElementById("stationComparison").textContent =
            "Unable to load station statistics.";
    }
}

// --------------------------------------------------
// 5. HISTORICAL PM2.5 TREND CHART
// --------------------------------------------------

async function loadHistory() {
    try {
        const station = stationSelect.value;

        const data = await fetchJSON(
            `/api/history?station=${encodeURIComponent(station)}&limit=300`
        );

        const labels = data.records.map(record =>
            new Date(record.timestamp).toLocaleDateString("en-IN", {
                day: "2-digit",
                month: "short",
                year: "2-digit"
            })
        );

        const values = data.records.map(record =>
            Number(record.pm25)
        );

        const ctx = document.getElementById("historyChart");

        if (historyChart) {
            historyChart.destroy();
        }

        historyChart = new Chart(ctx, {
            type: "line",

            data: {
                labels: labels,
                datasets: [{
                    label: "Historical PM2.5",
                    data: values,
                    borderColor: "#0d9488",
                    backgroundColor: "rgba(13, 148, 136, 0.12)",
                    borderWidth: 2,
                    pointRadius: 1.5,
                    pointHoverRadius: 5,
                    fill: true,
                    tension: 0.25
                }]
            },

            options: {
                responsive: true,
                maintainAspectRatio: false,

                interaction: {
                    intersect: false,
                    mode: "index"
                },

                plugins: {
                    legend: {
                        display: true
                    },
                    tooltip: {
                        callbacks: {
                            label: context =>
                                `PM2.5: ${context.parsed.y.toFixed(2)} µg/m³`
                        }
                    }
                },

                scales: {
                    x: {
                        ticks: {
                            maxTicksLimit: 10
                        },
                        title: {
                            display: true,
                            text: "Historical date"
                        }
                    },
                    y: {
                        beginAtZero: true,
                        title: {
                            display: true,
                            text: "PM2.5 (µg/m³)"
                        }
                    }
                }
            }
        });

    } catch (error) {
        console.error("History chart error:", error);
    }
}

// --------------------------------------------------
// 6. FORECAST VS ACTUAL CHART
// --------------------------------------------------

function updateForecastChart(predicted, actual) {
    const ctx = document.getElementById("forecastChart");

    if (forecastChart) {
        forecastChart.destroy();
    }

    const labels = ["Model forecast", "Recorded actual"];

    const values = [
        predicted,
        actual === null || actual === undefined
            ? null
            : Number(actual)
    ];

    forecastChart = new Chart(ctx, {
        type: "bar",

        data: {
            labels: labels,

            datasets: [{
                label: "PM2.5 (µg/m³)",
                data: values,
                backgroundColor: ["#0d9488", "#64748b"],
                borderRadius: 8,
                maxBarThickness: 75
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
                    title: {
                        display: true,
                        text: "PM2.5 (µg/m³)"
                    }
                }
            }
        }
    });
}

// --------------------------------------------------
// 7. MODEL INFORMATION PANEL
// --------------------------------------------------

async function loadModelInfo() {
    try {
        const data = await fetchJSON("/api/model-info");

        const container = document.getElementById("modelInfo");
        container.innerHTML = "";

        const items = [
            ["Model", data.model],
            ["Model type", data.model_type],
            ["Forecast horizon", data.forecast_horizon],
            ["Input features", data.feature_count],
            ["Training records", Number(data.training_records).toLocaleString("en-IN")],
            ["Calibration factor", data.calibration_alpha],
            ["Dataset records", Number(data.dataset_records).toLocaleString("en-IN")],
            ["Monitoring stations", data.stations.length],
            ["Dataset period", `${data.dataset_start} to ${data.dataset_end}`]
        ];

        items.forEach(([label, value]) => {
            const column = document.createElement("div");
            column.className = "col-md-4";

            const card = document.createElement("div");
            card.className = "model-info-card";

            const heading = document.createElement("small");
            heading.textContent = label;

            const content = document.createElement("h6");
            content.textContent = value;

            card.append(heading, content);
            column.appendChild(card);
            container.appendChild(column);
        });

    } catch (error) {
        console.error("Model information error:", error);
        document.getElementById("modelInfo").textContent =
            "Unable to load model information.";
    }
}

// --------------------------------------------------
// 8. EVENT LISTENERS
// --------------------------------------------------

stationSelect.addEventListener("change", async () => {
    await loadObservations();
});

loadButton.addEventListener("click", loadForecast);


// --------------------------------------------------
// 9. EXPLAINABLE AI - GLOBAL FEATURE IMPORTANCE
// --------------------------------------------------

let featureImportanceChart = null;

async function initializeFeatureImportance() {

    const canvas = document.getElementById("featureImportanceChart");
    const status = document.getElementById("featureImportanceStatus");

    if (!canvas || !status) return;

    try {

        status.textContent = "Loading model feature importance...";

        const data = await fetchJSON("/api/feature-importance");

        if (data.status !== "success" || !data.features.length) {
            throw new Error("Feature importance data is unavailable.");
        }

        const features = data.features;

        // API already sorts features from highest to lowest importance.
        const labels = features.map(item => item.feature);
        const values = features.map(item => item.percentage);

        if (featureImportanceChart) {
            featureImportanceChart.destroy();
        }

        featureImportanceChart = new Chart(canvas, {

            type: "bar",

            data: {
                labels: labels,

                datasets: [{
                    label: "Feature Importance (%)",
                    data: values,

                    backgroundColor: "rgba(13, 148, 136, 0.75)",
                    borderColor: "#0d9488",
                    borderWidth: 1,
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
                    },

                    tooltip: {
                        callbacks: {
                            label: context =>
                                `Importance: ${context.raw.toFixed(2)}%`
                        }
                    }
                },

                scales: {

                    x: {
                        beginAtZero: true,

                        title: {
                            display: true,
                            text: "Feature Importance (%)"
                        },

                        ticks: {
                            callback: value => `${value}%`
                        }
                    },

                    y: {
                        ticks: {
                            autoSkip: false,
                            font: {
                                size: 11
                            }
                        }
                    }
                }
            }
        });

        status.textContent =
            `${data.total_features} features analyzed | Method: ${data.method}`;

    } catch (error) {

        console.error("Explainable AI error:", error);

        status.textContent =
            "Unable to load feature importance. Please check the API.";
    }
}


// --------------------------------------------------
// 10. POLLUTION EPISODE INTELLIGENCE
// --------------------------------------------------

let pollutionStationChart = null;

const episodeStationFilter =
    document.getElementById("episodeStationFilter");

async function loadPollutionAnalysis() {

    const status = document.getElementById("episodeTableStatus");

    try {

        status.textContent = "Loading pollution episode analysis...";

        const data = await fetchJSON("/api/pollution-summary");

        // Summary metrics
        document.getElementById("totalEpisodes").textContent =
            Number(data.total_episodes).toLocaleString("en-IN");

        document.getElementById("totalElevatedHours").textContent =
            Number(data.total_elevated_hours).toLocaleString("en-IN");

        document.getElementById("overallElevatedPercentage").textContent =
            `${Number(data.overall_elevated_percentage).toFixed(2)}%`;

        document.getElementById("episodeThreshold").textContent =
            `${Number(data.threshold).toFixed(0)}`;

        // Populate station filter
        episodeStationFilter.innerHTML =
            '<option value="">All stations</option>';

        data.stations.forEach(station => {

            const option = document.createElement("option");

            option.value = station.station;
            option.textContent = station.station;

            episodeStationFilter.appendChild(option);

        });

        // Station comparison chart
        const labels = data.stations.map(
            station => station.station
        );

        const percentages = data.stations.map(
            station => Number(station.elevated_percentage)
        );

        const ctx = document.getElementById(
            "pollutionStationChart"
        );

        if (pollutionStationChart) {
            pollutionStationChart.destroy();
        }

        pollutionStationChart = new Chart(ctx, {

            type: "bar",

            data: {
                labels: labels,

                datasets: [{
                    label: "Elevated rolling-average hours (%)",
                    data: percentages,
                    backgroundColor: "rgba(13, 148, 136, 0.75)",
                    borderColor: "#0d9488",
                    borderWidth: 1,
                    borderRadius: 6
                }]
            },

            options: {

                indexAxis: "y",

                responsive: true,
                maintainAspectRatio: false,

                plugins: {

                    legend: {
                        display: false
                    },

                    tooltip: {
                        callbacks: {
                            label: context =>
                                `${context.raw.toFixed(2)}% of valid hours`
                        }
                    }
                },

                scales: {

                    x: {
                        beginAtZero: true,
                        max: 100,

                        title: {
                            display: true,
                            text: "Elevated hours (%)"
                        },

                        ticks: {
                            callback: value => `${value}%`
                        }
                    },

                    y: {
                        ticks: {
                            autoSkip: false
                        }
                    }
                }
            }
        });

        status.textContent =
            `${data.total_episodes} historical episodes identified across ${data.station_count} stations.`;

        // Load episode details
        await loadEpisodeTable();

    } catch (error) {

        console.error("Pollution analysis error:", error);

        status.textContent =
            "Unable to load pollution analysis.";

    }
}


// --------------------------------------------------
// 11. HISTORICAL EPISODE TABLE
// --------------------------------------------------

async function loadEpisodeTable() {

    const station = episodeStationFilter.value;

    const tbody = document.getElementById("episodeTableBody");
    const status = document.getElementById("episodeTableStatus");

    try {

        tbody.innerHTML = "";

        status.textContent = "Loading episode records...";

        let url = "/api/pollution-episodes?limit=100";

        if (station) {
            url += `&station=${encodeURIComponent(station)}`;
        }

        const data = await fetchJSON(url);

        if (!data.episodes.length) {

            const row = document.createElement("tr");
            const cell = document.createElement("td");

            cell.colSpan = 6;
            cell.textContent = "No qualifying episodes found.";

            row.appendChild(cell);
            tbody.appendChild(row);

            status.textContent = "No episodes available.";

            return;
        }

        data.episodes.forEach(episode => {

            const row = document.createElement("tr");

            const duration = Number(episode.duration_hours);

            const days = Math.floor(duration / 24);
            const hours = duration % 24;

            const values = [
                episode.station,
                new Date(episode.start_time).toLocaleString("en-IN"),
                new Date(episode.end_time).toLocaleString("en-IN"),
                `${days}d ${hours}h`,
                `${Number(episode.average_rolling_24h).toFixed(2)} µg/m³`,
                `${Number(episode.peak_rolling_24h).toFixed(2)} µg/m³`
            ];

            values.forEach(value => {

                const cell = document.createElement("td");

                cell.textContent = value;

                row.appendChild(cell);

            });

            tbody.appendChild(row);

        });

        status.textContent =
            `Showing ${data.returned_episodes} of ${data.total_matching_episodes} matching episodes.`;

    } catch (error) {

        console.error("Episode table error:", error);

        status.textContent =
            "Unable to load historical episode records.";

        tbody.innerHTML = `
            <tr>
                <td colspan="6" class="text-danger">
                    Failed to retrieve episode data.
                </td>
            </tr>
        `;
    }
}


// --------------------------------------------------
// 12. POLLUTION ANALYSIS EVENT LISTENER
// --------------------------------------------------

episodeStationFilter.addEventListener(
    "change",
    loadEpisodeTable
);



// --------------------------------------------------
// 10. START DASHBOARD
// --------------------------------------------------

loadStations();
initializeFeatureImportance();
loadPollutionAnalysis();



// --------------------------------------------------
// 13. COUNTERFACTUAL WEATHER SCENARIO SIMULATOR
// --------------------------------------------------

const scenarioAT = document.getElementById("scenarioAT");
const scenarioBP = document.getElementById("scenarioBP");
const scenarioRH = document.getElementById("scenarioRH");
const scenarioWS = document.getElementById("scenarioWS");
const scenarioSR = document.getElementById("scenarioSR");
const scenarioWD = document.getElementById("scenarioWD");

const runScenarioButton =
    document.getElementById("runScenarioButton");

const resetScenarioButton =
    document.getElementById("resetScenarioButton");

const scenarioMessage =
    document.getElementById("scenarioMessage");

const scenarioResults =
    document.getElementById("scenarioResults");

let originalScenarioWeather = null;
let scenarioStation = null;
let scenarioTimestamp = null;


// Load original weather values from the selected observation.
function populateScenarioWeather(data) {

    originalScenarioWeather = {
        AT: Number(data.temperature),
        BP: Number(data.pressure),
        RH: Number(data.relative_humidity),
        WS: Number(data.wind_speed),
        SR: Number(data.solar_radiation),
        WD: Number(data.wind_direction)
    };

    scenarioStation = data.station;
    scenarioTimestamp = data.observation_time;

    scenarioAT.value = originalScenarioWeather.AT;
    scenarioBP.value = originalScenarioWeather.BP;
    scenarioRH.value = originalScenarioWeather.RH;
    scenarioWS.value = originalScenarioWeather.WS;
    scenarioSR.value = originalScenarioWeather.SR;
    scenarioWD.value = originalScenarioWeather.WD;

    scenarioResults.style.display = "none";

    scenarioMessage.textContent =
        "Original historical weather values loaded. Adjust the values to test a scenario.";

    scenarioMessage.style.color = "#64748b";
}


// Collect the user's scenario values.
function getScenarioWeather() {

    const weather = {
        AT: Number(scenarioAT.value),
        BP: Number(scenarioBP.value),
        RH: Number(scenarioRH.value),
        WS: Number(scenarioWS.value),
        SR: Number(scenarioSR.value),
        WD: Number(scenarioWD.value)
    };

    const inputs = [
        scenarioAT,
        scenarioBP,
        scenarioRH,
        scenarioWS,
        scenarioSR,
        scenarioWD
    ];

    if (inputs.some(input => input.value.trim() === "")) {
        throw new Error("Please enter all six weather values.");
    }

    if (Object.values(weather).some(value => !Number.isFinite(value))) {
        throw new Error("Please enter valid numerical weather values.");
    }

    return weather;
}


// Run the counterfactual simulation.
async function runWeatherScenario() {

    try {

        if (!originalScenarioWeather) {
            throw new Error("Load a historical forecast first.");
        }

        runScenarioButton.disabled = true;

        scenarioMessage.textContent =
            "Running weather scenario simulation...";

        scenarioResults.style.display = "none";

        const weather = getScenarioWeather();

        const response = await fetch("/api/simulate", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                station: scenarioStation,
                timestamp: scenarioTimestamp,
                weather: weather
            })

        });

        const data = await response.json();

        if (!response.ok || data.status !== "success") {
            throw new Error(data.error || "Scenario simulation failed.");
        }

        // Display comparison results.
        document.getElementById("scenarioBaseline").textContent =
            `${Number(data.baseline.predicted_pm25).toFixed(2)} µg/m³`;

        document.getElementById("scenarioPrediction").textContent =
            `${Number(data.scenario.predicted_pm25).toFixed(2)} µg/m³`;

        const difference =
            
            Number(data.comparison.pm25_difference);

        document.getElementById("scenarioDifference").textContent =
            `${difference > 0 ? "+" : ""}${difference.toFixed(2)} µg/m³`;

        document.getElementById("scenarioDirection").textContent =
            data.comparison.direction;

        document.getElementById("scenarioInterpretation").textContent =
            "This is a model-based what-if estimate using modified historical weather inputs. It does not establish that weather changes caused the predicted pollution difference.";

        scenarioResults.style.display = "block";

        scenarioMessage.textContent =
            "Scenario simulation completed successfully.";

        scenarioMessage.style.color = "#0d9488";

    } catch (error) {

        console.error("Scenario simulation error:", error);

        scenarioMessage.textContent = error.message;
        scenarioMessage.style.color = "#dc3545";

    } finally {

        runScenarioButton.disabled = false;

    }
}


// Restore original historical weather values.
function resetWeatherScenario() {

    if (!originalScenarioWeather) {
        scenarioMessage.textContent =
            "Load a historical forecast first.";
        return;
    }

    scenarioAT.value = originalScenarioWeather.AT;
    scenarioBP.value = originalScenarioWeather.BP;
    scenarioRH.value = originalScenarioWeather.RH;
    scenarioWS.value = originalScenarioWeather.WS;
    scenarioSR.value = originalScenarioWeather.SR;
    scenarioWD.value = originalScenarioWeather.WD;

    scenarioResults.style.display = "none";

    scenarioMessage.textContent =
        "Original historical weather values restored.";

    scenarioMessage.style.color = "#64748b";
}


// Simulator event listeners.
if (runScenarioButton && resetScenarioButton) {

    runScenarioButton.addEventListener(
        "click",
        runWeatherScenario
    );

    resetScenarioButton.addEventListener(
        "click",
        resetWeatherScenario
    );

}
