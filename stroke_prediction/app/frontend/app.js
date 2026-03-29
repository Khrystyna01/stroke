const API_URL = "http://127.0.0.1:8000/predict";

document.addEventListener("DOMContentLoaded", () => {
    const form = document.getElementById("predictionForm");

    if (form) {
        form.addEventListener("submit", async (e) => {
            e.preventDefault();

            const formData = new FormData(form);

            const payload = {
                gender: formData.get("gender"),
                age: parseFloat(formData.get("age")),
                hypertension: parseInt(formData.get("hypertension")),
                heart_disease: parseInt(formData.get("heart_disease")),
                ever_married: formData.get("ever_married"),
                work_type: formData.get("work_type"),
                Residence_type: formData.get("Residence_type"),
                avg_glucose_level: parseFloat(formData.get("avg_glucose_level")),
                bmi: parseFloat(formData.get("bmi")),
                smoking_status: formData.get("smoking_status")
            };

            try {
                const response = await fetch(API_URL, {
                    method: "POST",
                    headers: {
                        "Content-Type": "application/json"
                    },
                    body: JSON.stringify(payload)
                });

                const text = await response.text();

                if (!response.ok) {
                    throw new Error(`HTTP error! Status: ${response.status}. Body: ${text}`);
                }

                const result = JSON.parse(text);

                localStorage.setItem("predictionResult", JSON.stringify(result));
                localStorage.setItem("patientFormData", JSON.stringify(payload));

                window.location.href = "result.html";
            } catch (error) {
                console.error("Помилка при отриманні прогнозу:", error);
                alert("Не вдалося отримати прогноз. Перевір, чи запущений бекенд.");
            }
        });
    }
});

function loadResultPage() {
    const result = JSON.parse(localStorage.getItem("predictionResult"));

    if (!result) {
        window.location.href = "form.html";
        return;
    }

    const riskLevelEl = document.getElementById("riskLevel");
    const probabilityValueEl = document.getElementById("probabilityValue");
    const probabilityTextEl = document.getElementById("probabilityText");
    const gaugeProgressEl = document.getElementById("gaugeProgress");
    const resultDescriptionEl = document.getElementById("resultDescription");

    const probability = Number(result.probability_percent || 0);
    const clampedProbability = Math.max(0, Math.min(100, probability));

    if (riskLevelEl) {
        riskLevelEl.textContent = result.risk_level || "Невідомий ризик";
        riskLevelEl.classList.remove("low", "medium", "high");
    }

    if (probabilityValueEl) {
        probabilityValueEl.textContent = Math.round(clampedProbability);
    }

    if (probabilityTextEl) {
        probabilityTextEl.textContent = `${clampedProbability.toFixed(2)}%`;
    }

    let gaugeColor = "#22c55e";

    if (clampedProbability < 30) {
        if (riskLevelEl) {
            riskLevelEl.classList.add("low");
        }
        gaugeColor = "#22c55e";

        if (resultDescriptionEl) {
            resultDescriptionEl.textContent =
                "За введеними даними ризик інсульту оцінюється як низький.";
        }
    } else if (clampedProbability < 60) {
        if (riskLevelEl) {
            riskLevelEl.classList.add("medium");
        }
        gaugeColor = "#f59e0b";

        if (resultDescriptionEl) {
            resultDescriptionEl.textContent =
                "За введеними даними ризик інсульту оцінюється як середній.";
        }
    } else {
        if (riskLevelEl) {
            riskLevelEl.classList.add("high");
        }
        gaugeColor = "#ef4444";

        if (resultDescriptionEl) {
            resultDescriptionEl.textContent =
                "За введеними даними ризик інсульту оцінюється як високий.";
        }
    }

    if (gaugeProgressEl) {
        gaugeProgressEl.style.stroke = gaugeColor;
        gaugeProgressEl.style.strokeDashoffset = `${100 - clampedProbability}`;
    }
}

function goToFactors() {
    window.location.href = "factors.html";
}

function goBack() {
    window.location.href = "form.html";
}

function loadFactorsPage() {
    const result = JSON.parse(localStorage.getItem("predictionResult"));

    if (!result) {
        window.location.href = "form.html";
        return;
    }

    const grid = document.getElementById("factorsGrid");
    if (!grid) return;

    grid.innerHTML = "";

    const factors = Array.isArray(result.top_factors) ? result.top_factors : [];

    if (factors.length === 0) {
        grid.innerHTML = `
            <div class="factor-card">
                <h3>Фактори не виявлено</h3>
                <p>Серед основних медичних факторів не виявлено виражених ознак, що підвищують ризик інсульту для цього прогнозу.</p>
            </div>
        `;
        return;
    }

    factors.forEach((factor) => {
        const card = document.createElement("div");
        card.className = "factor-card";

        card.innerHTML = `
            <div class="factor-top">
                <h3>${factor.feature ?? "Фактор"}</h3>
            </div>
            <p>${factor.description ?? "Немає опису."}</p>
        `;

        grid.appendChild(card);
    });
}



// const API_URL = "http://127.0.0.1:8000/predict";
//
// document.addEventListener("DOMContentLoaded", () => {
//     const form = document.getElementById("predictionForm");
//
//     if (form) {
//         form.addEventListener("submit", async (e) => {
//             e.preventDefault();
//
//             const formData = new FormData(form);
//
//             const payload = {
//                 gender: formData.get("gender"),
//                 age: parseFloat(formData.get("age")),
//                 hypertension: parseInt(formData.get("hypertension")),
//                 heart_disease: parseInt(formData.get("heart_disease")),
//                 ever_married: formData.get("ever_married"),
//                 work_type: formData.get("work_type"),
//                 Residence_type: formData.get("Residence_type"),
//                 avg_glucose_level: parseFloat(formData.get("avg_glucose_level")),
//                 bmi: parseFloat(formData.get("bmi")),
//                 smoking_status: formData.get("smoking_status")
//             };
//
//             try {
//                 const response = await fetch(API_URL, {
//                     method: "POST",
//                     headers: {
//                         "Content-Type": "application/json"
//                     },
//                     body: JSON.stringify(payload)
//                 });
//
//                 const text = await response.text();
//
//                 if (!response.ok) {
//                     throw new Error(`HTTP error! Status: ${response.status}. Body: ${text}`);
//                 }
//
//                 const result = JSON.parse(text);
//
//                 localStorage.setItem("predictionResult", JSON.stringify(result));
//                 localStorage.setItem("patientFormData", JSON.stringify(payload));
//
//                 window.location.href = "/static/result.html";
//             } catch (error) {
//                 console.error("Помилка при отриманні прогнозу:", error);
//                 alert("Не вдалося отримати прогноз. Перевір, чи запущений бекенд.");
//             }
//         });
//     }
// });
//
// function loadResultPage() {
//     const result = JSON.parse(localStorage.getItem("predictionResult"));
//
//     if (!result) {
//         window.location.href = "/static/form.html";
//         return;
//     }
//
//     const riskLevelEl = document.getElementById("riskLevel");
//     const probabilityValueEl = document.getElementById("probabilityValue");
//     const probabilityTextEl = document.getElementById("probabilityText");
//     const gaugeProgressEl = document.getElementById("gaugeProgress");
//     const resultDescriptionEl = document.getElementById("resultDescription");
//
//     const probability = Number(result.probability_percent || 0);
//     const clampedProbability = Math.max(0, Math.min(100, probability));
//
//     if (riskLevelEl) {
//         riskLevelEl.textContent = result.risk_level || "Невідомий ризик";
//         riskLevelEl.classList.remove("low", "medium", "high");
//     }
//
//     if (probabilityValueEl) {
//         probabilityValueEl.textContent = Math.round(clampedProbability);
//     }
//
//     if (probabilityTextEl) {
//         probabilityTextEl.textContent = `${clampedProbability.toFixed(2)}%`;
//     }
//
//     let gaugeColor = "#22c55e";
//
//     if (clampedProbability < 30) {
//         if (riskLevelEl) {
//             riskLevelEl.classList.add("low");
//         }
//         gaugeColor = "#22c55e";
//
//         if (resultDescriptionEl) {
//             resultDescriptionEl.textContent =
//                 "За введеними даними ризик інсульту оцінюється як низький.";
//         }
//     } else if (clampedProbability < 60) {
//         if (riskLevelEl) {
//             riskLevelEl.classList.add("medium");
//         }
//         gaugeColor = "#f59e0b";
//
//         if (resultDescriptionEl) {
//             resultDescriptionEl.textContent =
//                 "За введеними даними ризик інсульту оцінюється як середній.";
//         }
//     } else {
//         if (riskLevelEl) {
//             riskLevelEl.classList.add("high");
//         }
//         gaugeColor = "#ef4444";
//
//         if (resultDescriptionEl) {
//             resultDescriptionEl.textContent =
//                 "За введеними даними ризик інсульту оцінюється як високий.";
//         }
//     }
//
//     if (gaugeProgressEl) {
//         gaugeProgressEl.style.stroke = gaugeColor;
//         gaugeProgressEl.style.strokeDashoffset = `${100 - clampedProbability}`;
//     }
// }
//
// function goToFactors() {
//     window.location.href = "/static/factors.html";
// }
//
// function goBack() {
//     window.location.href = "/static/form.html";
// }
//
// function loadFactorsPage() {
//     const result = JSON.parse(localStorage.getItem("predictionResult"));
//
//     if (!result) {
//         window.location.href = "/static/form.html";
//         return;
//     }
//
//     const grid = document.getElementById("factorsGrid");
//     if (!grid) return;
//
//     grid.innerHTML = "";
//
//     const factors = Array.isArray(result.top_factors) ? result.top_factors : [];
//
//     if (factors.length === 0) {
//         grid.innerHTML = `
//             <div class="factor-card">
//                 <h3>Фактори не виявлено</h3>
//                 <p>Серед основних медичних факторів не виявлено виражених ознак, що підвищують ризик інсульту для цього прогнозу.</p>
//             </div>
//         `;
//         return;
//     }
//
//     factors.forEach((factor) => {
//         const card = document.createElement("div");
//         card.className = "factor-card";
//
//         card.innerHTML = `
//             <div class="factor-top">
//                 <h3>${factor.feature ?? "Фактор"}</h3>
//             </div>
//             <p>${factor.description ?? "Немає опису."}</p>
//         `;
//
//         grid.appendChild(card);
//     });
// }