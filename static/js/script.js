// ============================================================
// ELEMENTS
// ============================================================

const fileInput =
    document.getElementById("fileInput");

const dropZone =
    document.getElementById("dropZone");

const uploadCard =
    document.getElementById("uploadCard");

const previewContainer =
    document.getElementById("previewContainer");

const imagePreview =
    document.getElementById("imagePreview");

const fileName =
    document.getElementById("fileName");

const analyzeButton =
    document.getElementById("analyzeButton");

const removeButton =
    document.getElementById("removeButton");

const loadingCard =
    document.getElementById("loadingCard");

const resultDashboard =
    document.getElementById("resultDashboard");

const newAnalysisButton =
    document.getElementById("newAnalysisButton");

const errorMessage =
    document.getElementById("errorMessage");


// Result elements

const predictionName =
    document.getElementById("predictionName");

const confidenceValue =
    document.getElementById("confidenceValue");

const confidenceFill =
    document.getElementById("confidenceFill");

const alzheimersProbability =
    document.getElementById(
        "alzheimersProbability"
    );

const mciProbability =
    document.getElementById(
        "mciProbability"
    );

const normalProbability =
    document.getElementById(
        "normalProbability"
    );

const alzheimersBar =
    document.getElementById(
        "alzheimersBar"
    );

const mciBar =
    document.getElementById(
        "mciBar"
    );

const normalBar =
    document.getElementById(
        "normalBar"
    );

const predictionCard =
    document.getElementById(
        "predictionCard"
    );

const resultIcon =
    document.getElementById(
        "resultIcon"
    );


// ============================================================
// SELECT FILE
// ============================================================

fileInput.addEventListener(
    "change",
    function () {

        if (
            this.files &&
            this.files.length > 0
        ) {

            handleFile(
                this.files[0]
            );

        }

    }
);


// ============================================================
// DRAG & DROP
// ============================================================

dropZone.addEventListener(
    "dragover",
    function (event) {

        event.preventDefault();

        dropZone.classList.add(
            "dragover"
        );

    }
);


dropZone.addEventListener(
    "dragleave",
    function () {

        dropZone.classList.remove(
            "dragover"
        );

    }
);


dropZone.addEventListener(
    "drop",
    function (event) {

        event.preventDefault();

        dropZone.classList.remove(
            "dragover"
        );

        const files =
            event.dataTransfer.files;

        if (
            files &&
            files.length > 0
        ) {

            handleFile(
                files[0]
            );

        }

    }
);


// ============================================================
// HANDLE FILE
// ============================================================

function handleFile(file) {

    clearError();


    // Check image type

    if (
        !file.type.startsWith(
            "image/"
        )
    ) {

        showError(
            "Please select a valid MRI image."
        );

        return;

    }


    // Create preview

    const reader =
        new FileReader();


    reader.onload =
        function (event) {

            imagePreview.src =
                event.target.result;

            fileName.textContent =
                file.name;

            dropZone.classList.add(
                "hidden"
            );

            previewContainer.classList.remove(
                "hidden"
            );

        };


    reader.readAsDataURL(file);

}


// ============================================================
// REMOVE IMAGE
// ============================================================

removeButton.addEventListener(
    "click",
    resetApplication
);


// ============================================================
// ANALYZE
// ============================================================

analyzeButton.addEventListener(
    "click",
    analyzeMRI
);


async function analyzeMRI() {

    if (
        !fileInput.files ||
        fileInput.files.length === 0
    ) {

        showError(
            "Please select an MRI image first."
        );

        return;

    }


    const file =
        fileInput.files[0];


    // Hide upload

    uploadCard.classList.add(
        "hidden"
    );


    // Show loading

    loadingCard.classList.remove(
        "hidden"
    );


    clearError();


    const formData =
        new FormData();


    formData.append(
        "file",
        file
    );


    try {

        const response =
            await fetch(
                "/predict",
                {
                    method: "POST",
                    body: formData
                }
            );


        const data =
            await response.json();


        if (
            !response.ok ||
            !data.success
        ) {

            throw new Error(
                data.error ||
                "Prediction failed."
            );

        }


        displayResult(data);


    }

    catch (error) {

        loadingCard.classList.add(
            "hidden"
        );

        uploadCard.classList.remove(
            "hidden"
        );

        showError(
            error.message
        );

    }

}


// ============================================================
// DISPLAY RESULT
// ============================================================

function displayResult(data) {

    loadingCard.classList.add(
        "hidden"
    );


    resultDashboard.classList.remove(
        "hidden"
    );


    const prediction =
        data.prediction;


    const confidence =
        Number(
            data.confidence
        );


    const probabilities =
        data.probabilities;


    // --------------------------------------------------------
    // MAIN PREDICTION
    // --------------------------------------------------------

    predictionName.textContent =
        prediction;


    confidenceValue.textContent =
        confidence.toFixed(2) + "%";


    confidenceFill.style.width =
        confidence + "%";


    // --------------------------------------------------------
    // PROBABILITIES
    // --------------------------------------------------------

    const alzheimers =
        Number(
            probabilities.Alzheimers || 0
        );

    const mci =
        Number(
            probabilities.MCI || 0
        );

    const normal =
        Number(
            probabilities.Normal || 0
        );


    alzheimersProbability.textContent =
        alzheimers.toFixed(2) + "%";


    mciProbability.textContent =
        mci.toFixed(2) + "%";


    normalProbability.textContent =
        normal.toFixed(2) + "%";


    // Bars

    setTimeout(
        function () {

            alzheimersBar.style.width =
                alzheimers + "%";

            mciBar.style.width =
                mci + "%";

            normalBar.style.width =
                normal + "%";

        },
        100
    );


    // --------------------------------------------------------
    // PREDICTION COLOR
    // --------------------------------------------------------

    updatePredictionStyle(
        prediction
    );

}


// ============================================================
// PREDICTION STYLE
// ============================================================

function updatePredictionStyle(
    prediction
) {

    predictionCard.classList.remove(
        "prediction-alzheimers",
        "prediction-mci",
        "prediction-normal"
    );


    if (
        prediction ===
        "Alzheimers"
    ) {

        predictionCard.style.background =
            "linear-gradient(135deg, #fef2f2, #fff7ed)";

        predictionName.style.color =
            "#dc2626";

        resultIcon.textContent =
            "!";

        resultIcon.style.background =
            "#fee2e2";

        resultIcon.style.color =
            "#dc2626";

    }

    else if (
        prediction ===
        "MCI"
    ) {

        predictionCard.style.background =
            "linear-gradient(135deg, #fffbeb, #fff7ed)";

        predictionName.style.color =
            "#d97706";

        resultIcon.textContent =
            "!";

        resultIcon.style.background =
            "#fef3c7";

        resultIcon.style.color =
            "#d97706";

    }

    else {

        predictionCard.style.background =
            "linear-gradient(135deg, #f0fdf4, #eff6ff)";

        predictionName.style.color =
            "#16a34a";

        resultIcon.textContent =
            "✓";

        resultIcon.style.background =
            "#dcfce7";

        resultIcon.style.color =
            "#16a34a";

    }

}


// ============================================================
// NEW ANALYSIS
// ============================================================

newAnalysisButton.addEventListener(
    "click",
    resetApplication
);


function resetApplication() {

    fileInput.value = "";

    imagePreview.src = "";

    fileName.textContent =
        "MRI image";


    dropZone.classList.remove(
        "hidden"
    );


    previewContainer.classList.add(
        "hidden"
    );


    uploadCard.classList.remove(
        "hidden"
    );


    loadingCard.classList.add(
        "hidden"
    );


    resultDashboard.classList.add(
        "hidden"
    );


    alzheimersBar.style.width =
        "0%";

    mciBar.style.width =
        "0%";

    normalBar.style.width =
        "0%";


    confidenceFill.style.width =
        "0%";


    clearError();

}


// ============================================================
// ERROR MESSAGE
// ============================================================

function showError(message) {

    errorMessage.textContent =
        "⚠ " + message;

    errorMessage.classList.remove(
        "hidden"
    );

}


function clearError() {

    errorMessage.textContent = "";

    errorMessage.classList.add(
        "hidden"
    );

}