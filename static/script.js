document.addEventListener("DOMContentLoaded", function () {

    console.log("✅ Alzheimer MRI interface loaded");


    // =========================================================
    // ELEMENTS
    // =========================================================

    const fileInput = document.getElementById("fileInput");
    const uploadArea = document.getElementById("uploadArea");

    const previewContainer =
        document.getElementById("previewContainer");

    const imagePreview =
        document.getElementById("imagePreview");

    const fileName =
        document.getElementById("fileName");

    const analyzeButton =
        document.getElementById("analyzeButton");

    const loading =
        document.getElementById("loading");

    const resultCard =
        document.getElementById("resultCard");

    const uploadAnother =
        document.getElementById("uploadAnother");


    // =========================================================
    // CHECK ELEMENTS
    // =========================================================

    if (!fileInput) {
        console.error("❌ fileInput not found");
        return;
    }

    if (!uploadArea) {
        console.error("❌ uploadArea not found");
        return;
    }

    console.log("✅ Upload elements found");


    // =========================================================
    // CLICK UPLOAD AREA
    // =========================================================

    uploadArea.addEventListener("click", function () {

        console.log("📁 Upload area clicked");

        fileInput.click();

    });


    // =========================================================
    // FILE SELECTED
    // =========================================================

    fileInput.addEventListener("change", function () {

        console.log("📂 File selection changed");

        if (!fileInput.files || fileInput.files.length === 0) {

            console.log("⚠️ No file selected");

            return;
        }

        const file = fileInput.files[0];

        console.log("Selected file:", file.name);


        // -----------------------------------------------------
        // CHECK IMAGE
        // -----------------------------------------------------

        if (!file.type.startsWith("image/")) {

            alert(
                "Please select a valid JPG, JPEG or PNG image."
            );

            fileInput.value = "";

            return;
        }


        // -----------------------------------------------------
        // SHOW FILE NAME
        // -----------------------------------------------------

        fileName.textContent =
            "Selected: " + file.name;


        // -----------------------------------------------------
        // SHOW IMAGE PREVIEW
        // -----------------------------------------------------

        const reader = new FileReader();

        reader.onload = function (event) {

            imagePreview.src =
                event.target.result;

            previewContainer.style.display =
                "block";

        };

        reader.readAsDataURL(file);


        // -----------------------------------------------------
        // ENABLE ANALYZE BUTTON
        // -----------------------------------------------------

        analyzeButton.disabled = false;

        analyzeButton.classList.add("active");


        // Hide previous result

        resultCard.style.display = "none";


        console.log("✅ Image ready for analysis");

    });


    // =========================================================
    // ANALYZE MRI
    // =========================================================

    analyzeButton.addEventListener("click", async function () {

        if (!fileInput.files || fileInput.files.length === 0) {

            alert("Please select an MRI image first.");

            return;
        }

        const file = fileInput.files[0];


        // -----------------------------------------------------
        // LOADING STATE
        // -----------------------------------------------------

        analyzeButton.disabled = true;

        loading.style.display = "block";

        resultCard.style.display = "none";


        // -----------------------------------------------------
        // FORM DATA
        // -----------------------------------------------------

        const formData = new FormData();

        formData.append("file", file);


        try {

            console.log("🧠 Sending image to Flask...");


            // -------------------------------------------------
            // SEND TO FLASK
            // -------------------------------------------------

            const response = await fetch(
                "/predict",
                {
                    method: "POST",
                    body: formData
                }
            );


            if (!response.ok) {

                throw new Error(
                    "Server returned HTTP " +
                    response.status
                );

            }


            const data =
                await response.json();


            console.log(
                "📊 Prediction:",
                data
            );


            if (!data.success) {

                throw new Error(
                    data.error ||
                    "Prediction failed."
                );

            }


            // -------------------------------------------------
            // DISPLAY RESULT
            // -------------------------------------------------

            showResult(data);


        } catch (error) {

            console.error(
                "❌ Prediction error:",
                error
            );

            alert(
                "Unable to analyze the image.\n\n" +
                error.message
            );

        } finally {

            loading.style.display = "none";

            analyzeButton.disabled = false;

        }

    });


    // =========================================================
    // DISPLAY RESULT
    // =========================================================

    function showResult(data) {

        const prediction =
            data.prediction;

        const confidence =
            Number(data.confidence);


        // -----------------------------------------------------
        // TEXT
        // -----------------------------------------------------

        document.getElementById(
            "prediction"
        ).textContent = prediction;


        document.getElementById(
            "confidence"
        ).textContent =
            confidence.toFixed(2) + "%";


        // -----------------------------------------------------
        // CONFIDENCE BAR
        // -----------------------------------------------------

        document.getElementById(
            "confidenceBar"
        ).style.width =
            confidence + "%";


        // -----------------------------------------------------
        // PROBABILITIES
        // -----------------------------------------------------

        const probabilities =
            data.probabilities;


        const alzheimers =
            Number(probabilities.Alzheimers || 0);

        const mci =
            Number(probabilities.MCI || 0);

        const normal =
            Number(probabilities.Normal || 0);


        document.getElementById(
            "alzheimersProbability"
        ).textContent =
            alzheimers.toFixed(2) + "%";


        document.getElementById(
            "mciProbability"
        ).textContent =
            mci.toFixed(2) + "%";


        document.getElementById(
            "normalProbability"
        ).textContent =
            normal.toFixed(2) + "%";


        // -----------------------------------------------------
        // PROBABILITY BARS
        // -----------------------------------------------------

        document.getElementById(
            "alzheimersBar"
        ).style.width =
            alzheimers + "%";


        document.getElementById(
            "mciBar"
        ).style.width =
            mci + "%";


        document.getElementById(
            "normalBar"
        ).style.width =
            normal + "%";


        // -----------------------------------------------------
        // ICON
        // -----------------------------------------------------

        const icon =
            document.getElementById(
                "predictionIcon"
            );


        if (prediction === "Alzheimers") {

            icon.textContent = "⚠️";

        } else if (prediction === "MCI") {

            icon.textContent = "🔎";

        } else {

            icon.textContent = "✅";

        }


        // -----------------------------------------------------
        // SHOW RESULT
        // -----------------------------------------------------

        resultCard.style.display =
            "block";


        // Scroll smoothly

        resultCard.scrollIntoView({
            behavior: "smooth",
            block: "start"
        });

    }


    // =========================================================
    // UPLOAD ANOTHER MRI
    // =========================================================

    uploadAnother.addEventListener(
        "click",
        function () {

            // Reset input

            fileInput.value = "";


            // Reset preview

            imagePreview.src = "";

            fileName.textContent = "";

            previewContainer.style.display =
                "none";


            // Disable analyze

            analyzeButton.disabled = true;

            analyzeButton.classList.remove(
                "active"
            );


            // Hide result

            resultCard.style.display =
                "none";


            // Open file browser

            fileInput.click();

        }
    );


    // =========================================================
    // DRAG & DROP
    // =========================================================

    uploadArea.addEventListener(
        "dragover",
        function (event) {

            event.preventDefault();

            uploadArea.classList.add(
                "dragging"
            );

        }
    );


    uploadArea.addEventListener(
        "dragleave",
        function () {

            uploadArea.classList.remove(
                "dragging"
            );

        }
    );


    uploadArea.addEventListener(
        "drop",
        function (event) {

            event.preventDefault();

            uploadArea.classList.remove(
                "dragging"
            );


            const files =
                event.dataTransfer.files;


            if (
                files &&
                files.length > 0
            ) {

                fileInput.files = files;


                // Manually trigger change

                fileInput.dispatchEvent(
                    new Event("change")
                );

            }

        }
    );


});