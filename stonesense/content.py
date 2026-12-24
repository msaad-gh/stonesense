"""All wording shown in the app. Change text here, not in the layout code."""

MAX_SIZE_MB = 10
FORMATS = "JPG or PNG"

DISCLAIMER = (
    "Results are experimental and can be wrong. They are not a medical diagnosis and do not replace one. "
    "Do not start, change or delay treatment because of them. Ask a doctor or radiologist to read the scan."
)

INTRO_TITLE = "Check a kidney CT image for stones"
INTRO_TEXT = (
    "Open one CT image and a trained model marks the areas that look like a kidney stone, with a confidence "
    "score for what it marked. It does not look for cysts, tumors or any other condition."
)

# What the user reads when a file is not accepted: (what happened, what to do).
FILE_ERRORS = {
    "TOO_MANY": ("Only one image can be analyzed at a time", "Choose a single CT image."),
    "EMPTY": ("This file is empty", "Choose a different CT image."),
    "DICOM": ("DICOM files are not supported",
              f"Export the slice as {FORMATS} from your CT viewer, then open that file."),
    "UNSUPPORTED": ("This file type is not supported", f"Choose a {FORMATS} image."),
    "TOO_LARGE": ("This file is too large", f"The limit is {MAX_SIZE_MB} MB. Choose a smaller image."),
    "UNREADABLE": ("This image could not be opened",
                   "The file may be damaged. Export it again or choose a different one."),
}

# What the user reads when an analysis fails.
ANALYSIS_ERRORS = {
    "loading": ("The detection service is not ready",
                "The model is still loading. Wait a moment, then press Analyze image again."),
    "failed": ("No detection service is connected",
               "The image was not analyzed, because the model files could not be loaded. Whoever runs this "
               "application should check the models folder and the window it was started from."),
    "error": ("The analysis failed",
              "The detection service reported an internal error. Press Analyze image to try again."),
}

SERVICE_LABELS = {"loading": "not ready", "ready": "ready", "failed": "not connected"}

HOW_TO = [
    f"Export one CT slice that shows the kidneys as a {FORMATS} file. Leave out any text with the patient’s "
    "name or number.",
    "On the Detection page, press Choose image, or drag the file onto the black area.",
    "Check that the right image is open. Use Replace image or Remove image if it is not.",
    "Press Analyze image and wait for the result. Cancel stops the request.",
    "Read the finding together with its confidence score and the medical disclaimer.",
]

PROBLEMS = [
    ("The file is refused", f"Export the slice again as {FORMATS}. Renaming a file does not change its type."),
    ("Detection service: not connected",
     "The model files could not be loaded. Whoever runs this application needs to check the models folder."),
    ("Detection service: not ready or not responding",
     "The application is off, or the model is still loading. Start it if needed. The status changes to ready "
     "by itself."),
]

ACCEPTED = [
    ("File type", FORMATS),
    ("Largest file", f"{MAX_SIZE_MB} MB"),
    ("Images at a time", "One"),
    ("Not accepted", "DICOM, PDF, video and compressed folders"),
]

MODEL_NAME = "DenseNet121 classifier and U‑Net"

_KAGGLE = "https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone"
_PAPER = "https://pmc.ncbi.nlm.nih.gov/articles/PMC9259587"

# Facts about the trained models (HTML allowed). Update them if the models are trained again.
MODEL_FACTS = [
    ("Looks for", "Kidney stones only"),
    ("Type", "DenseNet121 classifier, 512 × 512 pixels, and a U-Net that marks the stones, 1024 × 1024 pixels"),
    ("Images used", "297 with a stone: 207 for training, 45 for validation and 45 for testing. "
                    "510 without a stone: 420, 45 and 45."),
    ("Correct in testing", "89 of 90 test images. On scans from other hospitals and scanners, 88% to 91%."),
    ("Outline match in testing", "0.90 mean Dice and 0.85 mean IoU, where 1 is a perfect match with the "
                                 "annotated outline"),
    ("Missed in testing", "None of the 45 test images with a stone. On scans from other hospitals and scanners, "
                          "12% to 18% of the images with a stone."),
    ("Not measured yet", "How it reacts to cysts and tumors, and whether a radiologist agrees with its marks"),
    ("Source of the images", f'<a href="{_KAGGLE}" target="_blank" rel="noreferrer">CT Kidney Dataset: Normal, '
                             "Cyst, Tumor and Stone (Kaggle, opens in a new tab)</a>"),
    ("Where they come from", "Hospitals in Dhaka, Bangladesh"),
    ("Dataset paper", f'<a href="{_PAPER}" target="_blank" rel="noreferrer">Islam et al., Scientific Reports, '
                      "2022 (opens in a new tab)</a>"),
]

LIMITS = [
    "It reads a single image. A radiologist reads the whole scan, along with the patient’s history.",
    "It can miss a stone, small ones and stones in the ureter above all, and it can mark one that is not there.",
    "It can mark a “stone” in a picture that is not a kidney CT, with a high score. It does not check what it "
    "was given.",
    "Its training images come from hospitals in one city. Scans from other machines or with other settings may "
    "give worse results.",
    "Severe pain in the side or back, fever, vomiting or blood in the urine needs medical care, whatever the "
    "result says.",
]

YOUR_IMAGE = (
    "The image is sent to the computer that runs this application when you choose it, and analyzed there when you "
    "press Analyze image. Closing or reloading this page clears the image and the result from the page. "
    "A temporary copy stays on that computer and is deleted after about an hour, or when the application is closed."
)
