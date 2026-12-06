# MindVision AI - Real-Time Sign Gesture to Speech

A beginner-friendly, extensible computer-vision project. It detects one hand with MediaPipe, extracts 21 hand landmarks, trains a custom gesture classifier, displays recognized labels, builds a word sequence, and optionally speaks that sequence.

## Important scope note

This starter project does **not** arrive with a pre-trained sign-language model. You must collect examples for the signs you want to recognize and train the model. It recognizes the custom labels you train; it is not yet a complete translator for a national sign language. Real sign languages use grammar, facial expressions, movement, and regional variants, so a larger continuous-sign dataset and sequence model are needed for full sentence translation.

## Requirements

- Windows 10/11, Python 3.10 or 3.11 recommended
- Webcam
- Internet connection for installing packages
- Good lighting and a plain background

## Setup in VS Code (Windows PowerShell)

Open this folder in VS Code, then open Terminal:

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this once in the terminal:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

## Step 1 - Collect gesture samples

Collect one label at a time. Hold the same hand sign in front of the webcam while it records.

```powershell
python collect_data.py --label HELLO --samples 150
python collect_data.py --label YES --samples 150
python collect_data.py --label NO --samples 150
python collect_data.py --label THANK_YOU --samples 150
```

Use one consistent sign per label. Vary distance, angle, and lighting slightly while collecting. Keep your hand fully visible. Collect roughly equal numbers for every label. You can add more labels later.

Press `Q` to stop collection early. Samples are appended to `data/gestures.csv`.

## Step 2 - Train the classifier

```powershell
python train_model.py
```

The script prints a held-out validation report and saves the model in `models/`. Accuracy depends on the quality and variety of your own samples.

## Step 3 - Run the live application

```powershell
python app.py
```

Controls:
- `SPACE`: add the current predicted label to the sentence
- `V`: speak the built sentence (requires working system text-to-speech)
- `BACKSPACE`: remove the last word
- `C`: clear the sentence
- `Q`: quit

## Project structure

```text
MindVision_AI/
  app.py
  collect_data.py
  train_model.py
  requirements.txt
  README.md
  data/       # created when collecting samples
  models/     # created after training
```

## Troubleshooting

- **Camera does not open:** close Zoom/Teams/browser camera tabs; try changing `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)` in the scripts.
- **MediaPipe has no `solutions`:** use the pinned `mediapipe==0.10.21` version in a clean virtual environment; do not name your own Python file `mediapipe.py`.
- **Install errors:** use Python 3.10/3.11 64-bit and install in the activated virtual environment.
- **Poor predictions:** collect more balanced samples, keep signs distinct, vary hand position and lighting, and retrain.
- **Speech unavailable:** the text prediction still works; check Windows speech settings or install/configure a voice.

## Suggested advanced extensions

1. Add two-hand tracking and dynamic gesture sequences.
2. Train an LSTM/GRU on landmark sequences for moving signs.
3. Add face-expression features where appropriate for the target sign language.
4. Build a Streamlit dashboard with prediction history and confidence.
5. Evaluate on a recognized public sign-language dataset and document limitations.

## Responsible use

Treat predictions as assistive suggestions, not authoritative communication. Always allow the signer to correct the output. Do not claim support for a full sign language until it has been trained and evaluated on an appropriate dataset.
