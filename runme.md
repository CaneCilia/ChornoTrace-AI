# ▶️ How to Run ChronoTrace AI

Step-by-step setup guide for **Windows**, **macOS**, and **Linux**.

---

## ✅ Requirements

| Tool | Minimum Version |
|------|----------------|
| Python | 3.9 or higher |
| pip | Latest |
| Git | Any |

> **GPU is optional.** The system runs on CPU by default.

---

## 📥 Step 1 — Clone the Repository

```bash
git clone https://github.com/CaneCilia/ChornoTrace-AI.git
cd ChornoTrace-AI
```

---

## 🐍 Step 2 — Create a Virtual Environment

### Windows
```powershell
python -m venv venv
venv\Scripts\activate
```

### macOS / Linux
```bash
python3 -m venv venv
source venv/bin/activate
```

> You should see `(venv)` at the start of your terminal prompt.

---

## 📦 Step 3 — Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
pip install python-multipart
```

> `python-multipart` is required by Gradio for file uploads.

---

## ▶️ Step 4 — Run the App

### Windows
```powershell
.\venv\Scripts\python.exe app.py
```

### macOS / Linux
```bash
python app.py
```

Once running, open your browser at:

```
http://127.0.0.1:7860
```

---

## 🖼️ How to Use

1. Open **http://127.0.0.1:7860** in your browser
2. Click **"Upload Image or Video"** and select a file
3. Click **"Analyze Media"**
4. Watch the **Analysis Log** for live step-by-step progress
5. View the **Detection Result** and **AI Confidence Score**

### Supported Formats
| Type  | Extensions |
|-------|-----------|
| Image | `.jpg` `.jpeg` `.png` `.webp` `.bmp` |
| Video | `.mp4` `.avi` `.mov` `.mkv` |

---

## 🔍 What the Scores Mean

| Score | Meaning |
|-------|---------|
| **Frequency Score** | High value = checkerboard GAN artifacts detected |
| **NCI Score** | Low value = synthetic/unnatural noise distribution |
| **DIRE Score** | Low value = image reconstructs too perfectly (AI-like) |
| **TCS Score** | High value = temporal jitter in video frames (video only) |
| **Final Score > 65%** | Classified as **AI GENERATED** |
| **Final Score ≤ 65%** | Classified as **REAL / AUTHENTIC** |

---

## ❌ Common Errors & Fixes

### `ModuleNotFoundError: No module named 'python_multipart'`
```bash
pip install python-multipart
```

### `ModuleNotFoundError: No module named 'gradio'`
Make sure your virtual environment is activated and run:
```bash
pip install -r requirements.txt
```

### `Error loading image` when uploading
- Make sure the file is a supported format (`.jpg`, `.png`, `.mp4`, etc.)
- Avoid special characters in the file name

### Port already in use
If port `7860` is busy, Gradio will automatically try `7861`, `7862`, etc.
Check your terminal output for the correct URL.

### Running the wrong Python (system Python instead of venv)
Always use the venv Python explicitly:
```powershell
# Windows
.\venv\Scripts\python.exe app.py

# macOS / Linux
./venv/bin/python app.py
```

---

## 🛑 Stopping the App

Press **`Ctrl + C`** in the terminal where the app is running.

---

## 📁 Project Structure

```
ChornoTrace-AI/
├── app.py                  ← Main application entry point
├── requirements.txt        ← Python dependencies
├── runme.md                ← This file
├── README.md               ← Project overview
├── .gitignore
└── core/
    ├── frequency.py        ← DCT/FFT frequency analysis
    ├── noise.py            ← Noise Consistency Index (NCI)
    ├── reconstruction.py   ← DIRE reconstruction error
    ├── temporal.py         ← Temporal Curvature Score (video)
    └── fusion.py           ← Multi-signal fusion layer
```

---

## 💡 Tips

- For **faster analysis**, use smaller images (under 2MP)
- For **video analysis**, shorter clips (under 30 seconds) work best
- The app works entirely **offline** — no internet required after setup
