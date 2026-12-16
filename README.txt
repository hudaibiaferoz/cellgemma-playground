CellGemma Explorer (student GUI)

No GPU needed. The model runs on Google's CellGemma Space on Hugging Face.

ONE-TIME SETUP (Windows)
1. Install Python 3.10 or newer from python.org (tick "Add Python to PATH").
2. Make a free Hugging Face account, then create a READ token:
   huggingface.co/settings/tokens  ->  Create new token  ->  type "Read".
   Keep the token private. Do not share it or post it anywhere.
3. In Command Prompt, in this folder:
     python -m venv venv
     venv\Scripts\activate
     pip install -r requirements.txt

RUN
   Double-click run_cellgemma_gui.bat   (or: venv\Scripts\activate, then python app.py)
   Your browser opens at http://127.0.0.1:7860
   Paste your token into the token box (it stays on your computer), pick a drug or gene, click Run.

NOTES
- The free GPU quota belongs to the account whose token you use. If you see a quota or "GPU busy" error, wait and retry.
- If the Results tab looks odd, open "Raw output" - it shows exactly what the Space returned.
- Predictions are hypotheses from a research model, not lab results.
