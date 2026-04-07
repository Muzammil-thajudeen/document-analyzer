# Document Analyzer

A local Streamlit app that analyzes uploaded PDF, DOCX, and TXT files.

## Features

- Extracts readable text from PDFs, Word documents, and text files.
- Creates a summarized version of the document.
- Highlights important notes and top keywords.
- Extracts embedded pictures from PDFs and DOCX files.
- Exports a Markdown summary report.

## Run It

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Then open the local Streamlit URL shown in the terminal.

## Notes

This version uses local extractive summarization, so it does not need an API key.
For scanned PDFs, add OCR support because scanned pages usually do not contain selectable text.
