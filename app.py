from __future__ import annotations

import io
import html
import math
import re
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import docx
import fitz
import streamlit as st
from PIL import Image


STOP_WORDS = {
    "a",
    "about",
    "above",
    "after",
    "again",
    "against",
    "all",
    "also",
    "am",
    "an",
    "and",
    "any",
    "are",
    "as",
    "at",
    "be",
    "because",
    "been",
    "before",
    "being",
    "below",
    "between",
    "both",
    "but",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "doing",
    "down",
    "during",
    "each",
    "few",
    "for",
    "from",
    "further",
    "had",
    "has",
    "have",
    "having",
    "he",
    "her",
    "here",
    "hers",
    "herself",
    "him",
    "himself",
    "his",
    "how",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "itself",
    "just",
    "me",
    "more",
    "most",
    "my",
    "myself",
    "no",
    "nor",
    "not",
    "now",
    "of",
    "off",
    "on",
    "once",
    "only",
    "or",
    "other",
    "our",
    "ours",
    "ourselves",
    "out",
    "over",
    "own",
    "same",
    "she",
    "should",
    "so",
    "some",
    "such",
    "than",
    "that",
    "the",
    "their",
    "theirs",
    "them",
    "themselves",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "through",
    "to",
    "too",
    "under",
    "until",
    "up",
    "very",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "who",
    "whom",
    "why",
    "will",
    "with",
    "you",
    "your",
    "yours",
    "yourself",
    "yourselves",
}

MAX_EXTRACTED_IMAGES = 40


@dataclass
class ExtractedImage:
    name: str
    data: bytes
    caption: str
    context: str = ""


@dataclass
class AnalysisResult:
    text: str
    summary: list[str]
    important_notes: list[str]
    keywords: list[tuple[str, int]]
    images: list[ExtractedImage]


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", clean_text(text))
    return [sentence.strip() for sentence in parts if len(sentence.strip()) > 25]


def tokenize(text: str) -> list[str]:
    return [
        word
        for word in re.findall(r"[A-Za-z][A-Za-z\-']{2,}", text.lower())
        if word not in STOP_WORDS
    ]


def extract_pdf(file_bytes: bytes) -> tuple[str, list[ExtractedImage]]:
    text_parts: list[str] = []
    images: list[ExtractedImage] = []

    with fitz.open(stream=file_bytes, filetype="pdf") as document:
        for page_index, page in enumerate(document, start=1):
            page_text = page.get_text("text")
            text_parts.append(page_text)
            for image_index, image_info in enumerate(page.get_images(full=True), start=1):
                if len(images) >= MAX_EXTRACTED_IMAGES:
                    break

                xref = image_info[0]
                extracted = document.extract_image(xref)
                image_bytes = extracted.get("image")
                extension = extracted.get("ext", "png")
                if not image_bytes:
                    continue

                images.append(
                    ExtractedImage(
                        name=f"page-{page_index}-image-{image_index}.{extension}",
                        data=image_bytes,
                        caption=f"Image from page {page_index}",
                        context=clean_text(page_text)[:700],
                    )
                )

            if len(images) >= MAX_EXTRACTED_IMAGES:
                break

    return "\n".join(text_parts), images


def extract_docx(file_bytes: bytes) -> tuple[str, list[ExtractedImage]]:
    document = docx.Document(io.BytesIO(file_bytes))
    paragraphs = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
    images: list[ExtractedImage] = []

    with zipfile.ZipFile(io.BytesIO(file_bytes)) as archive:
        media_files = [
            name
            for name in archive.namelist()
            if name.startswith("word/media/") and not name.endswith("/")
        ]
        for index, media_name in enumerate(media_files, start=1):
            if len(images) >= MAX_EXTRACTED_IMAGES:
                break

            extension = Path(media_name).suffix or ".png"
            images.append(
                ExtractedImage(
                        name=f"docx-image-{index}{extension}",
                        data=archive.read(media_name),
                        caption=f"Image from document media {index}",
                        context=clean_text(" ".join(paragraphs))[:700],
                    )
                )

    return "\n".join(paragraphs), images


def extract_txt(file_bytes: bytes) -> tuple[str, list[ExtractedImage]]:
    return file_bytes.decode("utf-8", errors="ignore"), []


def score_sentences(sentences: Iterable[str], keywords: Counter[str]) -> list[tuple[float, str]]:
    scored: list[tuple[float, str]] = []
    for sentence in sentences:
        words = tokenize(sentence)
        if not words:
            continue

        score = sum(keywords[word] for word in words)
        score = score / math.sqrt(len(words))
        if any(marker in sentence.lower() for marker in ["important", "must", "required", "key", "note"]):
            score *= 1.2
        scored.append((score, sentence))

    return scored


def summarize_text(text: str, max_sentences: int) -> tuple[list[str], list[str], list[tuple[str, int]]]:
    sentences = split_sentences(text)
    word_counts = Counter(tokenize(text))
    keywords = word_counts.most_common(15)
    if not sentences:
        fallback = clean_text(text)
        return ([fallback] if fallback else []), [], keywords

    scored = score_sentences(sentences, word_counts)

    top_summary = sorted(scored, reverse=True)[:max_sentences]
    summary_sentences = [sentence for _, sentence in sorted(top_summary, key=lambda item: sentences.index(item[1]))]

    note_candidates = [
        sentence
        for sentence in sentences
        if re.search(r"\b(important|key|must|required|should|note|remember|conclusion|therefore)\b", sentence, re.I)
    ]
    if len(note_candidates) < 10:
        note_candidates.extend(sentence for _, sentence in sorted(scored, reverse=True)[:16])

    important_notes = list(dict.fromkeys(note_candidates))[:14]
    return summary_sentences, important_notes, keywords


def find_answer_context(question: str, text: str, limit: int = 4) -> list[str]:
    sentences = split_sentences(text)
    question_words = Counter(tokenize(question))
    question_lower = question.lower()
    if not sentences or not question_words:
        return []

    ranked = []
    for sentence in sentences:
        sentence_words = tokenize(sentence)
        if not sentence_words:
            continue

        overlap = sum(question_words[word] for word in sentence_words if word in question_words)
        keyword_overlap = len(set(sentence_words).intersection(question_words))
        if overlap == 0 and keyword_overlap == 0:
            continue

        score = overlap + (keyword_overlap * 1.5)
        sentence_lower = sentence.lower()
        main_terms = [word for word in question_words if len(word) > 3]
        if any(question_lower.startswith(prefix) for prefix in ["what is", "what are", "define", "explain"]):
            if any(
                re.search(rf"\b{re.escape(term)}\b\s+(is|are|means|refers to)", sentence_lower)
                for term in main_terms
            ):
                score += 6
            if any(term in sentence_lower for term in main_terms) and "process" in sentence_lower:
                score += 3

        score = score / math.sqrt(len(sentence_words))
        ranked.append((score, sentence))

    return [sentence for _, sentence in sorted(ranked, reverse=True)[:limit]]


def answer_question(question: str, result: AnalysisResult) -> str:
    if not result.text:
        return (
            "I could not find readable text in this document. If this is a scanned PDF, "
            "we need OCR before I can answer doubts from it."
        )

    contexts = find_answer_context(question, result.text)
    if not contexts:
        keywords = ", ".join(keyword for keyword, _ in result.keywords[:6])
        if keywords:
            return (
                "I could not find a clear answer for that in the uploaded document. "
                f"The closest study topics I found are: {keywords}. Try asking with one of those keywords."
            )
        return "I could not find a clear answer for that in the uploaded document."

    answer_lines = [
        "Based on the uploaded document, the answer is:",
        "",
        contexts[0],
    ]

    if len(contexts) > 1:
        answer_lines.extend(["", "Helpful supporting points:"])
        answer_lines.extend(f"- {context}" for context in contexts[1:])

    return "\n".join(answer_lines)


def suggested_questions(result: AnalysisResult) -> list[str]:
    questions = []
    for keyword, _ in result.keywords[:4]:
        questions.append(f"What does {keyword} mean in this document?")
    if result.summary:
        questions.append("Explain the main idea in simple words.")
        questions.append("What are the most important points for exam revision?")
    return questions[:5]


def get_study_focus(result: AnalysisResult) -> list[str]:
    focus_points = []
    for keyword, _ in result.keywords[:6]:
        related_sentences = find_answer_context(keyword, result.text, limit=1)
        if related_sentences:
            focus_points.append(f"{keyword.title()}: {shorten_point(related_sentences[0], 12)}")
        else:
            focus_points.append(keyword.title())
    return focus_points[:6]


def shorten_point(text: str, max_words: int = 10) -> str:
    words = clean_text(text).split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]).rstrip(".,;:") + "..."


def get_mind_map_data(
    result: AnalysisResult,
    file_name: str,
) -> tuple[str, list[str], list[str], list[str], list[str]]:
    center = Path(file_name).stem.replace("_", " ").replace("-", " ") or "Document"
    keyword_nodes = [keyword.title() for keyword, _ in result.keywords[:10]]
    summary_nodes = [shorten_point(point, 14) for point in result.summary[:8]]
    note_nodes = [shorten_point(note, 12) for note in result.important_notes[:8]]
    focus_nodes = get_study_focus(result)
    return center, keyword_nodes, summary_nodes, note_nodes, focus_nodes


def render_mind_node(text: str, class_name: str) -> None:
    st.markdown(
        f'<div class="mind-node {class_name}">{html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


def analyze_document(file_name: str, file_bytes: bytes, summary_length: int) -> AnalysisResult:
    extension = Path(file_name).suffix.lower()

    if extension == ".pdf":
        text, images = extract_pdf(file_bytes)
    elif extension == ".docx":
        text, images = extract_docx(file_bytes)
    elif extension == ".txt":
        text, images = extract_txt(file_bytes)
    else:
        raise ValueError("Unsupported file type. Please upload a PDF, DOCX, or TXT file.")

    summary, important_notes, keywords = summarize_text(text, summary_length)
    return AnalysisResult(
        text=clean_text(text),
        summary=summary,
        important_notes=important_notes,
        keywords=keywords,
        images=images,
    )


@st.cache_data(show_spinner=False)
def cached_analyze_document(file_name: str, file_bytes: bytes, summary_length: int) -> AnalysisResult:
    return analyze_document(file_name, file_bytes, summary_length)


def image_preview(image: ExtractedImage) -> Image.Image | None:
    try:
        preview = Image.open(io.BytesIO(image.data))
        preview.load()
        return preview
    except Exception:
        return None


def explain_image(image: ExtractedImage, result: AnalysisResult) -> list[str]:
    context = image.context or " ".join(result.summary[:3]) or result.text[:900]
    context_sentences = split_sentences(context)
    main_context = context_sentences[0] if context_sentences else clean_text(context)
    supporting_context = context_sentences[1] if len(context_sentences) > 1 else ""
    keyword_text = ", ".join(keyword for keyword, _ in result.keywords[:8])

    explanation = []
    if main_context:
        explanation.append(
            "Meaning in this document: this picture is likely supporting the nearby idea that "
            f"{main_context[:320].rstrip()}."
        )
        if supporting_context:
            explanation.append(
                "Extra context: it also connects with "
                f"{supporting_context[:260].rstrip()}."
            )
    elif keyword_text:
        explanation.append(
            "Meaning in this document: this picture is likely connected to the main topics "
            f"{keyword_text}."
        )
    else:
        explanation.append(
            "Meaning in this document: this picture is part of the document's visual explanation, "
            "but there is not enough readable text nearby to describe it confidently."
        )

    if keyword_text:
        explanation.append(f"Related key ideas: {keyword_text}.")

    explanation.append(
        "Why it helps: use the visual as a memory hook for the concept beside it, especially if the page explains a process, example, chart, or comparison."
    )
    explanation.append(
        "Study use: compare this picture with the summary points to remember the concept visually."
    )
    return explanation


def render_css() -> None:
    st.markdown(
        """
        <style>
            .stApp {
                background:
                    radial-gradient(circle at top left, rgba(124, 58, 237, 0.18), transparent 30rem),
                    radial-gradient(circle at top right, rgba(14, 165, 233, 0.18), transparent 28rem),
                    linear-gradient(135deg, #f8fbff 0%, #fff7ed 48%, #f5f3ff 100%);
                color: #0f172a;
            }

            .stApp p,
            .stApp li,
            .stApp label,
            .stApp span,
            .stApp div,
            .stApp h2,
            .stApp h3 {
                color: #0f172a;
            }

            [data-testid="stHeader"] {
                background: rgba(255, 255, 255, 0.88);
                backdrop-filter: blur(10px);
            }

            [data-testid="stToolbar"] *,
            [data-testid="stDecoration"] *,
            [data-testid="stStatusWidget"] * {
                color: #0f172a !important;
            }

            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, #312e81 0%, #0f172a 100%);
            }

            [data-testid="stSidebar"] * {
                color: #f8fafc !important;
            }

            .hero {
                padding: 2rem;
                border-radius: 28px;
                background: linear-gradient(135deg, #7c3aed 0%, #2563eb 48%, #06b6d4 100%);
                color: white;
                box-shadow: 0 24px 70px rgba(30, 41, 59, 0.22);
                margin-bottom: 1.5rem;
            }

            .hero h1 {
                color: white;
                font-size: 3rem;
                margin: 0 0 0.6rem 0;
            }

            .hero p {
                font-size: 1.05rem;
                max-width: 780px;
                margin: 0;
                color: #eef6ff;
            }

            .soft-card {
                padding: 1.1rem 1.25rem;
                border-radius: 20px;
                background: rgba(255, 255, 255, 0.86);
                border: 1px solid rgba(148, 163, 184, 0.28);
                box-shadow: 0 16px 45px rgba(15, 23, 42, 0.08);
                color: #111827;
                margin-bottom: 0.8rem;
            }

            .soft-card strong,
            .summary-card,
            .note-card {
                color: #111827;
            }

            .summary-card {
                border-left: 8px solid #7c3aed;
            }

            .note-card {
                border-left: 8px solid #f97316;
            }

            .picture-card {
                padding: 1rem 1.15rem;
                border-radius: 22px;
                background: linear-gradient(135deg, rgba(255, 255, 255, 0.92), rgba(236, 253, 245, 0.9));
                border: 1px solid rgba(45, 212, 191, 0.35);
                box-shadow: 0 16px 40px rgba(15, 118, 110, 0.12);
                color: #0f172a;
                margin: 0.5rem 0 1rem 0;
            }

            .chat-card {
                padding: 1rem 1.15rem;
                border-radius: 22px;
                background: linear-gradient(135deg, rgba(255, 255, 255, 0.94), rgba(239, 246, 255, 0.92));
                border: 1px solid rgba(96, 165, 250, 0.35);
                box-shadow: 0 16px 40px rgba(37, 99, 235, 0.12);
                margin: 0.5rem 0 1rem 0;
                color: #0f172a;
            }

            .mind-map-wrap {
                padding: 1.1rem 1.25rem;
                border-radius: 28px;
                background:
                    radial-gradient(circle at center, rgba(124, 58, 237, 0.12), transparent 16rem),
                    linear-gradient(135deg, rgba(255, 255, 255, 0.94), rgba(240, 253, 250, 0.92));
                border: 1px solid rgba(124, 58, 237, 0.22);
                box-shadow: 0 18px 50px rgba(15, 23, 42, 0.12);
                margin-bottom: 1rem;
            }

            .mind-center {
                width: min(380px, 90%);
                margin: 0 auto;
                padding: 1.1rem 1.25rem;
                border-radius: 999px;
                text-align: center;
                background: linear-gradient(135deg, #7c3aed, #06b6d4);
                color: white;
                box-shadow: 0 18px 36px rgba(124, 58, 237, 0.28);
            }

            .mind-center span,
            .mind-center strong {
                display: block;
                color: white !important;
            }

            .mind-center span {
                font-size: 0.85rem;
                letter-spacing: 0.12rem;
                text-transform: uppercase;
                opacity: 0.9;
            }

            .mind-center strong {
                font-size: 1.2rem;
            }

            .mind-branch {
                padding: 1rem;
                border-radius: 22px;
                background: rgba(255, 255, 255, 0.78);
                border: 1px dashed rgba(99, 102, 241, 0.38);
            }

            .mind-branch-title {
                margin-bottom: 0.75rem;
                font-weight: 900;
                color: #312e81 !important;
                text-align: center;
            }

            .mind-node {
                margin: 0.55rem 0;
                padding: 0.75rem 0.85rem;
                border-radius: 16px;
                font-weight: 800;
                color: #0f172a !important;
                box-shadow: 0 8px 20px rgba(15, 23, 42, 0.08);
            }

            .keyword-node {
                background: #ede9fe;
                border-left: 6px solid #7c3aed;
            }

            .summary-node {
                background: #dbeafe;
                border-left: 6px solid #2563eb;
            }

            .note-node {
                background: #ffedd5;
                border-left: 6px solid #f97316;
            }

            .focus-node {
                background: #dcfce7;
                border-left: 6px solid #16a34a;
            }

            .mind-map-empty {
                padding: 1.5rem;
                border-radius: 20px;
                background: #fff7ed;
                color: #9a3412 !important;
                font-weight: 800;
            }

            .keyword-pill {
                display: inline-block;
                padding: 0.35rem 0.75rem;
                margin: 0.2rem;
                border-radius: 999px;
                color: #312e81;
                background: #ede9fe;
                border: 1px solid #c4b5fd;
                font-weight: 700;
            }

            .small-muted {
                color: #64748b;
                font-size: 0.92rem;
            }

            div[data-testid="stMetric"] {
                background: rgba(255, 255, 255, 0.9);
                border: 1px solid rgba(148, 163, 184, 0.25);
                border-radius: 20px;
                padding: 1rem;
                box-shadow: 0 12px 30px rgba(30, 41, 59, 0.08);
            }

            div[data-testid="stMetric"] * {
                color: #0f172a !important;
            }

            div[data-testid="stAlert"] * {
                color: #0f172a !important;
            }

            .stTabs [data-baseweb="tab-list"] {
                gap: 0.35rem;
            }

            .stTabs [data-baseweb="tab"] {
                border-radius: 999px;
                background: rgba(255, 255, 255, 0.9);
                padding: 0.6rem 1rem;
            }

            .stTabs [data-baseweb="tab"] * {
                color: #334155 !important;
                font-weight: 700;
            }

            .stTabs [aria-selected="true"] {
                background: #ffffff;
                border-bottom: 3px solid #7c3aed;
            }

            .stTabs [aria-selected="true"] * {
                color: #7c3aed !important;
            }

            [data-testid="stFileUploader"] section {
                background: rgba(15, 23, 42, 0.92);
                border: 1px solid rgba(148, 163, 184, 0.45);
            }

            [data-testid="stFileUploader"] section * {
                color: #f8fafc !important;
            }

            [data-testid="stFileUploader"] small {
                color: #475569 !important;
            }

            .stButton > button,
            .stDownloadButton > button {
                background: linear-gradient(135deg, #7c3aed 0%, #2563eb 100%) !important;
                color: #ffffff !important;
                border: 0 !important;
                border-radius: 14px !important;
                box-shadow: 0 10px 24px rgba(37, 99, 235, 0.25) !important;
                font-weight: 800 !important;
                min-height: 2.6rem;
            }

            .stButton > button *,
            .stDownloadButton > button * {
                color: #ffffff !important;
                font-weight: 800 !important;
            }

            .stButton > button:hover,
            .stDownloadButton > button:hover {
                background: linear-gradient(135deg, #6d28d9 0%, #1d4ed8 100%) !important;
                border: 0 !important;
                transform: translateY(-1px);
            }

            [data-testid="stChatInput"] {
                background: #ffffff !important;
                border: 2px solid rgba(124, 58, 237, 0.35) !important;
                border-radius: 18px !important;
                box-shadow: 0 12px 30px rgba(30, 41, 59, 0.12) !important;
            }

            [data-testid="stChatInput"] > div,
            [data-testid="stChatInput"] [data-baseweb="textarea"],
            [data-testid="stChatInput"] [data-baseweb="base-input"] {
                background: #ffffff !important;
                color: #0f172a !important;
                border-radius: 16px !important;
            }

            [data-testid="stChatInput"] textarea {
                background: #ffffff !important;
                color: #0f172a !important;
                -webkit-text-fill-color: #0f172a !important;
                caret-color: #7c3aed !important;
            }

            [data-testid="stChatInput"] textarea::placeholder {
                color: #64748b !important;
                -webkit-text-fill-color: #64748b !important;
                opacity: 1 !important;
            }

            [data-testid="stChatInput"] button {
                background: #7c3aed !important;
                color: #ffffff !important;
                border-radius: 12px !important;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def build_markdown(file_name: str, result: AnalysisResult) -> str:
    picture_lines = []
    for image in result.images:
        picture_lines.append(f"- {image.name}")
        picture_lines.extend(f"  - {detail}" for detail in explain_image(image, result))
    study_focus = get_study_focus(result)

    lines = [
        f"# Summary Report: {file_name}",
        "",
        "## Summary",
        *[f"- {sentence}" for sentence in result.summary],
        "",
        "## Important Notes",
        *[f"- {note}" for note in result.important_notes],
        "",
        "## Keywords",
        *[f"- {keyword}: {count}" for keyword, count in result.keywords],
        "",
        "## Study Focus",
        *[f"- {point}" for point in study_focus],
        "",
        "## Extracted Pictures",
        *(picture_lines if picture_lines else ["- No embedded pictures were found in this document."]),
    ]
    return "\n".join(lines)


st.set_page_config(page_title="Document Analyzer", layout="wide")
render_css()

st.markdown(
    """
    <div class="hero">
        <h1>Document Analyzer</h1>
        <p>
            Turn PDFs, Word documents, and text files into a colorful study sheet with summaries,
            important notes, keywords, extracted pictures, picture explanations, and a study chatbot.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Settings")
    summary_length = st.slider("Summary length", min_value=5, max_value=20, value=10)
    st.caption("Runs locally with extractive summarization, so it works without an API key.")

uploaded_file = st.file_uploader("Choose a document", type=["pdf", "docx", "txt"])

if uploaded_file:
    file_size_mb = len(uploaded_file.getvalue()) / (1024 * 1024)
    st.info(f"Received {uploaded_file.name} ({file_size_mb:.2f} MB). Analyzing now...")
    progress = st.progress(15, text="Reading document")

    with st.spinner("Analyzing document... please wait"):
        try:
            progress.progress(40, text="Extracting text and pictures")
            result = cached_analyze_document(uploaded_file.name, uploaded_file.getvalue(), summary_length)
            progress.progress(80, text="Preparing summary and notes")
        except Exception as error:
            progress.empty()
            st.error(str(error))
            st.stop()
        progress.progress(100, text="Analysis complete")

    progress.empty()
    if not result.text:
        st.warning(
            "No selectable text was found. This is common with scanned PDFs or image-only files. "
            "I can still show extracted pictures below, but OCR is needed for text summarization."
        )

    overview_metrics = st.columns(4)
    overview_metrics[0].metric("Words", f"{len(result.text.split()):,}")
    overview_metrics[1].metric("Characters", f"{len(result.text):,}")
    overview_metrics[2].metric("Images", len(result.images))
    overview_metrics[3].metric("Keywords", len(result.keywords))

    summary_tab, notes_tab, mind_map_tab, pictures_tab, chat_tab, text_tab = st.tabs(
        ["Summary", "Important Notes", "Mind Map", "Pictures", "Study Chat", "Full Text"]
    )

    with summary_tab:
        st.subheader("Summarized Version")
        if result.summary:
            st.caption(f"Showing {len(result.summary)} important summary points from the document.")
        if result.summary:
            for index, sentence in enumerate(result.summary, start=1):
                st.markdown(
                    f"""
                    <div class="soft-card summary-card">
                        <strong>Point {index}</strong><br>
                        {html.escape(sentence)}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                """
                <div class="soft-card summary-card">
                    <strong>Summary unavailable.</strong><br>
                    The document did not contain readable text. Try a text-based PDF/DOCX, or add OCR support for scanned files.
                </div>
                """,
                unsafe_allow_html=True,
            )

        report = build_markdown(uploaded_file.name, result)
        st.download_button(
            "Download Markdown Report",
            data=report,
            file_name=f"{Path(uploaded_file.name).stem}-summary.md",
            mime="text/markdown",
        )

    with notes_tab:
        left, right = st.columns([2, 1])
        with left:
            st.subheader("Important Notes")
            if result.important_notes:
                st.caption(f"Showing {len(result.important_notes)} revision notes.")
            if result.important_notes:
                for index, note in enumerate(result.important_notes, start=1):
                    st.markdown(
                        f"""
                        <div class="soft-card note-card">
                            <strong>Note {index}</strong><br>
                            {html.escape(note)}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown(
                    """
                    <div class="soft-card note-card">
                        <strong>No notes found yet.</strong><br>
                        Important notes need readable text in the uploaded document.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        with right:
            st.subheader("Top Keywords")
            if result.keywords:
                for keyword, count in result.keywords:
                    st.markdown(
                        f'<span class="keyword-pill">{html.escape(keyword)}: {count}</span>',
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("No keywords found because there was no readable text.")

    with mind_map_tab:
        st.subheader("One-Page Mind Map")
        st.caption("A compact visual view with keywords, summary points, notes, and study focus.")
        center, keyword_nodes, summary_nodes, note_nodes, focus_nodes = get_mind_map_data(result, uploaded_file.name)
        if not keyword_nodes and not summary_nodes and not note_nodes and not focus_nodes:
            st.markdown(
                '<div class="mind-map-empty">Mind map needs readable text from the uploaded document.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="mind-map-wrap">
                    <div class="mind-center">
                        <span>Mind Map</span>
                        <strong>{html.escape(center)}</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            mind_columns = st.columns(4)
            branch_data = [
                ("Key Ideas", keyword_nodes, "keyword-node"),
                ("Short Summary", summary_nodes, "summary-node"),
                ("Important Notes", note_nodes, "note-node"),
                ("Study Focus", focus_nodes, "focus-node"),
            ]
            for column, (title, nodes, class_name) in zip(mind_columns, branch_data):
                with column:
                    st.markdown(
                        f'<div class="mind-branch-title">{html.escape(title)}</div>',
                        unsafe_allow_html=True,
                    )
                    if nodes:
                        for node in nodes:
                            render_mind_node(node, class_name)
                    else:
                        render_mind_node("No readable text found", class_name)

    with pictures_tab:
        st.subheader("Extracted Pictures With Explanation")
        if not result.images:
            st.markdown(
                """
                <div class="soft-card">
                    <strong>No embedded pictures found.</strong><br>
                    This document may be text-only, or the visuals may be part of scanned page images.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            for image in result.images:
                preview = image_preview(image)
                with st.container(border=True):
                    st.markdown(
                        f"""
                        <div class="picture-card">
                            <strong>{html.escape(image.caption)}</strong>
                            <div class="small-muted">{html.escape(image.name)}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if preview:
                        st.image(preview, caption=image.name, use_container_width=True)
                    st.markdown("**Picture explanation**")
                    for detail in explain_image(image, result):
                        st.write(f"- {detail}")
                    st.download_button(
                        f"Download {image.name}",
                        data=image.data,
                        file_name=image.name,
                        mime="application/octet-stream",
                    )

    with chat_tab:
        st.subheader("Study Chatbot")
        st.markdown(
            """
            <div class="chat-card">
                Ask doubts from this uploaded document. The chatbot answers only from the extracted file text,
                so it works like a study-material helper.
            </div>
            """,
            unsafe_allow_html=True,
        )

        chat_key = f"chat_history_{uploaded_file.name}_{len(result.text)}"
        if chat_key not in st.session_state:
            st.session_state[chat_key] = []

        if result.text:
            st.write("**Suggested questions**")
            for question in suggested_questions(result):
                if st.button(question, key=f"suggested_{chat_key}_{question}"):
                    st.session_state[chat_key].append(("You", question))
                    st.session_state[chat_key].append(("Study Bot", answer_question(question, result)))
        else:
            st.warning("Chat needs readable text. For scanned PDFs, add OCR first.")

        for role, message in st.session_state[chat_key]:
            with st.chat_message("user" if role == "You" else "assistant"):
                st.markdown(message)

        question = st.chat_input("Ask a question from this document...")
        if question:
            st.session_state[chat_key].append(("You", question))
            st.session_state[chat_key].append(("Study Bot", answer_question(question, result)))
            st.rerun()

    with text_tab:
        st.subheader("Extracted Full Text")
        st.text_area("Text", value=result.text, height=500)
else:
    st.info("Upload a document to begin.")
