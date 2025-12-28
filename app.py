# app.py
# "AI Clone of Me" – production-grade Streamlit app with PNG/PDF support

import os
import io
import json
import statistics
from typing import List, Dict, Any, Tuple

import streamlit as st

# NLP + Sentiment
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
import textstat
import spacy

# OCR and PDF
import pytesseract
from PIL import Image, ImageEnhance, ImageFilter
import pdfplumber

# LLM client (OpenAI-compatible)
from openai import OpenAI


APP_NAME = "AI Clone of Me"
DEFAULT_LLM_MODEL = "gpt-4o"


# -------------------- CACHED LOADERS -------------------- #

@st.cache_resource(show_spinner="Loading NLP models...")
def load_spacy_model():
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        from spacy.cli import download
        download("en_core_web_sm")
        nlp = spacy.load("en_core_web_sm")
    return nlp


@st.cache_resource(show_spinner="Loading sentiment analyzer...")
def load_sentiment_analyzer():
    nltk.download("vader_lexicon", quiet=True)
    return SentimentIntensityAnalyzer()


@st.cache_resource(show_spinner="Initializing LLM client...")
def get_openai_client(api_key: str) -> OpenAI:
    return OpenAI(api_key=api_key)


# -------------------- TEXT EXTRACTION HELPERS -------------------- #

def extract_text_from_image(image_file) -> str:
    try:
        img = Image.open(image_file)
        img = img.convert('L')
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(2)
        img = img.filter(ImageFilter.MedianFilter())
        text = pytesseract.image_to_string(img)
        return text.strip()
    except Exception as e:
        st.warning(f"Could not extract text from image: {e}")
        return ""


def extract_text_from_pdf(pdf_file) -> str:
    try:
        text = ""
        with pdfplumber.open(pdf_file) as pdf:
            for i, page in enumerate(pdf.pages):
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n\n"
                else:
                    st.warning(f"Page {i+1} of PDF had no extractable text.")
        return text.strip()
    except Exception as e:
        st.warning(f"Could not extract text from PDF: {e}")
        return ""


def read_uploaded_files(uploaded_files) -> List[str]:
    texts = []
    for f in uploaded_files:
        try:
            file_ext = f.name.split('.')[-1].lower() if '.' in f.name else ''

            if file_ext in ['png', 'jpg', 'jpeg']:
                text = extract_text_from_image(f)
                if text:
                    texts.append(text)
                    st.info(f"Extracted {len(text)} characters from image: {f.name}")
                else:
                    st.warning(f"No text found in image: {f.name}")

            elif file_ext == 'pdf':
                text = extract_text_from_pdf(f)
                if text:
                    texts.append(text)
                    st.info(f"Extracted {len(text)} characters from PDF: {f.name}")
                else:
                    st.warning(f"No text extracted from PDF: {f.name}")

            else:
                content = f.read()
                if isinstance(content, bytes):
                    content = content.decode("utf-8", errors="ignore")
                if content.strip():
                    texts.append(content)

        except Exception as e:
            st.error(f"Error processing {f.name}: {e}")
            continue
    return texts


# -------------------- STYLE ANALYSIS LOGIC -------------------- #

def _basic_stats(values: List[float]) -> Tuple[float, float]:
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(statistics.mean(values)), float(statistics.pstdev(values))


def extract_style_features(texts: List[str]) -> Dict[str, Any]:
    nlp = load_spacy_model()
    sia = load_sentiment_analyzer()

    combined = "\n\n".join(t for t in texts if t and t.strip())
    doc = nlp(combined)

    sentences = list(doc.sents)
    words = [t for t in doc if t.is_alpha]
    tokens_lower = [t.text.lower() for t in words]

    sent_lengths = [len([t for t in sent if t.is_alpha]) for sent in sentences]
    avg_sent_len, std_sent_len = _basic_stats(sent_lengths)

    distinct_tokens = set(tokens_lower)
    type_token_ratio = len(distinct_tokens) / max(1, len(tokens_lower))
    avg_word_length = sum(len(w) for w in tokens_lower) / max(1, len(tokens_lower))

    complex_word_count = sum(1 for w in distinct_tokens if textstat.syllable_count(w) >= 3)
    complex_word_ratio = complex_word_count / max(1, len(distinct_tokens))

    try:
        fk_grade = textstat.flesch_kincaid_grade(combined)
    except Exception:
        fk_grade = 0.0

    pronouns = [t for t in doc if t.pos_ == "PRON"]
    verbs = [t for t in doc if t.pos_ == "VERB"]
    nouns = [t for t in doc if t.pos_ == "NOUN" or t.pos_ == "PROPN"]

    imperative_count = 0
    question_count = 0
    for sent in sentences:
        text = sent.text.strip()
        if text.endswith("?"):
            question_count += 1
        tokens = [t for t in sent if t.is_alpha]
        if tokens and tokens[0].pos_ == "VERB":
            imperative_count += 1

    total_sents = max(1, len(sentences))
    directness_index = imperative_count / total_sents
    question_ratio = question_count / total_sents

    num_content = len(nouns)
    num_personal = len(pronouns) + len(verbs)
    formality_score = num_content / max(1, (num_content + num_personal))

    hedging_markers = {"maybe", "perhaps", "possibly", "might", "could", "seems", "seem", "probably"}
    hedges = sum(1 for w in tokens_lower if w in hedging_markers)
    hedging_per_100 = hedges / max(1, len(tokens_lower)) * 100

    compounds = []
    pos_scores = []
    neg_scores = []
    neu_scores = []
    for sent in sentences:
        s = sent.text.strip()
        if not s:
            continue
        scores = sia.polarity_scores(s)
        compounds.append(scores["compound"])
        pos_scores.append(scores["pos"])
        neg_scores.append(scores["neg"])
        neu_scores.append(scores["neu"])

    avg_compound, std_compound = _basic_stats(compounds)
    avg_pos, _ = _basic_stats(pos_scores)
    avg_neg, _ = _basic_stats(neg_scores)
    avg_neu, _ = _basic_stats(neu_scores)

    features = {
        "global": {
            "char_count": len(combined),
            "word_count": len(tokens_lower),
            "sentence_count": len(sentences),
        },
        "sentence_structure": {
            "avg_sentence_length_words": avg_sent_len,
            "sentence_length_std": std_sent_len,
        },
        "vocabulary": {
            "type_token_ratio": type_token_ratio,
            "avg_word_length": avg_word_length,
            "complex_word_ratio": complex_word_ratio,
            "fk_grade_level": fk_grade,
        },
        "tone": {
            "formality_score": formality_score,
            "directness_index": directness_index,
            "question_ratio": question_ratio,
            "hedging_per_100_words": hedging_per_100,
        },
        "emotion": {
            "avg_compound_sentiment": avg_compound,
            "compound_sentiment_std": std_compound,
            "avg_pos_sentiment": avg_pos,
            "avg_neg_sentiment": avg_neg,
            "avg_neu_sentiment": avg_neu,
        },
    }
    return features


def build_style_profile(features: Dict[str, Any]) -> Dict[str, Any]:
    vocab = features["vocabulary"]
    tone = features["tone"]
    emotion = features["emotion"]
    sentence = features["sentence_structure"]

    def clamp01(x: float) -> float:
        return max(0.0, min(1.0, x))

    avg_len_norm = clamp01(sentence["avg_sentence_length_words"] / 30.0)
    lexical_diversity_norm = clamp01(vocab["type_token_ratio"] / 0.7)
    complexity_norm = clamp01(vocab["complex_word_ratio"] / 0.3)
    formality_norm = clamp01(tone["formality_score"])
    directness_norm = clamp01(tone["directness_index"] / 0.5)
    question_norm = clamp01(tone["question_ratio"] / 0.5)
    hedging_norm = clamp01(tone["hedging_per_100_words"] / 10.0)
    positivity_norm = clamp01((emotion["avg_compound_sentiment"] + 1) / 2)
    emotional_variability_norm = clamp01(emotion["compound_sentiment_std"])

    style_profile = {
        "normalized": {
            "sentence_length": avg_len_norm,
            "lexical_diversity": lexical_diversity_norm,
            "vocabulary_complexity": complexity_norm,
            "formality": formality_norm,
            "directness": directness_norm,
            "questioning": question_norm,
            "hedging": hedging_norm,
            "positivity": positivity_norm,
            "emotional_variability": emotional_variability_norm,
        },
        "raw_features": features,
        "summary": {
            "sentence_length": "short" if avg_len_norm < 0.33 else "medium" if avg_len_norm < 0.66 else "long",
            "tone": "informal" if formality_norm < 0.4 else "balanced" if formality_norm < 0.7 else "formal",
            "emotional_color": "generally positive" if positivity_norm > 0.6 else "neutral" if 0.4 <= positivity_norm <= 0.6 else "more cautious/negative",
            "hedging_style": "very direct" if hedging_norm < 0.3 else "occasionally cautious" if hedging_norm < 0.7 else "frequently hedged",
        },
    }
    return style_profile


def style_profile_to_instructions(profile: Dict[str, Any], intensity: float, task_type: str) -> str:
    n = profile["normalized"]
    s = profile["summary"]

    def scaled(percent: float) -> float:
        return max(0.0, min(1.0, percent * intensity))

    target_sentence_len = "very short" if scaled(n["sentence_length"]) < 0.25 else "short" if scaled(n["sentence_length"]) < 0.45 else "medium" if scaled(n["sentence_length"]) < 0.7 else "long"
    tone_phrase = s["tone"]
    emotional_phrase = s["emotional_color"]
    hedging_phrase = s["hedging_style"]
    directness_phrase = "be direct and action-oriented" if scaled(n["directness"]) > 0.6 else "be balanced between suggestions and questions" if scaled(n["directness"]) > 0.3 else "be exploratory and ask clarifying questions"

    task_phrase = {
        "Advice": "Give practical, scenario-aware advice.",
        "Answer": "Provide clear, structured answers with reasoning.",
        "Short message": "Write brief, conversational messages.",
    }.get(task_type, "Respond helpfully in the user's style.")

    instructions = f"""You are an AI clone of the user. You MUST write in the user's characteristic style.

High-level style:
- Overall tone: {tone_phrase}, {emotional_phrase}, and {hedging_phrase}.
- Sentence length: Aim for {target_sentence_len} sentences.
- Directness: {directness_phrase}
- Lexical diversity: Use a varied vocabulary, but keep it natural for the user.
- Emotional style: Mirror the user's typical positivity/negativity and variability.

Concrete stylistic behaviors (scale by intensity={intensity:.2f}):
- If the user is more formal, prefer complete sentences, avoid slang, and use precise wording.
- If the user is more informal, allow contractions and a conversational voice.
- Match the user's question-asking habit (ask follow-up questions only if that matches their style).
- Match typical use of hedging or certainty (e.g., "maybe", "probably" vs. confident statements).

Task-specific guidance:
- {task_phrase}

Do NOT mention that you are cloning a style. Just write as if you were the user."""
    return instructions.strip()


# -------------------- LLM GENERATION -------------------- #

def generate_clone_response(
    user_instruction: str,
    task_type: str,
    style_profile: Dict[str, Any],
    intensity: float,
    api_key: str,
    model_name: str = DEFAULT_LLM_MODEL,
    temperature: float = 0.7,
    max_tokens: int = 600,
) -> str:
    system_prompt = style_profile_to_instructions(
        profile=style_profile,
        intensity=intensity,
        task_type=task_type,
    )
    client = get_openai_client(api_key)
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_instruction},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content.strip()


# -------------------- COMPARISON METRICS -------------------- #

def compare_texts(original: str, clone: str) -> Dict[str, Any]:
    nlp = load_spacy_model()
    sia = load_sentiment_analyzer()

    doc_orig = nlp(original)
    doc_clone = nlp(clone)

    sents_orig = list(doc_orig.sents)
    sents_clone = list(doc_clone.sents)

    orig_lengths = [len([t for t in s if t.is_alpha]) for s in sents_orig]
    clone_lengths = [len([t for t in s if t.is_alpha]) for s in sents_clone]
    avg_orig, _ = _basic_stats(orig_lengths)
    avg_clone, _ = _basic_stats(clone_lengths)

    def avg_compound(text: str) -> float:
        scores = [sia.polarity_scores(s.strip())["compound"] for s in text.split(".") if s.strip()]
        return float(statistics.mean(scores)) if scores else 0.0

    sent_orig = avg_compound(original)
    sent_clone = avg_compound(clone)

    tokens_orig = {t.text.lower() for t in doc_orig if t.is_alpha}
    tokens_clone = {t.text.lower() for t in doc_clone if t.is_alpha}
    overlap = tokens_orig.intersection(tokens_clone)
    jaccard = len(overlap) / max(1, len(tokens_orig.union(tokens_clone)))

    return {
        "avg_sentence_length_original": avg_orig,
        "avg_sentence_length_clone": avg_clone,
        "avg_compound_sentiment_original": sent_orig,
        "avg_compound_sentiment_clone": sent_clone,
        "jaccard_vocab_overlap": jaccard,
    }


# -------------------- UI HELPERS -------------------- #

def init_session_state():
    if "onboarded" not in st.session_state:
        st.session_state.onboarded = False
    if "user_texts" not in st.session_state:
        st.session_state.user_texts = []
    if "style_features" not in st.session_state:
        st.session_state.style_features = None
    if "style_profile" not in st.session_state:
        st.session_state.style_profile = None
    if "last_original" not in st.session_state:
        st.session_state.last_original = ""
    if "last_clone" not in st.session_state:
        st.session_state.last_clone = ""
    if "style_intensity" not in st.session_state:
        st.session_state.style_intensity = 1.0


def render_onboarding():
    st.title(APP_NAME)
    st.subheader("An AI that writes like you do — privately, transparently, and on your terms.")

    st.markdown("""
### What this app does

- Learns your writing and thinking style from text you provide (chat logs, essays, notes).
- Analyzes tone, vocabulary complexity, sentence structure, and emotional style.
- Generates new responses (advice, answers, short messages) in your style.

### Privacy-first by design

- Your text is processed **only in memory** for your active session.
- The app does **not** write your data to disk, databases, or analytics tools.
- When you close the browser session or hit "Reset session", your data is gone.

> If you enable LLM generation with your own API key, your text is sent to that provider under their terms.  
> This app itself never stores your key or text anywhere permanent.
""")

    st.markdown("### Ready to create your AI clone?")
    if st.button("I understand and agree – Get started"):
        st.session_state.onboarded = True
        st.rerun()


def render_analyze_tab():
    st.header("1. Upload & Analyze Your Writing")

    col_left, col_right = st.columns([2, 1])

    with col_left:
        uploaded = st.file_uploader(
            "Upload text files (chat logs, essays, notes, images, PDFs). Nothing is saved.",
            type=["txt", "md", "csv", "json", "png", "jpg", "jpeg", "pdf"],
            accept_multiple_files=True,
            help="You can upload multiple files up to a few MB each.",
        )

        st.markdown("Or paste text directly:")
        pasted = st.text_area(
            "Paste text here",
            height=180,
            placeholder="Paste your chats, essays, or notes...",
        )

        if st.button("Analyze Style", type="primary"):
            texts = []
            if uploaded:
                texts.extend(read_uploaded_files(uploaded))
            if pasted and pasted.strip():
                texts.append(pasted)

            if not texts:
                st.warning("Please upload or paste at least some text.")
                return

            with st.spinner("Analyzing your style..."):
                features = extract_style_features(texts)
                profile = build_style_profile(features)

            st.session_state.user_texts = texts
            st.session_state.style_features = features
            st.session_state.style_profile = profile

            st.success("Style analysis complete. You can now generate in your style.")

    with col_right:
        st.markdown("""
#### Tips for good results

- Provide at least **1–2k words** of your own writing.
- Use texts from **similar contexts** (e.g., advice emails, essays).
- Avoid mixing multiple people's writing in one upload.
""")

    if st.session_state.style_profile:
        st.markdown("---")
        st.subheader("What the AI learned about your style")

        profile = st.session_state.style_profile
        features = profile["raw_features"]
        summary = profile["summary"]
        norm = profile["normalized"]

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric("Avg sentence length (words)", f"{features['sentence_structure']['avg_sentence_length_words']:.1f}")
            st.metric("Lexical diversity (TTR)", f"{features['vocabulary']['type_token_ratio']:.2f}")
        with c2:
            st.metric("Formality score", f"{features['tone']['formality_score']:.2f}")
            st.metric("Directness index", f"{features['tone']['directness_index']:.2f}")
        with c3:
            st.metric("Avg compound sentiment", f"{features['emotion']['avg_compound_sentiment']:.2f}")
            st.metric("Hedging per 100 words", f"{features['tone']['hedging_per_100_words']:.1f}")

        st.markdown("##### High-level style summary")
        st.write(f"- Sentence length: **{summary['sentence_length']}** (normalized={norm['sentence_length']:.2f})")
        st.write(f"- Tone: **{summary['tone']}** (formality={norm['formality']:.2f})")
        st.write(f"- Emotional color: **{summary['emotional_color']}**, positivity={norm['positivity']:.2f}")
        st.write(f"- Hedging: **{summary['hedging_style']}** (normalized={norm['hedging']:.2f})")


def render_generate_tab():
    st.header("2. Generate New Text in Your Style")

    if not st.session_state.style_profile:
        st.info("Please analyze your writing first in the 'Upload & Analyze' tab.")
        return

    col_settings, col_main = st.columns([1, 2])

    with col_settings:
        st.markdown("##### Style controls")

        intensity = st.slider(
            "Style intensity",
            min_value=0.5,
            max_value=1.8,
            value=float(st.session_state.style_intensity),
            step=0.1,
            help="How strongly the AI should mimic your style. Lower = softer, higher = more exaggerated.",
        )
        st.session_state.style_intensity = intensity

        task_type = st.radio("Task type", options=["Advice", "Answer", "Short message"], index=0)

        st.markdown("##### Generation settings")
        api_key = st.text_input(
            "OpenAI API key (required for generation)",
            type="password",
            help="The key is used only in your current session and not stored.",
        )
        model_name = st.text_input("Model name", value=DEFAULT_LLM_MODEL, help="Any chat-capable OpenAI model.")
        temperature = st.slider("Creativity (temperature)", min_value=0.0, max_value=1.2, value=0.7, step=0.1)

    with col_main:
        st.markdown("##### What should your AI clone write?")
        instruction = st.text_area(
            "Describe the response you want.",
            height=200,
            placeholder="Examples:\n- Give my friend advice about switching careers.\n- Answer a student's question about overfitting in ML.\n- Draft a short message cancelling a meeting but staying friendly.",
        )

        if st.button("Generate in my style", type="primary"):
            if not api_key:
                st.error("Please provide an OpenAI API key to generate text.")
                return
            if not instruction.strip():
                st.error("Please describe what you want the AI clone to write.")
                return

            with st.spinner("Generating your AI clone response..."):
                try:
                    output = generate_clone_response(
                        user_instruction=instruction.strip(),
                        task_type=task_type,
                        style_profile=st.session_state.style_profile,
                        intensity=intensity,
                        api_key=api_key.strip(),
                        model_name=model_name.strip(),
                        temperature=temperature,
                    )
                except Exception as e:
                    st.error(f"Generation failed: {e}")
                    return

            st.session_state.last_original = instruction.strip()
            st.session_state.last_clone = output

            st.markdown("###### AI clone output")
            st.write(output)

            with st.expander("Show underlying style instructions (for evaluation)"):
                sys_prompt = style_profile_to_instructions(
                    st.session_state.style_profile,
                    intensity=intensity,
                    task_type=task_type,
                )
                st.code(sys_prompt, language="markdown")


def render_compare_tab():
    st.header("3. Compare Original vs. AI Clone")

    if not st.session_state.last_clone:
        st.info("Generate at least one AI clone response first in the 'Generate' tab.")
        return

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("##### Original text (you)")
        original = st.text_area("Original text", value=st.session_state.last_original, height=220)

    with col_right:
        st.markdown("##### AI clone output")
        clone = st.text_area("Clone text", value=st.session_state.last_clone, height=220)

    if st.button("Analyze similarity"):
        if not original.strip() or not clone.strip():
            st.error("Both original and clone texts must be non-empty.")
            return

        with st.spinner("Computing similarity metrics..."):
            metrics = compare_texts(original.strip(), clone.strip())

        st.markdown("###### Similarity metrics (heuristic)")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Avg sent length (orig)", f"{metrics['avg_sentence_length_original']:.1f}")
            st.metric("Avg sent length (clone)", f"{metrics['avg_sentence_length_clone']:.1f}")
        with c2:
            st.metric("Compound sentiment (orig)", f"{metrics['avg_compound_sentiment_original']:.2f}")
            st.metric("Compound sentiment (clone)", f"{metrics['avg_compound_sentiment_clone']:.2f}")
        with c3:
            st.metric("Vocab Jaccard overlap", f"{metrics['jaccard_vocab_overlap']:.2f}")

        st.caption("These are coarse indicators for evaluation and academic analysis, not a formal authorship attribution tool.")


def render_profile_tab():
    st.header("4. Style Profile JSON (for research & export)")

    if not st.session_state.style_profile:
        st.info("No style profile yet. Analyze your writing first.")
        return

    profile = st.session_state.style_profile

    st.markdown("##### Human-readable summary")
    st.write(profile["summary"])

    st.markdown("##### Full profile object")
    st.json(profile)

    json_bytes = io.BytesIO(json.dumps(profile, indent=2).encode("utf-8"))
    st.download_button(
        "Download profile as JSON",
        data=json_bytes,
        file_name="ai_clone_of_me_style_profile.json",
        mime="application/json",
    )


def render_about_tab():
    st.header("5. System Design & Ethics")

    st.markdown("""
### System design (high level)

- **Frontend**: Single-page Streamlit app with multi-tab navigation.
- **State**: `st.session_state` holds your texts, style features, and last generations.
- **NLP engine**: spaCy + textstat + VADER sentiment for multi-dimensional style analysis.
- **Style profile**: Normalized feature vector + textual summary that feeds prompt engineering.
- **LLM engine**: OpenAI-compatible chat model for style-aware generation (you provide the key).
- **Privacy**: No database, no file writes, no analytics. All data is ephemeral per session.

### Style profiling logic

- **Tone**: Formally vs. informally weighted via pronoun/verb vs. noun distribution, question ratio, and hedging frequency.
- **Vocabulary complexity**: Type-token ratio, average word length, complex word ratio, and readability grade.
- **Sentence length**: Average and variance of sentence length in words.
- **Emotional style**: Average and variability of sentiment polarity and valence across sentences.
- These feed a normalized [0, 1] profile used to build natural language style instructions.

### Ethical disclaimer

- This app is intended for **personal productivity, self-reflection, and stylistic research**.
- It is **not** intended for impersonation, fraud, or deceptive use (e.g., pretending to be someone else).
- You remain responsible for reviewing and editing all generated content before sharing it.
- If you use this tool in academic contexts, clearly disclose that portions were AI-generated in your style.
- When connecting to external LLM APIs, your data is subject to **their** privacy and usage policies.
- Do not paste confidential, secret, or legally sensitive information into the app.
""")

    st.markdown("### Session control")
    if st.button("Reset session (clear all data)", type="secondary"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()


def main():
    st.set_page_config(page_title=APP_NAME, page_icon="🧬", layout="wide")
    init_session_state()

    if not st.session_state.onboarded:
        render_onboarding()
        return

    st.sidebar.title(APP_NAME)
    st.sidebar.caption("AI that writes like you do, with transparent style profiling.")
    st.sidebar.markdown("""
**Navigation**

1. Upload & Analyze
2. Generate
3. Compare
4. Style Profile JSON
5. About & Ethics
""")

    tab_analyze, tab_generate, tab_compare, tab_profile, tab_about = st.tabs([
        "Upload & Analyze",
        "Generate",
        "Compare",
        "Profile JSON",
        "About & Ethics",
    ])

    with tab_analyze:
        render_analyze_tab()

    with tab_generate:
        render_generate_tab()

    with tab_compare:
        render_compare_tab()

    with tab_profile:
        render_profile_tab()

    with tab_about:
        render_about_tab()


if __name__ == "__main__":
    main()