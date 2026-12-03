import wave
import streamlit as st
import pymupdf
import re
import json
import tempfile
import os
import html
from audio_recorder_streamlit import audio_recorder
from groq import Groq

# ---------------------------------------------------------
# BLACK LABEL × EXECUTIVE PRO — GLOBAL UI
# ---------------------------------------------------------

st.set_page_config(
    page_title="AI Interviewer | Executive Assessment",
    page_icon="◼",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>

    /* ---------- GLOBAL ---------- */

    .stApp {
        background: #0b0d10;
        color: #f5f5f5;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stToolbar"] {
        visibility: hidden;
    }

    /* ---------- MAIN CONTAINER ---------- */

    .block-container {
        max-width: 1400px;
        padding-top: 2.5rem;
        padding-bottom: 4rem;
    }

    /* ---------- TEXT ---------- */

    h1, h2, h3, h4, p, label {
        color: #f5f5f5 !important;
    }

    .stCaption {
        color: #9ca3af !important;
    }

    /* ---------- BUTTONS ---------- */

    .stButton > button {
        border-radius: 8px;
        border: 1px solid #343941;
        background: #15181d;
        color: #ffffff;
        font-weight: 600;
        min-height: 44px;
        transition: all 0.2s ease;
    }

    .stButton > button:hover {
        border-color: #ffffff;
        background: #20242b;
        color: #ffffff;
    }

    /* ---------- FILE UPLOADER ---------- */

    [data-testid="stFileUploader"] {
        background: #111419;
        border: 1px solid #2c3037;
        border-radius: 12px;
        padding: 12px;
    }

    /* ---------- METRIC CARDS ---------- */

    [data-testid="stMetric"] {
        background: #111419;
        border: 1px solid #2c3037;
        border-radius: 12px;
        padding: 18px;
    }

    [data-testid="stMetricLabel"] {
        color: #9ca3af !important;
    }

    [data-testid="stMetricValue"] {
        color: #ffffff !important;
    }

    /* ---------- DIVIDERS ---------- */

    hr {
        border-color: #292d33 !important;
    }

    /* ---------- ALERTS ---------- */

    [data-testid="stAlert"] {
        border-radius: 10px;
    }

    /* ---------- CONTAINERS ---------- */

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #111419;
        border-color: #2c3037;
        border-radius: 12px;
    }

</style>
""", unsafe_allow_html=True)

def get_groq_client():
    """Create a Groq client using Streamlit Secrets or an environment variable."""
    api_key = os.environ.get("GROQ_API_KEY")

    if not api_key:
        try:
            api_key = st.secrets["GROQ_API_KEY"]
        except Exception:
            api_key = None

    if not api_key:
        raise RuntimeError(
            "Groq API key is missing. Add GROQ_API_KEY to Streamlit Secrets."
        )

    return Groq(api_key=api_key)


def groq_json_completion(prompt):
    """Request a JSON-formatted response from the Groq chat API."""
    client = get_groq_client()
    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"}
    )

    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("Groq returned an empty response.")

    return json.loads(content)


def transcribe_with_whisper(audio_bytes):
    """Transcribe the recorded audio using Groq-hosted Whisper."""
    client = get_groq_client()
    transcription = client.audio.transcriptions.create(
        file=("candidate_answer.wav", audio_bytes),
        model="whisper-large-v3-turbo",
        response_format="json",
        temperature=0.0
    )

    return transcription.text.strip()


# ---------------------------------------------------------
# BLACK LABEL × EXECUTIVE PRO
# MAIN LANDING SECTION
# ---------------------------------------------------------

st.markdown(
"""<div style="
padding:35px 0px 25px 0px;
">
<div style="
color:#9ca3af;
font-size:0.78rem;
font-weight:800;
letter-spacing:3px;
text-transform:uppercase;
margin-bottom:12px;
">
AI INTERVIEWER
</div>

<div style="
color:#ffffff;
font-size:3.2rem;
font-weight:800;
line-height:1.05;
letter-spacing:-1px;
">
Executive Interview
<br>
Assessment Platform
</div>

<div style="
color:#9ca3af;
font-size:1.05rem;
line-height:1.6;
max-width:720px;
margin-top:18px;
">
A resume-driven AI interview system that generates
personalized questions, analyzes spoken responses,
and evaluates interview performance.
</div>
</div>""",
unsafe_allow_html=True
)
# ---------------------------------------------------------
# RESUME UPLOAD
# ---------------------------------------------------------

st.markdown(
"""<div style="
color:#ffffff;
font-size:1.25rem;
font-weight:750;
margin-bottom:5px;
">
Start Candidate Assessment
</div>

<div style="
color:#8f96a3;
font-size:0.9rem;
margin-bottom:15px;
">
Upload the candidate's resume to begin personalized interview generation.
</div>""",
unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose your resume in PDF format",
    type=["pdf"]
)

if uploaded_file is not None:

    if st.button("Extract Resume Information"):

        try:
            pdf_document = pymupdf.open(
                stream=uploaded_file.getvalue(),
                filetype="pdf"
            )

            resume_text = ""

            for page in pdf_document:
                resume_text += page.get_text()

            page_count = len(pdf_document)
            character_count = len(resume_text.strip())

            pdf_document.close()

            if character_count > 0:

                st.session_state["resume_text"] = resume_text

                st.success("Resume processed successfully!")

                col1, col2 = st.columns(2)

                col1.metric("PDF Pages", page_count)
                col2.metric("Extracted Characters", character_count)

            else:
                st.warning("No selectable text found in this PDF.")

        except Exception:
            st.error("Unable to process this PDF.")


# -----------------------------------------------------
# 2. AI RESUME ANALYSIS
# -----------------------------------------------------

def analyze_resume_with_groq(resume_text):

    prompt = f"""
You are an expert professional interviewer.

Analyze the resume below.

The candidate can belong to ANY professional field.
Examples include:
Graphic Design, Marketing, Finance, Healthcare,
Engineering, Education, Data Science, IT, Management,
or any other field.

Use ONLY information actually present in the resume.
Do not invent information.

Identify:
1. Professional field
2. Skills
3. Projects
4. Education
5. Experience

Then generate exactly 12 interview questions based on
the candidate's actual resume.

The questions should be personalized to the candidate,
not generic questions.

Return ONLY valid JSON in this format:

{{
    "profession": "professional field",
    "skills": ["skill 1", "skill 2"],
    "projects": ["project 1", "project 2"],
    "education": "short education summary",
    "experience": "short experience summary",
    "questions": [
        "question 1",
        "question 2",
        "question 3"
    ]
}}

RESUME:
{resume_text[:8000]}
"""

    analysis = groq_json_completion(prompt)

    print("AI RESUME RESPONSE:", analysis)

    return analysis

# -----------------------------------------------------
# 2. RUN AI RESUME ANALYSIS
# -----------------------------------------------------

if "resume_text" in st.session_state:

    st.divider()

    st.markdown(
"""<div style="
color:#9ca3af;
font-size:0.75rem;
font-weight:800;
letter-spacing:2px;
text-transform:uppercase;
margin-bottom:8px;
">
02 / RESUME INTELLIGENCE
</div>

<div style="
color:#ffffff;
font-size:1.8rem;
font-weight:750;
margin-bottom:6px;
">
AI Resume Analysis
</div>

<div style="
color:#8f96a3;
font-size:0.92rem;
line-height:1.5;
margin-bottom:18px;
">
Analyze the candidate's resume to identify their professional
profile, skills, projects, education, experience and
personalized interview questions.
</div>""",
unsafe_allow_html=True
)

    if st.button("Analyze Resume"):
        try:
            with st.spinner("AI is analyzing your resume..."):

                analysis = analyze_resume_with_groq(
                    st.session_state["resume_text"]
                )

            questions = analysis.get("questions", [])

            if not isinstance(questions, list) or not questions:
                raise ValueError("No interview questions generated.")

            generated_questions = [
                str(question).strip()
                for question in questions[:12]
                if str(question).strip()
            ]

            if not generated_questions:
                raise ValueError("No valid questions generated.")

            st.session_state["resume_analysis"] = analysis
            st.session_state["generated_questions"] = generated_questions

            st.session_state["current_question_index"] = 0
            st.session_state["recorded_answers"] = {}
            st.session_state["transcribed_answers"] = {}
            st.session_state["ai_evaluations"] = {}

            st.session_state["interview_completed"] = False

            st.success("Resume analysis completed successfully!")

        except Exception as error:
            st.error("Unable to analyze the resume.")
            st.write("Technical error:", str(error))

# -----------------------------------------------------
# DISPLAY CANDIDATE PROFILE
# -----------------------------------------------------

if "resume_analysis" in st.session_state:

    analysis = st.session_state["resume_analysis"]

    st.divider()

    st.markdown(
"""<div style="
color:#9ca3af;
font-size:0.75rem;
font-weight:800;
letter-spacing:2px;
text-transform:uppercase;
margin-bottom:8px;
">
03 / CANDIDATE INTELLIGENCE
</div>

<div style="
color:#ffffff;
font-size:1.8rem;
font-weight:750;
margin-bottom:6px;
">
Candidate Profile
</div>

<div style="
color:#8f96a3;
font-size:0.92rem;
line-height:1.5;
margin-bottom:20px;
">
A structured profile generated from the candidate's resume
for personalized interview assessment.
</div>""",
unsafe_allow_html=True
)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Professional Field",
            analysis.get("profession", "Not identified")
        )

    with col2:
        st.metric(
            "Skills Identified",
            len(analysis.get("skills", []))
        )

    with col3:
        st.metric(
            "Projects Identified",
            len(analysis.get("projects", []))
        )

    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.subheader("Education")
            st.write(
                analysis.get("education", "Not identified")
            )

    with col2:
        with st.container(border=True):
            st.subheader("Experience")
            st.write(
                analysis.get("experience", "Not identified")
            )

    with st.container(border=True):
        st.subheader("Skills Identified")

        skills = analysis.get("skills", [])

        st.write(
            " • ".join(str(skill) for skill in skills)
            if skills
            else "No skills identified."
        )

    with st.container(border=True):
        st.subheader("Projects")

        projects = analysis.get("projects", [])

        if projects:
            for number, project in enumerate(
                projects,
                start=1
            ):
                st.write(
                    f"**{number}.** {project}"
                )
        else:
            st.write("No projects identified.")

# -----------------------------------------------------
# 3. PERSONALIZED INTERVIEW QUESTIONS
# -----------------------------------------------------

if "generated_questions" in st.session_state:

    st.divider()

    st.markdown(
"""<div style="
color:#9ca3af;
font-size:0.75rem;
font-weight:800;
letter-spacing:2px;
text-transform:uppercase;
margin-bottom:8px;
">
04 / INTERVIEW DESIGN
</div>

<div style="
color:#ffffff;
font-size:1.8rem;
font-weight:750;
margin-bottom:6px;
">
Personalized Interview Questions
</div>

<div style="
color:#8f96a3;
font-size:0.92rem;
line-height:1.5;
margin-bottom:18px;
">
Questions generated specifically from the candidate's
resume, skills, projects and professional background.
</div>""",
unsafe_allow_html=True
)

    questions = st.session_state["generated_questions"]

    st.markdown(
        f"""
        <div style="
            background:#111419;
            border:1px solid #2c3037;
            border-radius:10px;
            padding:12px 16px;
            margin-bottom:18px;
            color:#d1d5db;
            font-size:0.9rem;
        ">
            <strong style="color:#ffffff;">
                {len(questions)}
            </strong>
            personalized interview questions generated
        </div>
        """,
        unsafe_allow_html=True
    )

    for number, question in enumerate(
        questions,
        start=1
    ):

        with st.container(border=True):

            st.markdown(
                f"**Question {number}**"
            )

            st.write(question)

# -----------------------------------------------------
# 4. AI VOICE INTERVIEWER
# -----------------------------------------------------

import asyncio
import edge_tts

if "generated_questions" in st.session_state:

    st.divider()

    st.markdown(
"""<div style="
margin-top:10px;
margin-bottom:20px;
">

<div style="
color:#9ca3af;
font-size:0.75rem;
font-weight:800;
letter-spacing:2px;
text-transform:uppercase;
margin-bottom:8px;
">
05 / LIVE INTERVIEW
</div>

<div style="
color:#ffffff;
font-size:1.8rem;
font-weight:750;
margin-bottom:6px;
">
AI Voice Interviewer
</div>

<div style="
color:#8f96a3;
font-size:0.92rem;
line-height:1.5;
">
Listen to the question and record your spoken response.
</div>

</div>""",
unsafe_allow_html=True
)

    # -------------------------------------------------
    # CURRENT QUESTION
    # -------------------------------------------------

    if "current_question_index" not in st.session_state:
        st.session_state["current_question_index"] = 0

    questions = st.session_state["generated_questions"]

    current_index = st.session_state["current_question_index"]

    # -------------------------------------------------
    # CHECK IF INTERVIEW IS STILL ACTIVE
    # -------------------------------------------------

    if current_index < len(questions):

        current_question = questions[current_index]

        progress = ((current_index + 1) / len(questions))

        st.progress(progress)

        st.markdown(
f"""<div style="
color:#9ca3af;
font-size:0.75rem;
font-weight:800;
letter-spacing:1.5px;
margin-top:12px;
margin-bottom:12px;
">
QUESTION {current_index + 1} OF {len(questions)}
</div>""",
unsafe_allow_html=True
        )

        # -------------------------------------------------
        # QUESTION CARD
        # -------------------------------------------------

        st.markdown(
f"""<div style="
background:#111419;
border:1px solid #343941;
border-radius:14px;
padding:30px;
margin-bottom:20px;
">

<div style="
color:#9ca3af;
font-size:0.75rem;
font-weight:800;
letter-spacing:1.5px;
text-transform:uppercase;
margin-bottom:14px;
">
INTERVIEW QUESTION
</div>

<div style="
color:#ffffff;
font-size:1.35rem;
line-height:1.6;
font-weight:650;
">
{current_question}
</div>

</div>""",
unsafe_allow_html=True
        )

# -------------------------------------------------
        # SPEAK QUESTION
        # -------------------------------------------------

        st.markdown(
        """<div style="
        color:#9ca3af;
        font-size:0.75rem;
        font-weight:800;
        letter-spacing:1.5px;
        text-transform:uppercase;
        margin-top:10px;
        margin-bottom:10px;
        ">
        QUESTION AUDIO
        </div>""",
        unsafe_allow_html=True
        )

        if st.button(
            "Speak Current Question",
            use_container_width=True
        ):

            async def generate_question_audio(text):

                communication = edge_tts.Communicate(
                    text,
                    voice="en-US-AriaNeural"
                )

                await communication.save(
                    "current_question.mp3"
                )

            asyncio.run(
                generate_question_audio(
                    current_question
                )
            )

            with open(
                "current_question.mp3",
                "rb"
            ) as audio_file:

                st.audio(
                    audio_file.read(),
                    format="audio/mp3"
                )


                # -------------------------------------------------
        # RECORD CANDIDATE'S ANSWER
        # -------------------------------------------------

        st.markdown(
"""<div style="
color:#9ca3af;
font-size:0.75rem;
font-weight:800;
letter-spacing:1.5px;
text-transform:uppercase;
margin-top:24px;
margin-bottom:8px;
">
CANDIDATE RESPONSE
</div>

<div style="
color:#ffffff;
font-size:1.15rem;
font-weight:700;
margin-bottom:5px;
">
Record Your Answer
</div>

<div style="
color:#8f96a3;
font-size:0.9rem;
line-height:1.5;
margin-bottom:15px;
">
Speak naturally and answer the question as you would
in a professional interview.
</div>""",
            unsafe_allow_html=True
        )
        st.markdown(
"""<div style="
background:#111419;
border:1px solid #2c3037;
border-radius:10px;
padding:14px 16px;
margin-bottom:15px;
color:#9ca3af;
font-size:0.85rem;
">
Maximum recording time: <strong style="color:#ffffff;">30 seconds</strong>
</div>""",
            unsafe_allow_html=True
        )

        audio_bytes = audio_recorder(
            text="Start Recording",
            energy_threshold=(-1.0, 1.0),
            pause_threshold=30.0,
            key=f"fixed_recording_{current_index}"
        )

        # -------------------------------------------------
        # PROCESS RECORDING
        # -------------------------------------------------
        if audio_bytes:

            audio_path = tempfile.NamedTemporaryFile(
                suffix=".wav",
                delete=False
            ).name

            try:

                with open(
                    audio_path,
                    "wb"
                ) as audio_file:

                    audio_file.write(audio_bytes)
                # -------------------------------------------------
                # CHECK RECORDING DURATION
                # -------------------------------------------------

                with wave.open(
                    audio_path,
                    "rb"
                ) as audio_file:

                    frame_count = audio_file.getnframes()
                    sample_rate = audio_file.getframerate()

                    duration = (
                        frame_count
                        / float(sample_rate)
                    )

                # -------------------------------------------------
                # 30-SECOND LIMIT
                # -------------------------------------------------

                if duration > 30:

                    with wave.open(
                        audio_path,
                        "rb"
                    ) as source:

                        frame_rate = source.getframerate()
                        max_frames = int(
                            frame_rate * 30
                        )

                        frames = source.readframes(
                            max_frames
                        )

                        audio_params = source.getparams()

                    limited_audio_path = None

                    try:

                        with tempfile.NamedTemporaryFile(
                            suffix=".wav",
                            delete=False
                        ) as limited_audio:

                            limited_audio_path = (
                                limited_audio.name
                            )

                        with wave.open(
                            limited_audio_path,
                            "wb"
                        ) as limited_audio:

                            limited_audio.setparams(
                                audio_params
                            )

                            limited_audio.writeframes(
                                frames
                            )

                        with open(
                            limited_audio_path,
                            "rb"
                        ) as limited_file:

                            audio_bytes = limited_file.read()

                    finally:

                        if (
                            limited_audio_path
                            and os.path.exists(
                                limited_audio_path
                            )
                        ):

                            os.remove(
                                limited_audio_path
                            )

                # -------------------------------------------------
                # STORE RECORDING
                # -------------------------------------------------

                st.session_state[
                    "recorded_answers"
                ][current_index] = audio_bytes

                st.success(
                    "Your recording has been received!"
                )

                # -------------------------------------------------
                # PLAY RECORDING
                # -------------------------------------------------

                st.audio(
                    audio_bytes,
                    format="audio/wav"
                )
                # -------------------------------------------------
                # TRANSCRIPTION
                # -------------------------------------------------

                st.session_state.setdefault(
                    "transcribed_answers",
                    {}
                )

                if (
                    current_index
                    not in st.session_state[
                        "transcribed_answers"
                    ]
                ):

                    st.write(
                        "Processing your recorded answer..."
                    )

                    try:

                        transcription = (
                            transcribe_with_whisper(
                                audio_bytes
                            )
                        )

                        st.session_state[
                            "transcribed_answers"
                        ][current_index] = transcription

                        st.success(
                            "Transcription completed!"
                        )

                        st.write("**Your Answer:**")
                        st.write(transcription)

                        st.rerun()

                    except Exception as e:

                        st.error(
                            "Speech-to-text processing failed."
                        )

                        st.error(str(e))

            finally:

                if os.path.exists(audio_path):
                    os.remove(audio_path)


# -------------------------------------------------
# NEXT QUESTION
# -------------------------------------------------

if "current_question_index" in st.session_state:

    current_index = st.session_state[
        "current_question_index"
    ]

    generated_questions = st.session_state.get(
        "generated_questions",
        []
    )

    st.markdown(
        "<br>",
        unsafe_allow_html=True
    )

    if current_index < len(generated_questions) - 1:

        if st.button(
            "Next Question →",
            use_container_width=True
        ):

            st.session_state[
                "current_question_index"
            ] += 1

            st.rerun()

    else:

        if st.button(
            "Finish Interview",
            use_container_width=True
        ):

            st.session_state[
                "interview_completed"
            ] = True

            st.rerun()

#-----------------------------------------------------
# INTERVIEW COMPLETED
# -----------------------------------------------------

if st.session_state.get(
    "interview_completed",
    False
):

    st.divider()

    st.header("🎉 Interview Completed")

    st.success(
        "Your interview has been completed successfully!"
    )

    st.subheader("Final Interview Report")

    # Get stored AI evaluations
    evaluations = st.session_state.get(
        "ai_evaluations",
        {}
    )

    # Get total questions
    total_questions = len(
        st.session_state.get(
            "generated_questions",
            []
        )
    )

    # Count answered and skipped questions
    answered_questions = len(evaluations)

    skipped_questions = (
        total_questions - answered_questions
    )

    # -------------------------------------------------
    # CALCULATE AVERAGE SCORES
    # -------------------------------------------------

    relevance_scores = []
    clarity_scores = []
    completeness_scores = []
    communication_scores = []

    for evaluation in evaluations.values():

        if isinstance(evaluation, dict):

            if "relevance" in evaluation:
                relevance_scores.append(
                    float(evaluation["relevance"])
                )

            if "clarity" in evaluation:
                clarity_scores.append(
                    float(evaluation["clarity"])
                )

            if "completeness" in evaluation:
                completeness_scores.append(
                    float(evaluation["completeness"])
                )

            if "communication" in evaluation:
                communication_scores.append(
                    float(evaluation["communication"])
                )

    def calculate_average(scores):

        if scores:
            return round(
                sum(scores) / len(scores),
                2
            )

        return 0

    average_relevance = calculate_average(
        relevance_scores
    )

    average_clarity = calculate_average(
        clarity_scores
    )

    average_completeness = calculate_average(
        completeness_scores
    )

    average_communication = calculate_average(
        communication_scores
    )

    # -------------------------------------------------
    # OVERALL SCORE
    # -------------------------------------------------

    overall_score = round(
        (
            average_relevance
            + average_clarity
            + average_completeness
            + average_communication
        ) / 20 * 100,
        1
    )

    # -------------------------------------------------
    # OVERALL SCORE DISPLAY
    # -------------------------------------------------

    st.markdown(
        f"""
        <div style="
            padding:25px;
            border-radius:15px;
            text-align:center;
            background-color:#1f1f1f;
            margin-bottom:20px;
        ">
            <h2>Overall Interview Score</h2>
            <h1>{overall_score} / 100</h1>
        </div>
        """,
        unsafe_allow_html=True
    )

    # -------------------------------------------------
    # PERFORMANCE EVALUATION
    # -------------------------------------------------

    st.subheader("Performance Evaluation")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Relevance",
        f"{average_relevance} / 5"
    )

    col2.metric(
        "Clarity",
        f"{average_clarity} / 5"
    )

    col3.metric(
        "Completeness",
        f"{average_completeness} / 5"
    )

    col4.metric(
        "Communication",
        f"{average_communication} / 5"
    )

    # -------------------------------------------------
    # INTERVIEW SUMMARY
    # -------------------------------------------------

    st.subheader("Interview Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Questions",
        total_questions
    )

    col2.metric(
        "Questions Answered",
        answered_questions
    )

    col3.metric(
        "Questions Skipped",
        skipped_questions
    )


    # -------------------------------------------------
    # QUESTION-WISE PERFORMANCE
    # -------------------------------------------------

    st.subheader("Question-wise Performance")

    for index, evaluation in evaluations.items():

        st.markdown(
            f"**Question {index + 1}**"
        )

        if isinstance(evaluation, dict):

            relevance = evaluation.get("relevance", "N/A")
            clarity = evaluation.get("clarity", "N/A")
            completeness = evaluation.get("completeness", "N/A")
            communication = evaluation.get("communication", "N/A")

            st.write(
                f"Relevance: {relevance}/5 | "
                f"Clarity: {clarity}/5 | "
                f"Completeness: {completeness}/5 | "
                f"Communication: {communication}/5"
            )

            strengths = evaluation.get("strengths", "")
            improvement = evaluation.get("improvement", "")

            if strengths:
                safe_strengths = html.escape(str(strengths))

                st.markdown(
                    f"""
                    <div style="
                        max-width: 100%;
                        white-space: normal;
                        overflow-wrap: anywhere;
                        line-height: 1.6;
                        margin-top: 12px;
                    ">
                        <strong>Strength:</strong> {safe_strengths}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            if improvement:
                safe_improvement = html.escape(str(improvement))

                st.markdown(
                    f"""
                    <div style="
                        max-width: 100%;
                        white-space: normal;
                        overflow-wrap: anywhere;
                        line-height: 1.6;
                        margin-top: 12px;
                    ">
                        <strong>Improvement:</strong> {safe_improvement}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        st.divider()

    st.stop()


#-----------------------------------------------------
# 6. INTERVIEW ANSWER ANALYSIS
# -----------------------------------------------------


if "transcribed_answers" in st.session_state:

    current_index = st.session_state["current_question_index"]

    if current_index in st.session_state["transcribed_answers"]:

        st.divider()
        st.header("6. Interview Answer Analysis")

        # Get the transcription internally
        answer = st.session_state["transcribed_answers"][current_index]

        # Display the candidate's actual spoken answer
        st.subheader("Your Recorded Answer")
        st.write(answer)

        # Calculate word count
        word_count = len(answer.split())

        # Calculate sentence count
        sentence_count = len(
            [
                sentence
                for sentence in re.split(r'[.!?]+', answer)
                if sentence.strip()
            ]
        )

        # Count common filler words and phrases
        filler_pattern = (
            r'\b(?:um+|uh+|erm+|ah+|like|actually|basically|literally)\b'
            r'|\byou\s+know\b'
            r'|\bi\s+mean\b'
        )

        filler_count = len(
            re.findall(
                filler_pattern,
                answer,
                flags=re.IGNORECASE
            )
        )

        # Display answer metrics
        st.subheader("Answer Metrics")

        col1, col2, col3 = st.columns(3)

        col1.metric("Word Count", word_count)
        col2.metric("Sentence Count", sentence_count)
        col3.metric("Filler Words", filler_count)

# -----------------------------------------------------
# 7. AI-BASED ANSWER EVALUATION
# -----------------------------------------------------




def evaluate_answer(question, answer):

    # -----------------------------------------
    # BASIC TEXT ANALYSIS
    # -----------------------------------------

    answer_words = answer.lower().split()
    question_words = question.lower().split()

    # Remove common words
    stop_words = {
        "the", "a", "an", "is", "are", "was", "were",
        "to", "of", "and", "or", "in", "on", "for",
        "with", "how", "what", "did", "you", "your",
        "where", "when", "that", "this", "had", "have",
        "i", "my", "it", "do", "be", "as"
    }

    meaningful_question_words = [
        word.strip(".,?!")
        for word in question_words
        if word.strip(".,?!") not in stop_words
    ]

    meaningful_answer_words = [
        word.strip(".,?!")
        for word in answer_words
        if word.strip(".,?!") not in stop_words
    ]

    # -----------------------------------------
    # RELEVANCE
    # -----------------------------------------

    matching_words = set(meaningful_question_words) & set(
        meaningful_answer_words
    )

    match_count = len(matching_words)

    if match_count >= 4:
        relevance = 4
    elif match_count >= 2:
        relevance = 3
    elif match_count >= 1:
        relevance = 2
    else:
        relevance = 1

    # -----------------------------------------
    # CLARITY
    # -----------------------------------------

    word_count = len(answer_words)

    sentences = [
        s.strip()
        for s in re.split(r"[.!?]+", answer)
        if s.strip()
    ]

    sentence_count = len(sentences)

    repeated_words = 0

    for i in range(len(answer_words) - 1):
        if answer_words[i] == answer_words[i + 1]:
            repeated_words += 1

    if word_count < 10:
        clarity = 2
    elif repeated_words >= 2:
        clarity = 2
    elif sentence_count > 0 and word_count / sentence_count > 45:
        clarity = 2
    else:
        clarity = 3

    # -----------------------------------------
    # COMPLETENESS
    # -----------------------------------------

    if word_count < 20:
        completeness = 1
    elif word_count < 40:
        completeness = 2
    elif word_count < 70:
        completeness = 2
    else:
        completeness = 3

    # -----------------------------------------
    # COMMUNICATION
    # -----------------------------------------

    filler_pattern = (
        r"\b(?:um+|uh+|erm+|ah+|like|actually|basically|literally)\b"
        r"|\byou\s+know\b"
        r"|\bi\s+mean\b"
    )

    filler_count = len(
        re.findall(
            filler_pattern,
            answer,
            flags=re.IGNORECASE
        )
    )

    if filler_count >= 5 or repeated_words >= 3:
        communication = 2
    elif filler_count >= 2 or repeated_words >= 1:
        communication = 3
    else:
        communication = 4

    # -----------------------------------------
    # AI FEEDBACK
    # -----------------------------------------

    prompt = f"""
You are a professional interview evaluator.

QUESTION:
{question}

CANDIDATE ANSWER:
{answer}

Give short, specific feedback about the candidate's answer.

Mention:
1. What the candidate did well.
2. What should be improved.

Do not invent experiences or information.
Do not mention any project name, company,
skill, experience, or detail unless it appears
in the QUESTION or CANDIDATE ANSWER.

Base the feedback ONLY on the QUESTION
and CANDIDATE ANSWER.


Return ONLY valid JSON:

{{
    "strengths": "specific strength",
    "improvement": "specific improvement"
}}
"""

    try:

        ai_feedback = groq_json_completion(prompt)

        strengths = ai_feedback.get(
            "strengths",
            ""
        )

        improvement = ai_feedback.get(
            "improvement",
            ""
        )

    except Exception:

        strengths = ""
        improvement = ""

    # -----------------------------------------
    # FALLBACK FEEDBACK
    # -----------------------------------------

    if not strengths:

        if relevance >= 3:
            strengths = (
                "The answer contains some information related "
                "to the interview question."
            )
        else:
            strengths = (
                "The answer contains some understandable ideas, "
                "but it does not fully address the question."
            )

    if not improvement:

        improvement = (
            "Give one specific project example and explain "
            "the brief, your approach, the challenges you faced, "
            "and how you solved them."
        )

    # -----------------------------------------
    # FINAL RESULT
    # -----------------------------------------

    evaluation = {
        "relevance": relevance,
        "clarity": clarity,
        "completeness": completeness,
        "communication": communication,
        "strengths": strengths,
        "improvement": improvement
    }

    return evaluation
#-----------------------------------------------------
# 8. DISPLAY AI EVALUATION RESULTS
# -----------------------------------------------------

if "transcribed_answers" in st.session_state:

    current_index = st.session_state["current_question_index"]

    if (
        current_index in st.session_state["transcribed_answers"]
        and current_index < len(st.session_state["generated_questions"])
    ):

        question = st.session_state["generated_questions"][current_index]

        answer = st.session_state["transcribed_answers"][current_index]
        

        st.divider()
        st.subheader("AI-Based Answer Evaluation")

        if st.button(
            "Evaluate My Answer",
            key=f"evaluate_answer_{current_index}"
        ):

            with st.spinner("AI is evaluating your answer..."):

                try:

                    evaluation = evaluate_answer(question, answer)

                    st.session_state.setdefault(
                        "ai_evaluations", {}
                    )

                    st.session_state["ai_evaluations"][current_index] = evaluation

                except Exception as e:

                    st.error("AI evaluation could not be completed.")
                    st.error(str(e))

        if (
            "ai_evaluations" in st.session_state
            and current_index in st.session_state["ai_evaluations"]
        ):

            evaluation = st.session_state["ai_evaluations"][current_index]

            st.write("Evaluation Scores")

           
            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Relevance", evaluation["relevance"])
            col2.metric("Clarity", evaluation["clarity"])
            col3.metric("Completeness", evaluation["completeness"])
            col4.metric("Communication", evaluation["communication"])

            st.write("**Strengths**")
            st.write(evaluation["strengths"])

            st.write("**Suggestions for Improvement**")
            st.write(evaluation["improvement"])

# -----------------------------------------------------
# 9. FINAL INTERVIEW REPORT
# -----------------------------------------------------

if "generated_questions" in st.session_state:

    questions = st.session_state["generated_questions"]

    current_index = st.session_state["current_question_index"]

    # Show report after all interview questions are completed
    if current_index >= len(questions):

        st.divider()
        st.header("9. Final Interview Report")

        answers = st.session_state.get(
            "transcribed_answers", {}
        )

        evaluations = st.session_state.get(
            "ai_evaluations", {}
        )

        analysis = st.session_state.get(
            "resume_analysis", {}
        )

        st.subheader("Candidate Profile")

        st.write(
            "**Professional Field:**",
            analysis.get("profession", "Not identified")
        )

        st.write(
            "**Total Interview Questions:**",
            len(questions)
        )

        completed_answers = sum(
            1 for i in range(len(questions))
            if i in answers
        )

        completed_evaluations = sum(
            1 for i in range(len(questions))
            if i in evaluations
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Answers Recorded",
            str(completed_answers) + "/" + str(len(questions))
        )

        col2.metric(
            "Answers Evaluated",
            str(completed_evaluations) + "/" + str(len(questions))
        )

        st.divider()

        st.subheader("Detailed Interview Results")

        all_scores = []

        for i, question in enumerate(questions):

            st.markdown(
                f"### Question {i + 1}"
            )

            st.write(question)

            if i in answers:

                answer = answers[i]

                st.write("**Candidate Answer:**")
                st.write(answer)

                word_count = len(answer.split())

                sentence_count = len([
                    sentence
                    for sentence in re.split(r'[.!?]+', answer)
                    if sentence.strip()
                ])

                filler_pattern = (
                    r'\b(?:um+|uh+|erm+|ah+|like|actually|basically|literally)\b'
                    r'|\byou\s+know\b'
                    r'|\bi\s+mean\b'
                )

                filler_count = len(
                    re.findall(
                        filler_pattern,
                        answer,
                        flags=re.IGNORECASE
                    )
                )

                col1, col2, col3 = st.columns(3)

                col1.metric("Word Count", word_count)
                col2.metric("Sentence Count", sentence_count)
                col3.metric("Filler Words", filler_count)

            else:

                st.warning("Answer not recorded.")

            if i in evaluations:

                evaluation = evaluations[i]

                st.write("**Evaluation Scores**")

                col1, col2, col3, col4 = st.columns(4)

                col1.metric("Relevance", evaluation.get("relevance", 0))
                col2.metric("Clarity", evaluation.get("clarity", 0))
                col3.metric("Completeness", evaluation.get("completeness", 0))
                col4.metric("Communication", evaluation.get("communication", 0))

                st.write("**Strengths:**")
                st.write(evaluation.get("strengths", "Not available"))

                st.write("**Suggestions for Improvement:**")
                st.write(evaluation.get("improvement", "Not available"))

                for category in [
                    "relevance",
                    "clarity",
                    "completeness",
                    "communication"
                ]:

                    all_scores.append(
                        evaluation.get(category, 0)
                    )

            else:

                st.warning("Evaluation not completed.")

            st.divider()

        # Calculate overall evaluation score
        st.subheader("Overall Interview Performance")

        if all_scores:

            overall_score = sum(all_scores) / len(all_scores)

            st.metric(
                "Average Evaluation Score",
                f"{overall_score:.2f} / 5"
            )

            st.progress(
                min(overall_score / 5, 1.0)
            )

        else:

            st.info(
                "No evaluation scores are available yet."
            )

        if completed_answers == len(questions) and completed_evaluations == len(questions):

            st.success(
                "All interview questions have been answered and evaluated!"
            )

        elif completed_answers < len(questions):

            st.warning(
                "Some interview answers are missing. "
                "Only recorded answers are included in this report."
            )

        else:

            st.warning(
                "Some answers have not been evaluated yet."
            )

