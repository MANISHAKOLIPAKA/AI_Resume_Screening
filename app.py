import importlib
import os
import sys

import google.generativeai as genai
import streamlit as st
from dotenv import load_dotenv
from services.goal_email_agent import GoalEmailAgentError, run_goal_email_agent
from utils import extract_text_from_docx, extract_text_from_pdf, format_resume_text


load_dotenv()

GEMINI_MODEL_NAME = "gemini-flash-lite-latest"
ANTHROPIC_MODEL_NAME = "claude-3-5-sonnet-latest"
OPTIMIZATION_MODES = [
    "Aggressive - Maximum keyword optimization",
    "Balanced - Keywords + readability",
    "Conservative - Minimal changes",
]


def get_gemini_model():
    """Configure and return a Gemini model if API key is available."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return None

    genai.configure(api_key=api_key)
    return genai.GenerativeModel(GEMINI_MODEL_NAME)


def get_anthropic_client():
    """Return an Anthropic client if ANTHROPIC_API_KEY is available."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return None

    try:
        anthropic_module = importlib.import_module("anthropic")
    except ModuleNotFoundError as exc:
        raise ValueError(
            "Anthropic SDK is not installed in the interpreter running this app: "
            f"{sys.executable}. Install anthropic in this same environment and restart Streamlit."
        ) from exc

    return anthropic_module.Anthropic(api_key=api_key)


def _mode_directive(mode: str) -> str:
    """Return mode-specific instructions for rewrite intensity."""
    if mode == "Aggressive - Maximum keyword optimization":
        return (
            "Optimization mode: Aggressive. Prioritize ATS keyword density and strong impact wording. "
            "Use substantial rewrites and assertive phrasing while preserving truth."
        )
    if mode == "Conservative - Minimal changes":
        return (
            "Optimization mode: Conservative. Make minimal edits, preserving the candidate's original voice and "
            "structure while fixing clarity, grammar, and ATS readability."
        )
    return (
        "Optimization mode: Balanced. Keep a clear balance between ATS keyword optimization and human readability. "
        "Improve language meaningfully without over-transforming tone."
    )


def _build_resume_prompt(resume_text: str, mode: str) -> str:
    """Build the shared ATS optimization prompt."""
    return (
        "You are an expert ATS resume reviewer. Improve the resume for ATS compatibility "
        "without inventing facts.\n\n"
        f"{_mode_directive(mode)}\n\n"
        "Resume text:\n"
        f"{resume_text}\n\n"
        "Hard requirements:\n"
        "1) Produce a SUBSTANTIALLY rewritten ATS version, not a lightly edited copy.\n"
        "2) Keep all claims truthful to the input; do not add fake companies, roles, projects, or metrics.\n"
        "3) Improve weak phrasing using strong action verbs and concise bullets.\n"
        "4) Standardize section order and formatting for ATS readability.\n"
        "5) Fix grammar, tense consistency, spacing, and punctuation issues.\n"
        "6) Rewrite at least 70% of lines in clearer wording while preserving meaning.\n"
        "7) Include role-relevant keywords inferred from the resume domain (analytics, business, operations, data).\n\n"
        "Return the result in this exact structure:\n"
        "## ATS Suggestions\n"
        "- Give specific, actionable bullet suggestions for keywords, formatting, and clarity.\n"
        "- Mention missing or weak areas based only on provided content.\n\n"
        "## Key Rewrites\n"
        "Provide 8-12 concise bullet pairs in this exact pattern:\n"
        "- Before: <original weak phrase>\n"
        "  After: <improved ATS-friendly phrase>\n\n"
        "## Modified ATS-Friendly Resume\n"
        "Provide a polished rewritten resume in plain text with clear section headings.\n"
        "Keep claims truthful and grounded in the provided resume only."
    )


def resolve_provider(provider: str) -> str:
    """Resolve explicit provider or auto fallback based on configured keys."""
    if provider in ("Gemini", "Anthropic"):
        return provider

    if os.getenv("GOOGLE_API_KEY"):
        return "Gemini"
    if os.getenv("ANTHROPIC_API_KEY"):
        return "Anthropic"

    raise ValueError("Missing API key. Add GOOGLE_API_KEY or ANTHROPIC_API_KEY in .env file.")


def generate_with_provider(prompt: str, provider: str, max_tokens: int, temperature: float) -> str:
    """Generate output from the resolved provider using shared parameters."""
    resolved_provider = resolve_provider(provider)

    if resolved_provider == "Gemini":
        model = get_gemini_model()
        if not model:
            raise ValueError("Missing GOOGLE_API_KEY in .env file.")
        response = model.generate_content(
            prompt,
            generation_config={"temperature": temperature, "max_output_tokens": max_tokens},
        )
        return (response.text or "").strip()

    client = get_anthropic_client()
    if not client:
        raise ValueError("Missing ANTHROPIC_API_KEY in .env file.")

    response = client.messages.create(
        model=ANTHROPIC_MODEL_NAME,
        max_tokens=max_tokens,
        temperature=temperature,
        messages=[{"role": "user", "content": prompt}],
    )
    text_chunks = [block.text for block in response.content if hasattr(block, "text")]
    return "\n".join(text_chunks).strip()


def optimize_resume(resume_text: str, provider: str, mode: str) -> str:
    """Generate ATS suggestions and ATS-friendly rewritten resume."""
    return generate_with_provider(
        prompt=_build_resume_prompt(resume_text, mode),
        provider=provider,
        max_tokens=3500,
        temperature=0.65,
    )


def chat_with_provider(user_input: str, provider: str) -> str:
    """Generate chatbot responses via selected provider."""
    return generate_with_provider(
        prompt=user_input,
        provider=provider,
        max_tokens=1200,
        temperature=0.7,
    )


def humanize_provider_error(error_text: str) -> str | None:
    """Return a friendly provider error message when possible."""
    lowered = error_text.lower()
    if "credit balance is too low" in lowered or "billing" in lowered:
        return (
            "Billing/credits are not available for the selected provider. "
            "Please add credits or enable billing, or switch providers."
        )
    if "quota" in lowered or "resource_exhausted" in lowered or "429" in error_text:
        return "API quota exceeded for the selected provider. Try again later or switch providers."
    return None


def apply_page_style() -> None:
    """Apply basic custom styling for a cleaner layout."""
    st.markdown(
        """
        <style>
            .main > div {
                padding-top: 1.5rem;
            }
            .block-container {
                max-width: 900px;
            }
            .section-card {
                border: 1px solid #e5e7eb;
                border-radius: 12px;
                padding: 1rem;
                background-color: #fafafa;
            }
            .subtle-text {
                color: #4b5563;
                font-size: 0.95rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> None:
    """Render application sidebar content."""
    st.sidebar.title("AI Resume Optimizer")
    st.sidebar.markdown(
        "Upload your resume and chat using Gemini or Anthropic."
    )
    st.sidebar.subheader("Model Provider")
    st.sidebar.selectbox(
        "Choose provider",
        options=["Auto", "Gemini", "Anthropic"],
        index=0,
        key="provider_select",
    )
    st.sidebar.subheader("Optimization Mode")
    st.sidebar.selectbox(
        "Choose rewrite strategy",
        options=OPTIMIZATION_MODES,
        index=1,
        key="optimization_mode",
    )
    st.sidebar.divider()
    st.sidebar.caption("Session 2: UI + multi-provider chatbot integration")


def render_main_content() -> None:
    """Render the main page layout."""
    st.title("AI Resume Optimizer")
    st.markdown("Upload your resume and get instant AI suggestions.")

    st.divider()
    st.subheader("Upload Resume")
    extracted_resume_text = ""
    with st.container(border=True):
        st.caption("Upload a PDF or DOCX file to extract and preview resume text.")
        uploaded_file = st.file_uploader(
            "Select your resume file",
            type=["pdf", "docx"],
            help="Supported formats: PDF and DOCX",
            key="resume_uploader",
        )

        if uploaded_file:
            st.success(f"Uploaded: {uploaded_file.name}")

            file_name = uploaded_file.name.lower()
            if file_name.endswith(".pdf"):
                extracted_text = extract_text_from_pdf(uploaded_file)
            else:
                extracted_text = extract_text_from_docx(uploaded_file)

            if extracted_text and extracted_text.strip():
                cleaned_text = format_resume_text(extracted_text)
                extracted_resume_text = cleaned_text
                st.text_area("Extracted Resume (Cleaned)", cleaned_text, height=300)
            else:
                st.error(
                    "Could not extract readable text from this file. "
                    "If it is a scanned PDF/image-based file, OCR support is needed."
                )

    if extracted_resume_text:
        st.session_state["resume_text_for_analysis"] = extracted_resume_text

    if st.button("Analyze Resume", use_container_width=True):
        resume_text = st.session_state.get("resume_text_for_analysis", "").strip()
        selected_provider = st.session_state.get("provider_select", "Auto")
        selected_mode = st.session_state.get("optimization_mode", OPTIMIZATION_MODES[1])
        if not resume_text:
            st.warning("Please upload a resume first.")
            return

        with st.spinner("Analyzing resume and generating ATS-friendly version..."):
            try:
                optimized_output = optimize_resume(resume_text, selected_provider, selected_mode)
                if not optimized_output:
                    st.error("No response received from the provider. Please try again.")
                    return

                st.subheader("ATS Analysis and Modified Resume")
                st.markdown(optimized_output)
                st.download_button(
                    "Download ATS Output",
                    data=optimized_output,
                    file_name="ats_resume_output.txt",
                    mime="text/plain",
                )
            except ValueError as exc:
                st.error(str(exc))
            except Exception as exc:
                friendly_error = humanize_provider_error(str(exc))
                st.error(friendly_error or f"Could not analyze resume: {exc}")

    st.divider()
    selected_provider = st.session_state.get("provider_select", "Auto")
    if selected_provider in ("Gemini", "Anthropic"):
        st.subheader(f"{selected_provider} AI Chatbot")
        st.write(f"Ask anything to {selected_provider}")
    else:
        st.subheader("AI Chatbot (Auto Provider)")
        st.write("Ask anything. The app will auto-select Gemini or Anthropic.")

    user_input = st.text_input("Enter your prompt")
    if st.button("Generate Response"):
        selected_provider = st.session_state.get("provider_select", "Auto")
        if not user_input.strip():
            st.warning("Please enter a prompt.")
            return

        with st.spinner("Generating response..."):
            try:
                response_text = chat_with_provider(user_input, selected_provider)
                st.subheader("Response")
                st.write(response_text)
            except Exception as exc:
                friendly_error = humanize_provider_error(str(exc))
                st.error(friendly_error or f"Could not generate response: {exc}")

    st.divider()
    st.subheader("Goal-Driven Email Agent")
    st.caption(
        "Describe your goal, and the LLM will invoke the email tool when enough details are provided."
    )
    st.info(
        "Include recipient email, subject, and message details in your goal for best results."
    )

    email_goal = st.text_area(
        "Email goal",
        height=140,
        placeholder=(
            "Example: Send a polite interview thank-you email to hr@company.com with subject "
            "'Thank you for the interview' and body thanking them for their time."
        ),
        key="email_goal_input",
    )

    if st.button("Run Goal Email Agent", use_container_width=True):
        if not email_goal.strip():
            st.warning("Please enter an email goal first.")
            return

        with st.spinner("Running goal-driven email agent..."):
            try:
                agent_result = run_goal_email_agent(email_goal)
                if not agent_result.get("ok"):
                    st.error(agent_result.get("error", "Agent failed."))
                    st.json(agent_result)
                    return

                final_response = (agent_result.get("final_response") or "").strip()
                if final_response:
                    st.success(final_response)
                else:
                    st.success("Agent completed.")

                st.subheader("Agent Execution Details")
                st.json(agent_result)
            except (GoalEmailAgentError, ValueError) as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Could not run goal-driven email agent: {exc}")


def main() -> None:
    """Configure and run the Streamlit app."""
    st.set_page_config(
        page_title="AI Resume Optimizer",
        page_icon=":memo:",
        layout="centered",
    )
    apply_page_style()
    render_sidebar()
    render_main_content()


if __name__ == "__main__":
    main()