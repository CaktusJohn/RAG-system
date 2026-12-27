"""Streamlit interface for the Kia Rio 4 RAG API."""

import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import streamlit as st


API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Kia Rio 4 — помощник", page_icon="🚘")
st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] {
        background: #000;
    }
    .led-background {
        position: fixed;
        inset: 0;
        pointer-events: none;
        z-index: 0;
    }
    .led-background span {
        position: absolute;
        width: 3px;
        height: 3px;
        border-radius: 50%;
        background: #a7efff;
        box-shadow: 0 0 7px 2px rgba(67, 211, 255, .55);
        animation: led-blink 2.8s ease-in-out infinite;
    }
    .led-background span:nth-child(1) { top: 16%; left: 12%; animation-delay: .2s; }
    .led-background span:nth-child(2) { top: 28%; left: 83%; animation-delay: 1.5s; }
    .led-background span:nth-child(3) { top: 68%; left: 22%; animation-delay: .9s; }
    .led-background span:nth-child(4) { top: 78%; left: 74%; animation-delay: 2s; }
    .led-background span:nth-child(5) { top: 43%; left: 92%; animation-delay: .5s; }
    .led-background span:nth-child(6) { top: 88%; left: 46%; animation-delay: 1.2s; }
    @keyframes led-blink {
        0%, 35%, 100% { opacity: .12; }
        18%, 25% { opacity: 1; }
    }
    [data-testid="stAppViewContainer"] main {
        position: relative;
        z-index: 1;
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stForm"] {
        padding: 1.1rem 1.2rem 1.2rem;
        border: 1px solid rgba(135, 192, 219, .2);
        border-radius: 18px;
        background: rgba(13, 29, 44, .75);
    }
    [data-testid="stTextArea"] textarea {
        border-radius: 12px;
        background: rgba(5, 15, 26, .72);
    }
    [data-testid="stFormSubmitButton"] {
        display: flex;
        width: 100%;
        justify-content: center;
    }
    [data-testid="stFormSubmitButton"] button {
        min-width: 190px;
        margin-inline: auto;
        color: #06121a;
        background: #79e4ff;
        border: 1px solid #a7efff;
        box-shadow: 0 0 10px rgba(67, 211, 255, .45);
        transition: box-shadow .2s ease, background .2s ease, transform .2s ease;
    }
    [data-testid="stFormSubmitButton"] button:hover {
        color: #06121a;
        background: #b6f2ff;
        box-shadow: 0 0 12px #79e4ff, 0 0 28px rgba(67, 211, 255, .85);
        transform: translateY(-1px);
    }
    [data-testid="stExpander"] {
        border: 1px solid rgba(135, 192, 219, .2);
        border-radius: 14px;
        background: rgba(13, 29, 44, .58);
    }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    "<div class='led-background'>" + "<span></span>" * 6 + "</div>",
    unsafe_allow_html=True,
)

st.markdown(
    "<h2 style='text-align: center;'>Kia Rio 4 · Руководство рядом</h2>",
    unsafe_allow_html=True,
)


with st.form("question_form"):
    question = st.text_area("", placeholder="Задайте вопрос — ответ будет основан на руководстве и снабжён источниками.", label_visibility="collapsed")
    submitted = st.form_submit_button("Задать вопрос", type="primary")

if submitted and question.strip():
    request = Request(
        f"{API_URL}/ask",
        data=json.dumps({"question": question.strip()}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with st.spinner("Ищу ответ в руководстве..."):
            with urlopen(request, timeout=180) as response:
                result = json.loads(response.read())
    except HTTPError as error:
        st.error(f"FastAPI вернул ошибку {error.code}: {error.read().decode('utf-8')}")
    except URLError as error:
        st.error(f"Не удалось подключиться к FastAPI: {error.reason}")
    else:
        st.markdown("###  Ответ")
        with st.container(border=True):
            st.write(result["answer"])

        if result["sources"]:
            st.markdown("###  Источники")
            for source in result["sources"]:
                with st.container(border=True):
                    number, details = st.columns([1, 12])
                    number.markdown(f"### `{source['reference']}`")
                    details.markdown(f"**{source['document']}**")
                    details.caption(
                        f"Страница {source['page']}  ·  Раздел: {source['section']}"
                    )

        if result["retrieved_chunks"]:
            with st.expander(
                f" Найденные фрагменты · {len(result['retrieved_chunks'])}"
            ):
                for number, chunk in enumerate(result["retrieved_chunks"], start=1):
                    metadata = chunk["metadata"]
                    with st.container(border=True):
                        st.markdown(
                            f"**Фрагмент {number}** · стр. {metadata['page']} · "
                            f"{metadata['section']}"
                        )
                        st.write(chunk["text"])
                        st.caption(metadata["source_document"])
elif submitted:
    st.warning("Введите вопрос.")
