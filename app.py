import streamlit as st
from rag.config import TOP_K
from rag.corpus import QUESTION
from rag.store import retrieve
from rag.llm import generate

st.set_page_config(page_title='Document RAG Lab', page_icon='📚', layout='wide')
st.title('Document RAG Lab')
st.caption('Local ChromaDB • BGE embeddings • Groq LLM API')
st.sidebar.markdown('### Pipeline\nDocuments → chunks → embeddings → ChromaDB → retrieval → API')
mode = st.sidebar.radio('Mode', ['RAG answer', 'Retrieval only (no API key)', 'Plain LLM', 'Compare both'])
top_k = st.sidebar.slider('Retrieved chunks', 1, 8, TOP_K)
st.sidebar.caption('Prepare and ingest documents in the terminal first. Keep v.env private.')
question = st.text_area('Ask a question about your documents', value=QUESTION, height=100)
if st.button('Run query', type='primary'):
    if not question.strip():
        st.warning('Enter a question.')
    else:
        try:
            with st.spinner('Processing query...'):
                hits = retrieve(question, top_k) if mode != 'Plain LLM' else []
                if hits:
                    st.subheader('Retrieved evidence')
                    for h in hits:
                        with st.expander(f"[{h['id']}] {h['source']} · chunk {h['chunk']} · distance {h['distance']:.3f}"):
                            st.text(h['text'])
                if mode == 'RAG answer':
                    st.subheader('Grounded answer')
                    st.markdown(generate(question, hits))
                elif mode == 'Plain LLM':
                    st.subheader('Answer without retrieval')
                    st.markdown(generate(question))
                elif mode == 'Compare both':
                    plain = generate(question)
                    rag = generate(question, hits)
                    left, right = st.columns(2)
                    with left:
                        st.subheader('Without RAG')
                        st.markdown(plain)
                    with right:
                        st.subheader('With RAG')
                        st.markdown(rag)
        except Exception as exc:
            st.error(str(exc))
