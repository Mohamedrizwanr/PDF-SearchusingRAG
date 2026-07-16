from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

from config import GOOGLE_API_KEY


class RAGChatbot:

    def __init__(self):

        print("Loading embedding model...")

        self.embedding_model = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        print("Loading FAISS index...")

        self.vector_store = FAISS.load_local(
            "faiss_index",
            self.embedding_model,
            allow_dangerous_deserialization=True
        )

        print("Connecting to Gemini...")

        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=GOOGLE_API_KEY,
            temperature=0.3
        )

        print("RAG Chatbot Ready!\n")

    def ask(self, question):

        retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}
        )

        docs = retriever.invoke(question)

        if not docs:
            return "No relevant information found in the PDF."

        print("=" * 80)
        print("Retrieved Chunks")
        print("=" * 80)

        context = ""

        for i, doc in enumerate(docs, start=1):

            source = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page", "Unknown")

            print(f"\nChunk {i}")
            print(f"Source : {source}")
            print(f"Page   : {page}")
            print("-" * 60)
            print(doc.page_content[:500])
            print()

            context += f"""
Source: {source}
Page: {page}

{doc.page_content}

---------------------------------------------------------
"""

        prompt = f"""
You are a helpful AI assistant that answers questions using the retrieved PDF content.

Instructions:

- Use ONLY the provided context.
- If the answer is present, explain it clearly.
- If the answer is partially available, answer using the available information.
- Do NOT say "I couldn't find..." unless the context contains absolutely nothing related to the question.
- Answer in a clear and detailed way.

Context:
{context}

Question:
{question}

Answer:
"""

        response = self.llm.invoke(prompt)

        return response.content.strip()

        