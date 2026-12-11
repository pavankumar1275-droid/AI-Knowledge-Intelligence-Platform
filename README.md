\# 🧠 AI-Powered Knowledge Intelligence Platform 2.0



An intelligent document analysis and knowledge retrieval platform powered by Generative AI, Retrieval-Augmented Generation (RAG), semantic search, and citation verification.



\## 🚀 Overview



The AI-Powered Knowledge Intelligence Platform allows users to upload PDF documents, ask questions, retrieve relevant information, and generate AI-powered answers supported by document references.



It combines document processing, vector search, and intelligent answer generation in one professional dashboard.



\## ✨ Key Features



\- PDF document upload and processing

\- Text extraction and intelligent chunking

\- Semantic embeddings using Sentence Transformers

\- FAISS vector database for similarity search

\- Retrieval-Augmented Generation (RAG)

\- Gemini-powered AI answers

\- Document-based and AI knowledge answer modes

\- Source citations and page references

\- RAG 2.5 citation verification

\- Authentication and user-specific document management

\- Conversation history

\- Analytics dashboard

\- Streamlit user interface

\- FastAPI backend



\## 🛠️ Technology Stack



| Category | Technology |

|---|---|

| Programming Language | Python |

| Backend | FastAPI |

| Frontend | Streamlit |

| Generative AI | Google Gemini |

| Embeddings | Sentence Transformers |

| Vector Database | FAISS |

| PDF Processing | PyPDF |

| Data Analysis | Pandas |

| Visualization | Plotly |

| Testing | Pytest |



\## 🏗️ Architecture



1\. User uploads PDF documents.

2\. The document processor extracts and splits text into chunks.

3\. Sentence Transformers generate numerical embeddings.

4\. FAISS stores and retrieves relevant document chunks.

5\. The RAG engine retrieves relevant context.

6\. Gemini generates answers using retrieved information.

7\. Citation verification evaluates the answer against available evidence.

8\. The dashboard displays answers, evidence, and source references.



\## ⚙️ Installation



\### 1. Clone the repository



```bash

git clone YOUR\_GITHUB\_REPOSITORY\_URL

cd AI-KNOWLEDGE-INTELLIGENCE-PLATFORM

```



\### 2. Create a virtual environment



```bash

python -m venv .venv

```



\### 3. Activate the environment



Windows:



```powershell

.venv\\Scripts\\activate

```



\### 4. Install dependencies



```bash

pip install -r requirements.txt

```



\### 5. Configure environment variables



Create a `.env` file using `.env.example`.



Add your Gemini API key:



```env

GEMINI\_API\_KEY=your\_gemini\_api\_key\_here

```



Never publish your actual API key.



\## ▶️ Run the Application



\### Start the backend



```bash

uvicorn backend.main:app --reload --port 8002

```



\### Start the frontend in another terminal



```bash

streamlit run frontend/app.py --server.port 8502

```



Open:



http://localhost:8502



API documentation:



http://127.0.0.1:8002/docs



\## 🧪 Run Tests



```bash

python -m pytest -v

```



\## 🎯 Project Objective



To simplify knowledge discovery from large document collections by combining semantic retrieval, Generative AI, and evidence-based answer verification.



\## 🔮 Future Improvements



\- Advanced claim and contradiction detection

\- Improved evidence-grounded verification

\- Multi-document reasoning

\- Production cloud deployment

\- Enhanced security and scalability



\## 👨‍💻 Author



Developed as an AI and Machine Learning engineering project.



\*\*Project:\*\* AI-Powered Knowledge Intelligence Platform 2.0

