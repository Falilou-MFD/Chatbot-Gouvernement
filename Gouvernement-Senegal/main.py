import os
from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai.chat_models import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("GOOGLE_API_KEY")
PDF_FOLDER = "Donnees/"
EMBEDDING_MODEL_NAME = "models/text-embedding-004"
LLM_MODEL_NAME = "gemini-2.5-flash" 

vector_store = None
chat_model = None


class QuestionRequest(BaseModel):
    query: str

class AnswerResponse(BaseModel):
    answer: str
    sources: List[str] # Pour afficher d'où vient l'info

# --- FONCTIONS UTILITAIRES ---
def load_and_process_documents():
    """Charge les PDF, les découpe et crée le vector store."""
    if not os.path.exists(PDF_FOLDER):
        os.makedirs(PDF_FOLDER)
        print(f"Dossier '{PDF_FOLDER}' créé. Veuillez y ajouter des PDFs.")
        return None

    documents = []
    files = [f for f in os.listdir(PDF_FOLDER) if f.endswith(".pdf")]
    
    if not files:
        print("Aucun fichier PDF trouvé.")
        return None

    print(f"Chargement de {len(files)} fichiers PDF...")
    for file in files:
        path = os.path.join(PDF_FOLDER, file)
        try:
            loader = PyMuPDFLoader(path)
            documents.extend(loader.load())
        except Exception as e:
            print(f"Erreur lors du chargement de {file}: {e}")

    if not documents:
        return None

    # Découpage
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents(documents)
    print(f"Documents découpés en {len(chunks)} morceaux.")

    # Vectorisation
    if not API_KEY:
        raise ValueError("La clé API Google n'est pas définie.")
        
    embedding_model = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL_NAME, 
        google_api_key=API_KEY
    )
    
    # Création du store FAISS
    v_store = FAISS.from_documents(chunks, embedding_model)
    print("Base vectorielle créée avec succès.")
    return v_store

# --- LIFESPAN (Démarrage/Arrêt) ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Code exécuté au démarrage
    global vector_store, chat_model
    
    print("--- Démarrage de l'API RAG ---")
    try:
        vector_store = load_and_process_documents()
        chat_model = ChatGoogleGenerativeAI(
            model=LLM_MODEL_NAME, 
            google_api_key=API_KEY
        )
    except Exception as e:
        print(f"Erreur critique au démarrage : {e}")
    
    yield # L'application tourne ici
    
    # Code exécuté à l'arrêt (nettoyage si nécessaire)
    print("--- Arrêt de l'API ---")

# --- APPLICATION FASTAPI ---
app = FastAPI(title="RAG Gouvernement-Sénégal", lifespan=lifespan)

@app.get("/")
def read_root():
    return {"status": "L'API est en ligne", "model": LLM_MODEL_NAME}

@app.post("/chat", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):
    global vector_store, chat_model

    if not vector_store:
        raise HTTPException(status_code=503, detail="La base de documents est vide ou non initialisée.")
    
    if not API_KEY:
        raise HTTPException(status_code=500, detail="Clé API manquante.")

    # 1. Recherche de similarité
    try:
        retrieved_docs = vector_store.similarity_search(request.query, k=3)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors de la recherche vectorielle: {str(e)}")

    if not retrieved_docs:
        return AnswerResponse(answer="Je n'ai trouvé aucune information pertinente dans les documents.", sources=[])

    # 2. Construction du contexte
    context_text = "\n\n".join([doc.page_content for doc in retrieved_docs])
    
    # 3. Création du prompt
    prompt_content = f"""Document : {context_text}
    
    Question : {request.query}
    
    Réponse détaillée :"""

    messages = [
        SystemMessage(content="Tu es un assistant qui répond aux questions de manière détaillée en utilisant le contexte et les documents fournis. Si tu ne connais pas la réponse, dis-le honnêtement."),
        HumanMessage(content=prompt_content)
    ]

    # 4. Génération
    try:
        response = chat_model.invoke(messages)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors de la génération avec Gemini: {str(e)}")

    # 5. Récupération des sources (noms des fichiers)
    sources = list(set([doc.metadata.get("source", "Inconnu") for doc in retrieved_docs]))

    return AnswerResponse(
        answer=response.content,
        # sources=sources
    )

# Pour lancer : uvicorn main:app --reload