import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai.chat_models import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

# Installation des dépendances (commenté pour un usage en script)
# pip install -r requirements.txt

# --- CHARGEMENT DES DOCUMENTS ---
PDF_FOLDER = "Donnees/"
documents = []

for file in os.listdir(PDF_FOLDER):
    if file.endswith(".pdf"):
        loader = PyMuPDFLoader(os.path.join(PDF_FOLDER, file))
        documents.extend(loader.load())

# --- PRÉTRAITEMENT ---
# Decouper le texte en petits morceaux
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = text_splitter.split_documents(documents)

# Convertir les chunks en vecteurs
embedding_model_name = "models/text-embedding-004"
API_KEY = os.getenv("GOOGLE_API_KEY")

embedding_model = GoogleGenerativeAIEmbeddings(model=embedding_model_name, google_api_key=API_KEY)
vector_store = FAISS.from_documents(chunks, embedding_model)

# --- RECHERCHE DE SIMILARITÉ (RETRIEVER) ---
query = "Qui est le president du senegal ?" # Une question sur le document
retrieved_docs = vector_store.similarity_search(query, k=3)

# Afficher les documents récupérés
for doc in retrieved_docs:
    print(doc.page_content)
    print("------------------------")

# --- GÉNÉRATION DE RÉPONSE (GENERATOR) ---
# Charger le modèle de génération
llm_model = "gemini-2.5-flash"
chat_model = ChatGoogleGenerativeAI(model=llm_model, api_key=API_KEY ,temperature=0)


context = "\n\n".join([doc.page_content for doc in retrieved_docs])
prompt = f"Document : {context}\n\nQuestion : {query}\nRéponse detaillée :"

messages = [
    SystemMessage(content="Tu es un assistant qui répond aux questions de maniere detaillée en utilisant le contexte et les documents fournis." \
    " Si tu ne connais pas la réponse, dis-le honnêtement. Il faut aussi toujours dire que l'IA peut faire des erreurs."),
    HumanMessage(content=prompt)
]

# Générer et afficher la réponse
response = chat_model.invoke(messages)
print(response.content)