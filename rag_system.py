"""
Système RAG (Retrieval-Augmented Generation)
Permet de poser des questions sur un document et obtenir des réponses basées sur son contenu
"""
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Charger les variables d'environnement
load_dotenv()

print("🚀 Initialisation du système RAG...")
print("=" * 70)

# ============================================================================
# ÉTAPE 1 : Charger le document
# ============================================================================
print("\n📄 ÉTAPE 1 : Chargement du document...")
loader = TextLoader("document_ia.txt", encoding="utf-8")
documents = loader.load()
print(f"✅ Document chargé : {len(documents)} document(s)")
print(f"   Longueur totale : {len(documents[0].page_content)} caractères")

# ============================================================================
# ÉTAPE 2 : Découper le document en chunks
# ============================================================================
print("\n✂️  ÉTAPE 2 : Découpage en chunks...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,        # Taille de chaque chunk (en caractères)
    chunk_overlap=50,      # Chevauchement entre chunks pour garder le contexte
    length_function=len,
    separators=["\n\n", "\n", " ", ""]  # Priorité de découpage
)
chunks = text_splitter.split_documents(documents)
print(f"✅ Document découpé en {len(chunks)} chunks")
print(f"   Exemple de chunk (premier) :")
print(f"   '{chunks[0].page_content[:150]}...'")

# ============================================================================
# ÉTAPE 3 : Créer les embeddings et le vectorstore
# ============================================================================
print("\n🧠 ÉTAPE 3 : Création des embeddings et du vectorstore...")
print("   (Cela peut prendre quelques secondes au premier lancement...)")

# Utiliser un modèle d'embeddings léger et performant
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)

# Créer le vectorstore FAISS
vectorstore = FAISS.from_documents(chunks, embeddings)
print(f"✅ Vectorstore créé avec {len(chunks)} vecteurs")

# ============================================================================
# ÉTAPE 4 : Créer le retriever
# ============================================================================
print("\n🔍 ÉTAPE 4 : Configuration du retriever...")
retriever = vectorstore.as_retriever(
    search_type="similarity",  # Recherche par similarité
    search_kwargs={"k": 3}     # Récupérer les 3 chunks les plus pertinents
)
print("✅ Retriever configuré (k=3 chunks)")

# ============================================================================
# ÉTAPE 5 : Initialiser le LLM
# ============================================================================
print("\n🤖 ÉTAPE 5 : Initialisation du LLM...")
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.3,  # Température basse pour des réponses plus précises
    api_key=os.getenv("GROQ_API_KEY")
)
print("✅ LLM initialisé (llama-3.3-70b-versatile)")

# ============================================================================
# ÉTAPE 6 : Créer le prompt template
# ============================================================================
print("\n📝 ÉTAPE 6 : Création du prompt template...")
template = """Tu es un assistant qui répond aux questions basées UNIQUEMENT sur le contexte fourni.

CONTEXTE:
{context}

QUESTION: {question}

INSTRUCTIONS:
- Réponds UNIQUEMENT en te basant sur le contexte ci-dessus
- Si la réponse n'est pas dans le contexte, dis "Je ne trouve pas cette information dans le document."
- Sois précis et concis
- Cite des éléments du contexte quand c'est pertinent

RÉPONSE:"""

prompt = ChatPromptTemplate.from_template(template)
print("✅ Prompt template créé")

# ============================================================================
# ÉTAPE 7 : Créer la chaîne RAG
# ============================================================================
print("\n⛓️  ÉTAPE 7 : Assemblage de la chaîne RAG...")

def format_docs(docs):
    """Formatte les documents récupérés en un seul texte"""
    return "\n\n".join(doc.page_content for doc in docs)

# Créer la chaîne RAG
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
print("✅ Chaîne RAG assemblée")

# ============================================================================
# ÉTAPE 8 : Tester le système
# ============================================================================
print("\n" + "=" * 70)
print("🎯 SYSTÈME RAG PRÊT !")
print("=" * 70)

# Questions de test
questions_test = [
    "Qui a inventé le terme 'intelligence artificielle' et quand ?",
    "Quelles sont les applications de l'IA dans la santé ?",
    "Quelle est la différence entre l'IA faible et l'IA forte ?"
]

print("\n🧪 Tests avec des questions prédéfinies :\n")

for i, question in enumerate(questions_test, 1):
    print(f"❓ Question {i}: {question}")
    response = rag_chain.invoke(question)
    print(f"💡 Réponse: {response}")
    print("-" * 70)

# Mode interactif
print("\n💬 Mode interactif (tapez 'quit' pour quitter)")
print("=" * 70)

while True:
    user_question = input("\n❓ Votre question: ")
    
    if user_question.lower() in ['quit', 'exit', 'q']:
        print("👋 Au revoir!")
        break
    
    if not user_question.strip():
        continue
    
    print("\n🔍 Recherche dans le document...")
    response = rag_chain.invoke(user_question)
    print(f"\n💡 Réponse: {response}\n")
    print("-" * 70)

