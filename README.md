# 🤖 LangChain RAG & Agent Tutorial

Tutoriel pratique pour apprendre à créer un **Agent IA** et un **système RAG** (Retrieval-Augmented Generation) avec LangChain et Groq.

## 📋 Contenu du projet

| Fichier | Description |
|---------|-------------|
| `agent_dice.py` | Agent IA pour lancer des dés (jeu de rôle) |
| `rag_system.py` | Système RAG pour interroger un document |
| `document_ia.txt` | Document sur l'Intelligence Artificielle |

## 🚀 Installation

### 1. Cloner le projet
```bash
git clone https://github.com/votre-username/tuto_langchain_rag.git
cd tuto_langchain_rag
```

### 2. Installer les dépendances
```bash
pip install -r requirements.txt
```

### 3. Configurer la clé API Groq
1. Créer un compte gratuit sur [console.groq.com](https://console.groq.com)
2. Générer une clé API
3. Copier `.env.example` vers `.env` :
```bash
cp .env.example .env
```
4. Ajouter votre clé dans le fichier `.env`

## 🎲 Agent Dice (Lanceur de dés)

Un agent IA qui simule un maître de jeu capable de lancer des dés.

```bash
python agent_dice.py
```

**Fonctionnalités :**
- Lance des dés de n'importe quel nombre de faces (d6, d20, d100...)
- Répond de manière amicale et enthousiaste
- Mode automatique + mode interactif

## 📚 Système RAG

Un système qui permet de poser des questions sur un document et obtenir des réponses basées sur son contenu.

```bash
python rag_system.py
```

**Architecture RAG :**
```
Document → Loader → Splitter → Embeddings → VectorStore → Retriever → LLM → Réponse
```

**Composants utilisés :**
- **TextLoader** : Charge le document texte
- **RecursiveCharacterTextSplitter** : Découpe en chunks (500 caractères)
- **HuggingFaceEmbeddings** : Convertit le texte en vecteurs
- **FAISS** : Base de données vectorielle pour la recherche
- **ChatGroq** : LLM Llama 3.3 70B pour générer les réponses

## 🛠️ Technologies

- [LangChain](https://langchain.com/) - Framework pour applications LLM
- [LangGraph](https://langchain-ai.github.io/langgraph/) - Orchestration d'agents
- [Groq](https://groq.com/) - API LLM ultra-rapide (gratuit)
- [FAISS](https://github.com/facebookresearch/faiss) - Recherche vectorielle
- [HuggingFace](https://huggingface.co/) - Modèles d'embeddings

## 📝 Exemples d'utilisation

### Agent Dice
```
❓ Lance un dé à 20 faces
🎲 Résultat : 14
```

### RAG System
```
❓ Qu'est-ce que le deep learning ?
💡 Le deep learning est une sous-catégorie du machine learning 
   qui utilise des réseaux de neurones artificiels avec plusieurs couches.
```

## 📄 Licence

MIT License - Libre d'utilisation pour l'apprentissage

---
*Créé dans le cadre d'un exercice Simplon* 🎓

