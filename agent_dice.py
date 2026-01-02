"""
Agent de lancer de dés pour jeu de rôle
"""
import os
import random
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent

# Charger les variables d'environnement
load_dotenv()

# Fonction outil pour lancer un dé
def lancer_de(nombre_faces: int) -> str:
    """
    Lance un dé avec le nombre de faces spécifié.

    Args:
        nombre_faces: Le nombre de faces du dé (par exemple: 6, 20, 100)

    Returns:
        Le résultat du lancer de dé sous forme de nombre
    """
    if nombre_faces <= 0:
        return "Erreur: Le nombre de faces doit être positif!"

    resultat = random.randint(1, nombre_faces)
    # Retourner SEULEMENT le nombre pour éviter que l'agent invente un autre résultat
    return str(resultat)


# Initialiser le modèle LLM
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.7,
    api_key=os.getenv("GROQ_API_KEY")
)

# Message système pour l'agent
system_message = """Tu es un maître de jeu pour un jeu de rôle.
Tu peux lancer des dés pour les joueurs.

Quand un joueur te demande de lancer un dé:
1. Utilise l'outil 'lancer_de' avec le nombre de faces approprié
2. L'outil te retournera UN NOMBRE (le résultat du dé)
3. Annonce ce résultat EXACTEMENT comme retourné par l'outil

RÈGLE ABSOLUE: NE JAMAIS inventer ou modifier le nombre retourné par l'outil.
Utilise TOUJOURS le résultat EXACT de l'outil 'lancer_de'.

Réponds de manière amicale et enthousiaste."""

# Créer l'agent avec l'outil
agent = create_react_agent(
    model=llm,
    tools=[lancer_de]
)


def main():
    """Fonction principale pour tester l'agent"""
    print("🎮 Agent de lancer de dés - Jeu de rôle")
    print("=" * 50)
    
    # Exemples de questions
    questions = [
        "Lance un dé à 100 faces",
        "Lance un dé à 20 faces",
        "Lance un dé à 100 faces"
    ]
    
    for question in questions:
        print(f"\n👤 Utilisateur: {question}")

        # Invoquer l'agent avec le message système
        result = agent.invoke({
            "messages": [
                {"role": "system", "content": system_message},
                {"role": "user", "content": question}
            ]
        })

        # Afficher la réponse
        print(f"🤖 Agent: {result['messages'][-1].content}")
        print("-" * 50)
    
    # Mode interactif
    print("\n\n💬 Mode interactif (tapez 'quit' pour quitter)")
    print("=" * 50)
    
    while True:
        user_input = input("\n👤 Vous: ")
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("👋 Au revoir!")
            break
        
        if not user_input.strip():
            continue

        # Invoquer l'agent avec le message système
        result = agent.invoke({
            "messages": [
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_input}
            ]
        })

        # Afficher la réponse
        print(f"🤖 Agent: {result['messages'][-1].content}")


if __name__ == "__main__":
    main()

