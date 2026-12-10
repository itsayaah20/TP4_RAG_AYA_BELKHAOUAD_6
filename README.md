# TP 4 - RAG — Tests LangChain4j (Aya Belkhaouad, EMSI Rabat)

Projet Java **console** (pas Jakarta EE) qui illustre, étape par étape, les composants du RAG
avec LangChain4j et l'API **Gemini**. Le modèle d'embedding est **bge-small-en-v1.5** (local,
aucun appel API pour les embeddings).

## Pré-requis

1. **JDK 25**.
2. Variable d'environnement `GEMINI_KEY` = votre clé API Gemini
   (redémarrer IntelliJ après l'avoir créée).
3. Pour le **Test 5** uniquement : variable d'environnement `TAVILY_KEY`
   = clé gratuite obtenue sur https://tavily.com/ (Pricing → Get Started, plan gratuit).
4. Déposer les documents dans `src/main/resources` (voir
   [`LISEZMOI-documents.txt`](src/main/resources/LISEZMOI-documents.txt)) :
   - `rag.pdf` : le support de cours sur le RAG ;
   - `document-non-ia.pdf` : un PDF quelconque **ne portant pas** sur l'IA (pour le routage).

## Les classes

| Classe | Test de l'énoncé | Ce qu'elle montre |
|--------|------------------|-------------------|
| `Assistant` | — | Interface `chat(String)` partagée par tous les tests. |
| `LlmConfig` | — | Clés API, modèle Gemini, modèle d'embedding, ingestion factorisée (phase 1). |
| `RagNaif` | **Test 1** | RAG naïf avec toutes les étapes explicites (phases 1 et 2). |
| `TestTransformationQuestion` | **Test 2** | `CompressingQueryTransformer` pour reformuler une question de suivi. |
| `TestRoutage` | **Test 3** | `LanguageModelQueryRouter` entre 2 sources (2 EmbeddingStores). |
| `TestPasDeRag` | **Test 4** | `QueryRouter` personnalisé : le LLM décide « RAG ou pas ». |
| `TestAvecWeb` | **Test 5** | Recherche Web Tavily + `DefaultQueryRouter` (+ correction bonus). |

## Lancer

Chaque classe a une méthode `main`. Lancez-les une par une dans IntelliJ.
Les tests acceptent plusieurs questions à la suite (tapez `fin` pour arrêter).

### Options utiles (constantes en haut des classes)
- `LOGGING` : active le logging LangChain4j (voir `logback.xml`, niveau `DEBUG`).
  Indispensable pour copier, dans l'email de rendu, le prompt du routeur (Test 3),
  la reformulation du `CompressingQueryTransformer` (Test 2) et les extraits ajoutés (Test 5).
- `TestTransformationQuestion.AVEC_TRANSFORMER` : `false` pour voir la réponse **sans** transformation.
- `TestAvecWeb.BONUS` : `false` = `DefaultQueryRouter` (code initial) ; `true` = `LanguageModelQueryRouter` (correction bonus).

## Git / GitHub

`git init`, premier commit, puis commit + push après chaque test (comme demandé dans l'énoncé).
