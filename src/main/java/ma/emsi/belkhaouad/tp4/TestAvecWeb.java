package ma.emsi.belkhaouad.tp4;

import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.memory.chat.MessageWindowChatMemory;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.rag.DefaultRetrievalAugmentor;
import dev.langchain4j.rag.RetrievalAugmentor;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.EmbeddingStoreContentRetriever;
import dev.langchain4j.rag.content.retriever.WebSearchContentRetriever;
import dev.langchain4j.rag.query.router.DefaultQueryRouter;
import dev.langchain4j.rag.query.router.LanguageModelQueryRouter;
import dev.langchain4j.rag.query.router.QueryRouter;
import dev.langchain4j.service.AiServices;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;
import dev.langchain4j.web.search.WebSearchEngine;
import dev.langchain4j.web.search.tavily.TavilyWebSearchEngine;

import java.util.LinkedHashMap;
import java.util.Map;


public class TestAvecWeb {

    private static final boolean LOGGING = true;

    private static final boolean BONUS = true;

    private static final String NOM_DOCUMENT = "rag.pdf";

    public static void main(String[] args) {
        ChatModel model = LlmConfig.modele(LlmConfig.MODELE, 0.3, LOGGING);
        EmbeddingModel embeddingModel = LlmConfig.modeleEmbedding();

        EmbeddingStore<TextSegment> embeddingStore = new InMemoryEmbeddingStore<>();
        LlmConfig.chargerEtIngerer(NOM_DOCUMENT, embeddingModel, embeddingStore);

        ContentRetriever retrieverPdf = EmbeddingStoreContentRetriever.builder()
                .embeddingStore(embeddingStore)
                .embeddingModel(embeddingModel)
                .maxResults(2)
                .minScore(0.5)
                .build();

        WebSearchEngine webSearchEngine = TavilyWebSearchEngine.builder()
                .apiKey(LlmConfig.cleTavily())
                .build();
        ContentRetriever retrieverWeb = WebSearchContentRetriever.builder()
                .webSearchEngine(webSearchEngine)
                .maxResults(3)
                .build();

        QueryRouter queryRouter;
        if (!BONUS) {
            queryRouter = new DefaultQueryRouter(retrieverPdf, retrieverWeb);
        } else {
            Map<ContentRetriever, String> descriptions = new LinkedHashMap<>();
            descriptions.put(retrieverPdf,
                    "Support de cours sur l'intelligence artificielle : RAG, fine-tuning, embeddings, LLM.");
            descriptions.put(retrieverWeb,
                    "Recherche sur le Web : informations generales, actualites et evenements recents.");
            queryRouter = new LanguageModelQueryRouter(model, descriptions);
        }

        RetrievalAugmentor augmentor = DefaultRetrievalAugmentor.builder()
                .queryRouter(queryRouter)
                .build();

        Assistant assistant = AiServices.builder(Assistant.class)
                .chatModel(model)
                .chatMemory(MessageWindowChatMemory.withMaxMessages(10))
                .retrievalAugmentor(augmentor)
                .build();

        System.out.println("BONUS = " + BONUS + " ('fin' pour arreter)");
        RagNaif.conversationAvec(assistant);
    }
}
