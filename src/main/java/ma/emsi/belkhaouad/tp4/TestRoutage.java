package ma.emsi.belkhaouad.tp4;

import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.memory.chat.MessageWindowChatMemory;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.rag.DefaultRetrievalAugmentor;
import dev.langchain4j.rag.RetrievalAugmentor;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.EmbeddingStoreContentRetriever;
import dev.langchain4j.rag.query.router.LanguageModelQueryRouter;
import dev.langchain4j.rag.query.router.QueryRouter;
import dev.langchain4j.service.AiServices;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;

import java.util.LinkedHashMap;
import java.util.Map;


public class TestRoutage {

    private static final boolean LOGGING = true;

    private static final String DOC_IA = "rag.pdf";
    private static final String DOC_NON_IA = "document-non-ia.pdf";

    public static void main(String[] args) {
        ChatModel model = LlmConfig.modele(LlmConfig.MODELE, 0.3, LOGGING);
        EmbeddingModel embeddingModel = LlmConfig.modeleEmbedding();

        EmbeddingStore<TextSegment> storeIa = new InMemoryEmbeddingStore<>();
        LlmConfig.chargerEtIngerer(DOC_IA, embeddingModel, storeIa);

        EmbeddingStore<TextSegment> storeNonIa = new InMemoryEmbeddingStore<>();
        LlmConfig.chargerEtIngerer(DOC_NON_IA, embeddingModel, storeNonIa);

        ContentRetriever retrieverIa = EmbeddingStoreContentRetriever.builder()
                .embeddingStore(storeIa)
                .embeddingModel(embeddingModel)
                .maxResults(2)
                .minScore(0.5)
                .build();

        ContentRetriever retrieverNonIa = EmbeddingStoreContentRetriever.builder()
                .embeddingStore(storeNonIa)
                .embeddingModel(embeddingModel)
                .maxResults(2)
                .minScore(0.5)
                .build();

        Map<ContentRetriever, String> descriptions = new LinkedHashMap<>();
        descriptions.put(retrieverIa,
                "Support de cours sur l'intelligence artificielle : RAG, fine-tuning, embeddings, LLM.");
        descriptions.put(retrieverNonIa,
                "Document qui ne porte pas sur l'intelligence artificielle (sujet different).");

        QueryRouter queryRouter = new LanguageModelQueryRouter(model, descriptions);

        RetrievalAugmentor augmentor = DefaultRetrievalAugmentor.builder()
                .queryRouter(queryRouter)
                .build();

        Assistant assistant = AiServices.builder(Assistant.class)
                .chatModel(model)
                .chatMemory(MessageWindowChatMemory.withMaxMessages(10))
                .retrievalAugmentor(augmentor)
                .build();

        String question = "Qu'est-ce que le RAG et à quoi sert-il ?";
        System.out.println("Question : " + question);
        System.out.println("Réponse  : " + assistant.chat(question));

        RagNaif.conversationAvec(assistant);
    }
}
