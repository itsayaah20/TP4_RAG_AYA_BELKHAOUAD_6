package ma.emsi.belkhaouad.tp4;

import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.memory.chat.MessageWindowChatMemory;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.input.Prompt;
import dev.langchain4j.model.input.PromptTemplate;
import dev.langchain4j.rag.DefaultRetrievalAugmentor;
import dev.langchain4j.rag.RetrievalAugmentor;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.EmbeddingStoreContentRetriever;
import dev.langchain4j.rag.query.Query;
import dev.langchain4j.rag.query.router.QueryRouter;
import dev.langchain4j.service.AiServices;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;

import java.util.Collection;
import java.util.List;
import java.util.Map;

public class TestPasDeRag {

    private static final boolean LOGGING = true;

    private static final String NOM_DOCUMENT = "rag.pdf";

    public static void main(String[] args) {
        ChatModel model = LlmConfig.modele(LlmConfig.MODELE, 0.3, LOGGING);
        EmbeddingModel embeddingModel = LlmConfig.modeleEmbedding();

        EmbeddingStore<TextSegment> embeddingStore = new InMemoryEmbeddingStore<>();
        LlmConfig.chargerEtIngerer(NOM_DOCUMENT, embeddingModel, embeddingStore);

        ContentRetriever contentRetriever = EmbeddingStoreContentRetriever.builder()
                .embeddingStore(embeddingStore)
                .embeddingModel(embeddingModel)
                .maxResults(2)
                .minScore(0.5)
                .build();

        QueryRouter queryRouter = new RagOuPasRouter(model, contentRetriever);

        RetrievalAugmentor augmentor = DefaultRetrievalAugmentor.builder()
                .queryRouter(queryRouter)
                .build();

        Assistant assistant = AiServices.builder(Assistant.class)
                .chatModel(model)
                .chatMemory(MessageWindowChatMemory.withMaxMessages(10))
                .retrievalAugmentor(augmentor)
                .build();

        System.out.println("Tapez 'Bonjour' (pas de RAG) puis une question sur l'IA (avec RAG). 'fin' pour arreter.");
        RagNaif.conversationAvec(assistant);
    }


    static class RagOuPasRouter implements QueryRouter {

        private static final PromptTemplate TEMPLATE = PromptTemplate.from(
                "Est-ce que la requête '{{requete}}' porte sur l'IA ? " +
                        "Réponds seulement par 'oui', 'non' ou 'peut-être'.");

        private final ChatModel model;
        private final ContentRetriever contentRetriever;

        RagOuPasRouter(ChatModel model, ContentRetriever contentRetriever) {
            this.model = model;
            this.contentRetriever = contentRetriever;
        }

        @Override
        public Collection<ContentRetriever> route(Query query) {
            Prompt prompt = TEMPLATE.apply(Map.of("requete", query.text()));
            String reponse = model.chat(prompt.text()).trim().toLowerCase();
            System.out.println("[Routeur] La requête porte-t-elle sur l'IA ? -> " + reponse);

            if (reponse.startsWith("non")) {
                return List.of();
            }
            return List.of(contentRetriever);
        }
    }
}
