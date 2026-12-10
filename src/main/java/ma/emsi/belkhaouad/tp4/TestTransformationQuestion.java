package ma.emsi.belkhaouad.tp4;

import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.memory.chat.MessageWindowChatMemory;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.rag.DefaultRetrievalAugmentor;
import dev.langchain4j.rag.RetrievalAugmentor;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.EmbeddingStoreContentRetriever;
import dev.langchain4j.rag.query.transformer.CompressingQueryTransformer;
import dev.langchain4j.service.AiServices;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;


public class TestTransformationQuestion {

    private static final boolean LOGGING = true;

    private static final boolean AVEC_TRANSFORMER = true;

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

        AiServices<Assistant> builder = AiServices.builder(Assistant.class)
                .chatModel(model)
                .chatMemory(MessageWindowChatMemory.withMaxMessages(10));

        if (AVEC_TRANSFORMER) {
            RetrievalAugmentor augmentor = DefaultRetrievalAugmentor.builder()
                    .queryTransformer(new CompressingQueryTransformer(model))
                    .contentRetriever(contentRetriever)
                    .build();
            builder.retrievalAugmentor(augmentor);
        } else {
            builder.contentRetriever(contentRetriever);
        }

        Assistant assistant = builder.build();

        String q1 = "Qu'est-ce que le fine-tuning ?";
        System.out.println("Q1 : " + q1);
        System.out.println("R1 : " + assistant.chat(q1));

        String q2 = "Dans le support de cours fourni, à quoi c'est comparé ?";
        System.out.println("Q2 : " + q2);
        System.out.println("R2 : " + assistant.chat(q2));

        RagNaif.conversationAvec(assistant);
    }
}
