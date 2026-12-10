package ma.emsi.belkhaouad.tp4;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.DocumentSplitter;
import dev.langchain4j.data.document.loader.ClassPathDocumentLoader;
import dev.langchain4j.data.document.parser.apache.tika.ApacheTikaDocumentParser;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.memory.chat.MessageWindowChatMemory;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.output.Response;
import dev.langchain4j.rag.content.Content;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.EmbeddingStoreContentRetriever;
import dev.langchain4j.rag.query.Query;
import dev.langchain4j.service.AiServices;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;

import java.util.List;
import java.util.Scanner;


public class RagNaif {

    private static final boolean LOGGING = false;

    private static final boolean DEBUG_SEGMENTS = false;

    private static final String NOM_DOCUMENT = "rag.pdf";

    public static void main(String[] args) {
        ChatModel model = LlmConfig.modele(LlmConfig.MODELE, 0.3, LOGGING);


        Document document = ClassPathDocumentLoader.loadDocument(NOM_DOCUMENT, new ApacheTikaDocumentParser());

        DocumentSplitter splitter = DocumentSplitters.recursive(LlmConfig.TAILLE_SEGMENT, LlmConfig.CHEVAUCHEMENT);
        List<TextSegment> segments = splitter.split(document);

        EmbeddingModel embeddingModel = LlmConfig.modeleEmbedding();

        Response<List<Embedding>> reponseEmbeddings = embeddingModel.embedAll(segments);
        List<Embedding> embeddings = reponseEmbeddings.content();

        EmbeddingStore<TextSegment> embeddingStore = new InMemoryEmbeddingStore<>();
        embeddingStore.addAll(embeddings, segments);

        if (DEBUG_SEGMENTS) {
            System.out.println("----- Segments enregistres (" + segments.size() + ") -----");
            for (TextSegment segment : segments) {
                System.out.println("> " + segment.text().replace('\n', ' '));
            }
            System.out.println("------------------------------------------");
        }


        ContentRetriever contentRetriever = EmbeddingStoreContentRetriever.builder()
                .embeddingStore(embeddingStore)
                .embeddingModel(embeddingModel)
                .maxResults(2)
                .minScore(0.5)
                .build();

        MessageWindowChatMemory chatMemory = MessageWindowChatMemory.withMaxMessages(10);

        Assistant assistant = AiServices.builder(Assistant.class)
                .chatModel(model)
                .chatMemory(chatMemory)
                .contentRetriever(contentRetriever)
                .build();

        String question = "Quelle est la signification de 'RAG' ; à quoi ça sert ?";
        System.out.println("Question : " + question);
        System.out.println("Réponse  : " + assistant.chat(question));

        if (DEBUG_SEGMENTS) {
            List<Content> contenus = contentRetriever.retrieve(Query.from(question));
            System.out.println("----- Segments retrouves pour la question -----");
            for (Content contenu : contenus) {
                System.out.println("> " + contenu.textSegment().text().replace('\n', ' '));
            }
            System.out.println("-----------------------------------------------");
        }


        conversationAvec(assistant);
    }

    static void conversationAvec(Assistant assistant) {
        try (Scanner scanner = new Scanner(System.in)) {
            while (true) {
                System.out.println("==================================================");
                System.out.println("Posez votre question (ou tapez 'fin') : ");
                String question = scanner.nextLine();
                if (question.isBlank()) {
                    continue;
                }
                if ("fin".equalsIgnoreCase(question)) {
                    break;
                }
                System.out.println("Assistant : " + assistant.chat(question));
            }
        }
    }
}
