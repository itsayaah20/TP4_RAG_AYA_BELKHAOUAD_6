package ma.emsi.belkhaouad.tp4;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.DocumentSplitter;
import dev.langchain4j.data.document.loader.ClassPathDocumentLoader;
import dev.langchain4j.data.document.parser.apache.tika.ApacheTikaDocumentParser;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.bgesmallenv15.BgeSmallEnV15EmbeddingModel;
import dev.langchain4j.model.google.genai.GoogleGenAiChatModel;
import dev.langchain4j.model.output.Response;
import dev.langchain4j.store.embedding.EmbeddingStore;

import java.util.List;


public class LlmConfig {

    public static final String MODELE = "gemini-3.5-flash";
    public static final String MODELE_LITE = "gemini-3.5-flash-lite";

    public static final int TAILLE_SEGMENT = 300;
    public static final int CHEVAUCHEMENT = 30;


    public static String cle() {
        String cle = System.getenv("GEMINI_KEY");
        if (cle == null || cle.isBlank()) {
            throw new IllegalStateException("La variable d'environnement GEMINI_KEY n'est pas définie.");
        }
        return cle;
    }

    public static String cleTavily() {
        String cle = System.getenv("TAVILY_KEY");
        if (cle == null || cle.isBlank()) {
            throw new IllegalStateException("La variable d'environnement TAVILY_KEY n'est pas définie.");
        }
        return cle;
    }


    public static ChatModel modele(String nomModele, double temperature, boolean logging) {
        return GoogleGenAiChatModel.builder()
                .apiKey(cle())
                .modelName(nomModele)
                .temperature(temperature)
                .logRequests(logging)
                .logResponses(logging)
                .build();
    }

    public static EmbeddingModel modeleEmbedding() {
        return new BgeSmallEnV15EmbeddingModel();
    }


    public static void chargerEtIngerer(String nomRessource,
                                        EmbeddingModel embeddingModel,
                                        EmbeddingStore<TextSegment> embeddingStore) {
        Document document = ClassPathDocumentLoader.loadDocument(nomRessource, new ApacheTikaDocumentParser());

        DocumentSplitter splitter = DocumentSplitters.recursive(TAILLE_SEGMENT, CHEVAUCHEMENT);
        List<TextSegment> segments = splitter.split(document);

        Response<List<Embedding>> reponse = embeddingModel.embedAll(segments);
        List<Embedding> embeddings = reponse.content();

        embeddingStore.addAll(embeddings, segments);
    }
}
