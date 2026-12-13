package com.codingshuttle.learn_spring_ai.service;

import com.codingshuttle.learn_spring_ai.dto.Joke;
import lombok.RequiredArgsConstructor;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.client.advisor.SimpleLoggerAdvisor;
import org.springframework.ai.chat.prompt.PromptTemplate;
import org.springframework.ai.document.Document;
import org.springframework.ai.embedding.EmbeddingModel;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.stereotype.Service;

import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

@Service
@RequiredArgsConstructor
public class AIService {

    private final ChatClient chatClient;
    private final EmbeddingModel embeddingModel;
    private final VectorStore vectorStore;

    public float[] getEmbedding(String text){
        return embeddingModel.embed(text);
    }

    public static List<Document> springAiDocs() {
        return List.of(

                new Document(
                        """
                        Spring AI provides an abstraction for integrating
                        AI models into Java applications. It supports
                        different AI model providers through a consistent API.
                        """,
                        Map.of(
                                "topic", "Spring AI",
                                "subtopic", "Introduction",
                                "category", "Fundamentals"
                        )
                ),

                new Document(
                        """
                        Embeddings are numerical representations of text.
                        They capture semantic meaning and allow applications
                        to find text with similar meanings using vector similarity.
                        Spring AI provides APIs to generate embeddings
                        through embedding models.
                        """,
                        Map.of(
                                "topic", "Spring AI",
                                "subtopic", "Embeddings",
                                "category", "Core Concepts"
                        )
                ),

                new Document(
                        """
                        A VectorStore stores documents and their embeddings.
                        It supports similarity searches to retrieve relevant
                        documents based on a user's query.
                        Spring AI provides a common VectorStore abstraction
                        with integrations for databases such as PostgreSQL
                        with pgvector.
                        """,
                        Map.of(
                                "topic", "Spring AI",
                                "subtopic", "Vector Store",
                                "category", "Data Management"
                        )
                )
        );
    }

    public String askAI(String prompt) {
        String template = """
                You are an AI assistant helping a developer.
                
                Rules:
                - Use ONLY the information provided in the context
                - You MAY rephrase, summarize, and explain in natural language
                - Do NOT introduce new concepts or facts
                - If multiple context sections are relevant, combine them into a single explanation
                - If the answer is not present, say "I don't know"
                
                Context:
                {context}
                
                Answer in a friendly, conversational tone.
                """;


        List<Document> documents = vectorStore.similaritySearch(SearchRequest.builder()
                        .query(prompt)
                        .topK(2)
                .build());
        String context = documents.stream()
                .map(document -> document.getText())
                .collect(Collectors.joining("\n\n"));
        PromptTemplate promptTemplate = new PromptTemplate(template);
        String systemPrompt = promptTemplate.render(Map.of("context", context));

        return chatClient.prompt()
                .system(systemPrompt)
                .user(prompt)
                .advisors(
                        new SimpleLoggerAdvisor()
                )
                .call()
                .content();
    }

    public void ingestDataToVectorStore() {
        List<Document> movies = List.of(

                new Document(
                        """
                        The Dark Knight is a 2008 superhero crime thriller
                        directed by Christopher Nolan. Batman protects Gotham
                        City from the Joker, a criminal mastermind.
                        """,
                        Map.of(
                                "movieId", "MOV001",
                                "title", "The Dark Knight",
                                "director", "Christopher Nolan",
                                "releaseYear", 2008,
                                "genre", "Action, Crime, Drama",
                                "rating", 9.0
                        )
                ),

                new Document(
                        """
                        Inception is a 2010 science fiction thriller directed
                        by Christopher Nolan. Dom Cobb is a skilled thief who
                        enters people's dreams to steal secrets and plant ideas.
                        """,
                        Map.of(
                                "movieId", "MOV002",
                                "title", "Inception",
                                "director", "Christopher Nolan",
                                "releaseYear", 2010,
                                "genre", "Sci-Fi, Action, Thriller",
                                "rating", 8.8
                        )
                ),

                new Document(
                        """
                        Interstellar is a 2014 science fiction adventure film
                        directed by Christopher Nolan. A team of astronauts
                        travels through a wormhole to find a habitable planet
                        for humanity.
                        """,
                        Map.of(
                                "movieId", "MOV003",
                                "title", "Interstellar",
                                "director", "Christopher Nolan",
                                "releaseYear", 2014,
                                "genre", "Sci-Fi, Adventure, Drama",
                                "rating", 8.7
                        )
                )
        );
        vectorStore.add(movies);
        vectorStore.add(springAiDocs());
    }
    public List<Document> similaritySearch(String text) {
        return vectorStore.similaritySearch(SearchRequest.builder()
                .query(text)
                        .topK(2)
                        .similarityThreshold(0.4)
                .build());
    }

    public String getJoke(String topic) {

        String systemPrompt = """
            You are a sarcastic joker, you make poetic jokes in 4 lines.
            You don't make jokes about politics.
            Give a joke on the topic: {topic}
            """;

        PromptTemplate promptTemplate = new PromptTemplate(systemPrompt);
        String renderedText = promptTemplate.render(Map.of("topic", topic));

        var response = chatClient.prompt()
                .user(renderedText)
                .advisors(
                        new SimpleLoggerAdvisor()
                )
                .call()
                .entity(Joke.class);

        return response.text();
    }
}
