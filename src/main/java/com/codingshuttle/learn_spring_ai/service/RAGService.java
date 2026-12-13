package com.codingshuttle.learn_spring_ai.service;

import lombok.RequiredArgsConstructor;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.client.advisor.api.MemoryAdvisor;
import org.springframework.ai.chat.client.advisor.vectorstore.VectorStoreChatMemoryAdvisor;
import org.springframework.ai.chat.prompt.PromptTemplate;
import org.springframework.ai.document.Document;
import org.springframework.ai.embedding.EmbeddingModel;
import org.springframework.ai.reader.pdf.PagePdfDocumentReader;
import org.springframework.ai.transformer.splitter.TokenTextSplitter;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.core.io.Resource;
import org.springframework.stereotype.Service;

import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

@Service
@RequiredArgsConstructor
public class RAGService {
    private final ChatClient chatClient;
    private final EmbeddingModel embeddingModel;
    private final VectorStore vectorStore;

    @Value("classpath:embed.pdf")
    Resource pdfFile;

    public String askAIWithAdvisors(String prompt, String userId) {
        return chatClient.prompt()
                .system("")
                .user(prompt)
                .advisors(
                        VectorStoreChatMemoryAdvisor.builder(vectorStore)
                                .defaultTopK(4)
                                .build()
                )
                .advisors(a -> a.param(
                        MemoryAdvisor.CONVERSATION_ID,
                        userId
                ))
                .call()
                .content();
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
                .topK(4)
                        .similarityThreshold(0.4)
                        .filterExpression("file_name == 'embed.pdf'")
                .build());
        String context = documents.stream()
                .map(document -> document.getText())
                .collect(Collectors.joining("\n\n"));
        PromptTemplate promptTemplate = new PromptTemplate(template);
        String systemPrompt = promptTemplate.render(Map.of("context", context));

        return chatClient.prompt()
                .system(systemPrompt)
                .user(prompt)
                .advisors()
                .call()
                .content();
    }

    public void ingestPdfToVectorStore(){
        PagePdfDocumentReader reader = new PagePdfDocumentReader(pdfFile);
        List<Document> pages = reader.get();
        TokenTextSplitter tokenTextSplitter = TokenTextSplitter.builder()
                .withChunkSize(200)
                .build();
        List<Document> chunks = tokenTextSplitter.apply(pages);
        vectorStore.add(chunks);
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


}
