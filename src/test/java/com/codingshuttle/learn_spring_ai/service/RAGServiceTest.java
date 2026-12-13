package com.codingshuttle.learn_spring_ai.service;

import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;

@SpringBootTest
class RAGServiceTest {

    @Autowired
    private RAGService ragService;

    @Test
    void testIngestPdfIntoVectorStore() {
        ragService.ingestPdfToVectorStore();
    }

    @Test
    void testAskAI(){
        var response = ragService.askAI("What is Vector Store?");
        System.out.println(response);
    }

}