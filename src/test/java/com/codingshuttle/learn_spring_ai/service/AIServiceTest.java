package com.codingshuttle.learn_spring_ai.service;

import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;

@SpringBootTest
class AIServiceTest {

    @Autowired
    private AIService aiService;

    @Test
    void testAskAI(){
        var response = aiService.askAI("What is Vector Store?");
        System.out.println(response);
    }

    @Test
    void testGetJoke() {
        var joke = aiService.getJoke("Cats");
        System.out.println(joke);
    }

    @Test
    void testGetEmbeddings() {
        var embed = aiService.getEmbedding("This is a big text here");
        System.out.println(embed.length);
        for(float e : embed){
            System.out.print(e + " ");
        }
    }

    @Test
    void testStoreData() {
        aiService.ingestDataToVectorStore();
    }

    @Test
    void similaritySearch() {
        var response = aiService.similaritySearch("super hero crime movie");
        for(var res:  response) {
            System.out.println(res);
        }
    }

}

