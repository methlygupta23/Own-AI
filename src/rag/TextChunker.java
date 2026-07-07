package com.yourownai.rag;

import java.util.ArrayList;
import java.util.List;

/**
 * Splits long text into smaller overlapping chunks before embedding.
 *
 * Why chunk at all? An embedding model compresses text into a fixed-size
 * vector (e.g. 768 numbers). Feed it an entire book and that vector has
 * to represent EVERYTHING at once - specific details get washed out.
 * Feed it a paragraph, and the vector can actually represent that
 * paragraph's meaning precisely. Smaller, focused chunks -> better,
 * more specific search results later.
 *
 * Why overlap? If a chunk boundary lands in the middle of an important
 * sentence, splitting with no overlap can separate a fact from the
 * context it needs. A small overlap (chunks sharing some words with
 * their neighbor) reduces the chance that meaning gets cut in half.
 */
public final class TextChunker {

    private TextChunker() {}

    /**
     * Splits text into word-based chunks.
     *
     * @param text        the document text
     * @param chunkSize   target number of words per chunk
     * @param overlap     number of words repeated between consecutive chunks
     */
    public static List<String> chunk(String text, int chunkSize, int overlap) {
        if (chunkSize <= 0) throw new IllegalArgumentException("chunkSize must be > 0");
        if (overlap >= chunkSize) throw new IllegalArgumentException("overlap must be smaller than chunkSize");

        String[] words = text.trim().split("\\s+");
        List<String> chunks = new ArrayList<>();

        if (words.length == 0 || (words.length == 1 && words[0].isEmpty())) {
            return chunks;
        }

        int step = chunkSize - overlap;
        for (int start = 0; start < words.length; start += step) {
            int end = Math.min(start + chunkSize, words.length);
            StringBuilder sb = new StringBuilder();
            for (int i = start; i < end; i++) {
                if (i > start) sb.append(' ');
                sb.append(words[i]);
            }
            chunks.add(sb.toString());

            if (end == words.length) break; // reached the end, stop
        }

        return chunks;
    }

    /** Convenience default: ~200 words per chunk, 40 words overlap. */
    public static List<String> chunk(String text) {
        return chunk(text, 200, 40);
    }
}