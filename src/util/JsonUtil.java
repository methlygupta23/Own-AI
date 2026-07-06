package com.yourownai.util;

import java.util.ArrayList;
import java.util.List;

/**
 * Hand-rolled JSON helper. We don't pull in a real JSON library (Jackson,
 * Gson) because the shapes we deal with here are simple and fixed - a
 * flat object with a couple of known fields, or a flat array of numbers.
 * Writing 40 lines of careful parsing is more honest about what's
 * actually happening than hiding it behind a dependency, and it keeps
 * this project buildable with zero external jars.
 *
 * This is NOT a general-purpose JSON parser - it only handles what
 * Ollama's API actually sends/expects. Don't reuse it for arbitrary JSON.
 */
public final class JsonUtil {

    private JsonUtil() {}

    /** Escapes a string so it's safe to embed inside a JSON string value. */
    public static String escape(String s) {
        StringBuilder sb = new StringBuilder();
        for (char c : s.toCharArray()) {
            switch (c) {
                case '"': sb.append("\\\""); break;
                case '\\': sb.append("\\\\"); break;
                case '\n': sb.append("\\n"); break;
                case '\r': sb.append("\\r"); break;
                case '\t': sb.append("\\t"); break;
                default:
                    if (c < 0x20) {
                        sb.append(String.format("\\u%04x", (int) c));
                    } else {
                        sb.append(c);
                    }
            }
        }
        return sb.toString();
    }

    /**
     * Pulls a string field out of a flat JSON object, e.g. extracting
     * "response" from {"response": "hello", "done": true}.
     * Returns null if the field isn't found.
     */
    public static String extractString(String json, String field) {
        String key = "\"" + field + "\"";
        int keyIdx = json.indexOf(key);
        if (keyIdx == -1) return null;

        int colonIdx = json.indexOf(':', keyIdx + key.length());
        if (colonIdx == -1) return null;

        int i = colonIdx + 1;
        while (i < json.length() && Character.isWhitespace(json.charAt(i))) i++;
        if (i >= json.length() || json.charAt(i) != '"') return null;

        StringBuilder sb = new StringBuilder();
        i++; // skip opening quote
        while (i < json.length() && json.charAt(i) != '"') {
            char c = json.charAt(i);
            if (c == '\\' && i + 1 < json.length()) {
                char next = json.charAt(i + 1);
                switch (next) {
                    case 'n': sb.append('\n'); break;
                    case 't': sb.append('\t'); break;
                    case 'r': sb.append('\r'); break;
                    case '"': sb.append('"'); break;
                    case '\\': sb.append('\\'); break;
                    default: sb.append(next);
                }
                i += 2;
            } else {
                sb.append(c);
                i++;
            }
        }
        return sb.toString();
    }

    /**
     * Pulls a numeric array field out of a flat JSON object, e.g. extracting
     * [0.1, 0.2, 0.3] from {"embedding": [0.1, 0.2, 0.3]}.
     * Returns an empty array if the field isn't found.
     */
    public static float[] extractFloatArray(String json, String field) {
        String key = "\"" + field + "\"";
        int keyIdx = json.indexOf(key);
        if (keyIdx == -1) return new float[0];

        int bracketStart = json.indexOf('[', keyIdx);
        if (bracketStart == -1) return new float[0];

        int depth = 0;
        int bracketEnd = -1;
        for (int i = bracketStart; i < json.length(); i++) {
            char c = json.charAt(i);
            if (c == '[') depth++;
            if (c == ']') {
                depth--;
                if (depth == 0) {
                    bracketEnd = i;
                    break;
                }
            }
        }
        if (bracketEnd == -1) return new float[0];

        String inner = json.substring(bracketStart + 1, bracketEnd).trim();
        if (inner.isEmpty()) return new float[0];

        String[] parts = inner.split(",");
        List<Float> values = new ArrayList<>();
        for (String p : parts) {
            values.add(Float.parseFloat(p.trim()));
        }

        float[] result = new float[values.size()];
        for (int i = 0; i < result.length; i++) result[i] = values.get(i);
        return result;
    }

    /**
     * Pulls an integer field out of a flat JSON object, e.g. extracting
     * 5 from {"k": 5}. Returns the given default if the field isn't found.
     */
    public static int extractInt(String json, String field, int defaultValue) {
        String key = "\"" + field + "\"";
        int keyIdx = json.indexOf(key);
        if (keyIdx == -1) return defaultValue;

        int colonIdx = json.indexOf(':', keyIdx + key.length());
        if (colonIdx == -1) return defaultValue;

        int i = colonIdx + 1;
        while (i < json.length() && Character.isWhitespace(json.charAt(i))) i++;

        int start = i;
        while (i < json.length() && (Character.isDigit(json.charAt(i)) || json.charAt(i) == '-')) i++;
        if (start == i) return defaultValue;

        try {
            return Integer.parseInt(json.substring(start, i));
        } catch (NumberFormatException e) {
            return defaultValue;
        }
    }
}