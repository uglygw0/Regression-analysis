import { GoogleGenerativeAI } from "@google/generative-ai";
import dotenv from 'dotenv';
dotenv.config();

const apiKey = process.env.VITE_GEMINI_API_KEY;
const genAI = new GoogleGenerativeAI(apiKey);

(async () => {
    try {
        // Since there's no direct listModels in the JS SDK's main genAI object easily,
        // we can try fetching models.list via the raw API if needed, 
        // but let's try gemini-1.5-flash-latest first as it's the most common alias.
        const model = genAI.getGenerativeModel({ model: process.env.VITE_GEMINI_MODEL || "gemini-2.5-flash" });
        const result = await model.generateContent("Hi");
        console.log(`${process.env.VITE_GEMINI_MODEL || "gemini-2.5-flash"} success`);
    } catch (e) {
        console.error("gemini-1.5-flash-latest failed:", e.message);
    }
})();
