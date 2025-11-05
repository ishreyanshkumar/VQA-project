import asyncio
import json
import aiohttp
# NOTE: Removed 'from msvcrt import getch' as this is Windows-specific and not used in the async loop.

async def generate_llm_summary(question, vqa_answer, top5_predictions, explanation):
    """
    Calls the Gemini API to generate a fluid, natural language summary
    based on the VQA model's outputs.
    """
    
    # Format the Top-5 predictions for the prompt
    top5_list = [f"- {pred['Answer']} (Confidence: {pred['Probability']})" for pred in top5_predictions]
    top5_str = "\n".join(top5_list)

    # System instruction defines the LLM's role and task
    system_prompt = (
        "You are an AI assistant specialized in Visual Question Answering. "
        "Your task is to synthesize the outputs from a VQA model into a single, comprehensive, and natural-sounding paragraph. "
        "The user will provide a question, the model's top answer, the model's own rationale (explanation), and a list of the top 5 predictions. "
        "Combine all these pieces of information into a fluid, logical, and complete response. "
        "Start by directly answering the question, then use the model's rationale and other predictions to provide context and elaborate on *why* that answer is correct. "
        "Do not just list the inputs; weave them together into a high-quality, logically sound paragraph."
    )

    # User query contains the context for the LLM
    user_query = f"""
    Here is the analysis from my VQA model. Please synthesize this into a single, high-quality paragraph:

    **Original Question:**
    {question}

    **Model's Top Answer:**
    {vqa_answer}

    **Model's Rationale (Explanation):**
    {explanation}

    **Model's Top 5 Predictions:**
    {top5_str}

    **Your Synthesized Response:**
    """

    # --- Gemini API Call ---
    # NOTE: Keep apiKey empty for Canvas environment. If running locally, you must provide your key here.
    apiKey = "AIzaSyDi99tLZ-w_8om3mYrjDMa45E9XXMtj5ag" 
    apiUrl = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-09-2025:generateContent?key={apiKey}"

    payload = {
        "contents": [{ "parts": [{ "text": user_query }] }],
        "systemInstruction": {
            "parts": [{ "text": system_prompt }]
        },
        "generationConfig": {
            "temperature": 0.7,
            "topP": 0.95,
            "maxOutputTokens": 512,
        },
        "tools": [{"google_search": {}}] # Adding search grounding for up-to-date context
    }
    
    # Use a retry mechanism for API calls
    max_retries = 5
    delay = 1.0  # Start with 1 second delay
    for attempt in range(max_retries):
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(apiUrl, json=payload, headers={'Content-Type': 'application/json'}) as response:
                    
                    # Try to read the JSON response, even if the status code is bad
                    try:
                        result = await response.json()
                    except aiohttp.ContentTypeError:
                        error_text = await response.text()
                        if attempt == max_retries - 1:
                            return f"Error: LLM returned non-JSON content. Status: {response.status}. Content: {error_text[:100]}..."
                        # Treat non-JSON response as a temporary failure and retry
                        await asyncio.sleep(delay)
                        delay *= 2
                        continue 

                    # Successful API Call, now check if content exists
                    if 200 <= response.status < 300:
                        candidate = result.get("candidates", [None])[0]
                        if candidate and candidate.get("content", {}).get("parts", [None])[0].get("text"):
                            return candidate["content"]["parts"][0]["text"].strip()
                        else:
                            # Successful status code, but no text content (e.g., blocked or empty response)
                            return "Error: LLM returned an empty or blocked response."
                            
                    elif response.status == 429 or response.status >= 500:
                        # Throttling (429) or Server Error (5xx), wait and retry
                        if attempt == max_retries - 1:
                            return f"Error from LLM API after {max_retries} retries: {response.status}."
                        
                        await asyncio.sleep(delay)
                        delay *= 2 
                        
                    else:
                        # Other client-side error (e.g., 400 Bad Request, API Key issue)
                        return f"Error from LLM API: {response.status} - {result.get('error', {}).get('message', 'Unknown client error')}"
        
        except aiohttp.ClientConnectorError as e:
            # Network connection error
            if attempt == max_retries - 1:
                return f"A network connection error occurred: {e}"
            await asyncio.sleep(delay)
            delay *= 2
        except Exception as e:
            # General unexpected exception
            if attempt == max_retries - 1:
                return f"An unexpected exception occurred during the LLM call: {e}"
            await asyncio.sleep(delay)
            delay *= 2

    return "Error: LLM service is currently unavailable after multiple retries."