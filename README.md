# Sherlock: Real-Time Interview Candidate Identification

An event-driven AI system that analyzes live meeting signals to dynamically identify the interview candidate with high confidence. 

## 🏗 Architecture & Approach

This prototype tackles candidate identification using a **Probabilistic Reasoning Engine**. Instead of relying on a single, spoofable heuristic (like a display name), the system aggregates multiple "weak signals" into a weighted moving average. 

The backend is built with **FastAPI**. It ingests meeting events via a mock webhook stream and broadcasts a calculated state to a frontend dashboard via **WebSockets**.

### Signal Fusion Weights
The system calculates a dynamic confidence score out of 100% based on four core pillars:

1. **Role Signal (40%)**: Powered by Groq's `llama-3.3-70b-versatile`. We analyze speaker transcripts to classify if a person is *answering* questions or *asking* them. (Candidates answer; interviewers ask). If a speaker matches the interviewer email list, they are heavily penalized.
2. **Name Match Signal (25%)**: A fuzzy sequence match comparing the participant's display name against the expected candidate name/email.
3. **Behavioral Signal (20%)**: Combines webcam status (+10%), screen share status (+5% for OFF), and punctuality (+5%).
4. **Speaking Duration (15%)**: Cumulative speaking time relative to the call duration.

### Handling Ambiguity
If the highest normalized confidence score is below `60%`, the system gracefully refuses to guess and outputs an `Uncertain / Ambiguous` state. Once identified, a background LLM task generates a 2-sentence plain-English explanation of *why* the candidate was selected.

---

## 🚀 Setup & Execution

### 1. Prerequisites
* Python 3.9+
* A free [Groq API Key](https://console.groq.com/keys)

### 2. Installation
Clone the repository and set up a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows use `venv\Scripts\activate`
pip install -r requirements.txt
3. Configuration
Create a .env file in the root directory and add the following keys:

GROQ_API_KEY=your_groq_api_key_here
LLM_PROVIDER=groq
LLM_MODEL=llama-3.3-70b-versatile

4. Running the Application
Start the backend application using Uvicorn from your terminal:

uvicorn main:app --reload

Once running, navigate to http://localhost:8000 in your browser to view the live dashboard updating in real-time alongside the mock data generator.

📊 Architecture Diagram
Code snippet
graph TD
    %% Define Nodes
    A[Mock Data Simulator / Meeting Bot] -->|JSON Webhooks| B(FastAPI: /webhook)
    B -->|Queues Events| C{Async Event Bus}
    C -->|Processes Event| D[Fusion Engine]
    
    %% AI Branch
    D -->|Transcript Utterances| E[LLM Client / Queue]
    E <-->|API Call: Classify & Explain| F((Groq Llama-3 API))
    E -->|Returns Labels| D
    
    %% Output Branch
    D -->|Recalculates Confidence| G[(In-Memory State)]
    G -->|Broadcasts Snapshot| H((WebSocket Server))
    H -->|Real-Time JSON| I[Frontend Dashboard UI]