# NLP Chatbot Project (Closed-Domain, Retrieval-Based)

## How to Run
1) Install dependencies:
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm

2) Build the training file (first time only):
   python -m src.build_training_pairs

3) Train the chatbot (first time only):
   python train.py

4) Launch the chat app:
   streamlit run app.py

A local link will appear (example: http://localhost:8501). Open it and chat with the bot.
