import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# This function loads the model "manually" to avoid version errors
@st.cache_resource
def load_model():
    model_name = "sshleifer/distilbart-cnn-12-6"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model

def main():
    st.title("AI Text Summarizer")
    st.write("Paste your long paragraph below and I'll shorten it for you!")

    # Loading the tools
    tokenizer, model = load_model()

    # Input text box
    user_input = st.text_area("Enter Text Here:", height=200)

    if st.button("Summarize"):
        if user_input.strip():
            with st.spinner("Processing..."):
                # Prepare the text for the model
                inputs = tokenizer(user_input, return_tensors="pt", truncation=True, max_length=1024)
                
                # Generate the summary
                summary_ids = model.generate(
                 inputs["input_ids"], 
    max_length=250,       # Increased for longer summaries
    min_length=80,        # Forced the model to write more
    length_penalty=1.5,   # Higher = longer sentences
    num_beams=6,          # More "beams" = better quality/logic
    no_repeat_ngram_size=3, # PREVENTS copying sentences exactly!
    early_stopping=True
                )
                
                # Convert back to readable text
                summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
                
                st.subheader("Summary:")
                st.success(summary)
        else:
            st.warning("Please paste some text first!")

if __name__ == "__main__":
    main()