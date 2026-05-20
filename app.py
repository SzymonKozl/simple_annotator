import os
import gradio as gr
import pandas as pd
import ast
from datasets import load_dataset, Dataset
import bleach

# ==========================================
# CONFIGURATION
# ==========================================
CONFIG = {
    "dataset_in": "the-token-architects/llm_judged",   # HF dataset to pull
    "dataset_out": "the-token-architects/annotations_szymon",  # HF dataset name to push to
    "answer_columns": [
        "qwen3_0.6b_replies",
        "qwen3_0.6b_replies_oracle",
        "qwen3_0.6b_replies_baseline",
        "llama3.2_3b_replies",
        "llama3.2_3b_replies_oracle",
        "llama3.2_3b_replies_baseline",
        "qwen3_0.6b_replies_nowiki",
        "qwen3_0.6b_replies_oracle_nowiki",
        "qwen3_0.6b_replies_baseline_nowiki",
        "llama3.2_3b_replies_nowiki",
        "llama3.2_3b_replies_oracle_nowiki",
        "llama3.2_3b_replies_baseline_nowiki"
    ],  # Names of columns to grade
    "annotator_id": "1",                                # Your annotator ID {i}
    "local_file": "annotation_progress.csv"            # Local backup file
}

SCORE_COLS = [f"{col}_human_score_{CONFIG['annotator_id']}" for col in CONFIG["answer_columns"]]

# ==========================================
# DATA LOADING & INITIALIZATION
# ==========================================
print("Loading dataset...")
try:
    hf_ds = load_dataset(CONFIG["dataset_in"], split="train")
    df_orig = hf_ds.to_pandas()
except Exception as e:
    print(f"Error loading from Hugging Face: {e}")
    print("Make sure you are logged in via 'huggingface-cli login'")
    exit(1)

if os.path.exists(CONFIG["local_file"]):
    print(f"Resuming from local backup: {CONFIG['local_file']}")
    df_progress = pd.read_csv(CONFIG["local_file"])
    df_progress["query_id"] = df_progress["query_id"].astype(df_orig["query_id"].dtype)
else:
    print("Starting fresh annotation session...")
    df_progress = pd.DataFrame(columns=["query_id"] + SCORE_COLS)

# ==========================================
# APP LOGIC
# ==========================================
def get_next_index():
    annotated_ids = set(df_progress["query_id"].dropna())
    for idx, row in df_orig.iterrows():
        if row["query_id"] not in annotated_ids:
            return idx
    return None

current_idx = get_next_index()

def parse_reference(val):
    """Safely extracts the first value from the reference string/list."""
    if pd.isna(val) or not val:
        return "N/A"
    
    # If it is stored as a string representation of a list like "['ans1', 'ans2']"
    if isinstance(val, str) and val.startswith("["):
        try:
            val = ast.literal_eval(val)
        except:
            pass
            
    if isinstance(val, list) or hasattr(val, '__iter__') and not isinstance(val, str):
        return val[0] if len(val) > 0 else "N/A"
        
    return str(val)

def load_row_data(idx):
    """Formats data for the GUI at a given row index."""
    if idx is None or idx >= len(df_orig):
        empty_answers = [""] * len(CONFIG["answer_columns"])
        return "### 🎉 All done! No more items to annotate.", "", *empty_answers, gr.update(visible=True)
    
    row = df_orig.iloc[idx]
    
    # Parse the reference column safely
    ref_text = parse_reference(row.get("short_answer", "No reference found"))
    
    query_text = (
        f"## Query ID: {row['query_id']}\n"
        f"### **Query:** {row['query']}\n\n"
        f"> 💡 **Reference Answer:** {ref_text}"
    )
    
    answers_content = []
    for col in CONFIG["answer_columns"]:
        answers_content.append(bleach.clean(f"**[{col}]**\n{row[col]}"))
        
    return bleach.clean(query_text), f"Progress: {len(df_progress)} / {len(df_orig)} items", *answers_content, gr.update(visible=False)

def save_annotation(*scores):
    """Saves current button selections, updates local csv, and moves to next item."""
    global current_idx, df_progress
    
    if current_idx is None:
        return load_row_data(None)
    
    q_id = df_orig.iloc[current_idx]["query_id"]
    
    new_row = {"query_id": q_id}
    for col_name, score in zip(SCORE_COLS, scores):
        # Gracefully handle None if a radio wasn't clicked, defaulting to 0
        new_row[col_name] = 1 if score and "Good" in score else 0
        
    df_progress = df_progress[df_progress["query_id"] != q_id]
    df_progress = pd.concat([df_progress, pd.DataFrame([new_row])], ignore_index=True)
    df_progress.to_csv(CONFIG["local_file"], index=False)
    
    current_idx = get_next_index()
    return load_row_data(current_idx)

def push_to_hf():
    try:
        final_df = df_progress[["query_id"] + SCORE_COLS].copy()
        for col in SCORE_COLS:
            final_df[col] = final_df[col].astype(int)
            
        hf_dataset = Dataset.from_pandas(final_df, preserve_index=False)
        hf_dataset.push_to_hub(CONFIG["dataset_out"])
        return "🚀 Successfully pushed dataset to Hugging Face Hub!"
    except Exception as e:
        return f"❌ Error pushing to Hugging Face: {str(e)}"

# ==========================================
# GRADIO INTERFACE DESIGN
# ==========================================
with gr.Blocks(title="Quick Data Annotator") as demo:
    gr.Markdown("# 📝 Minimalist Binary Annotation Tool")
    
    with gr.Row():
        query_display = gr.Markdown()
        progress_display = gr.Markdown()
        
    gr.Markdown("---")
    
    answer_boxes = []
    radio_buttons = []
    
    for col in CONFIG["answer_columns"]:
        with gr.Group():
            ans_box = gr.Markdown(label=col)
            radio = gr.Radio(
                choices=["Good (1)", "Bad (0)"], 
                label=f"Grade for {col}", 
                value=None
            )
            answer_boxes.append(ans_box)
            radio_buttons.append(radio)
            
    gr.Markdown("---")
    submit_btn = gr.Button("Submit Annotation", variant="primary", size="lg")
    
    push_btn = gr.Button("📤 Push Completed Dataset to Hugging Face", variant="stop", visible=False)
    status_output = gr.Markdown()
    
    demo.load(
        fn=lambda: load_row_data(current_idx), 
        outputs=[query_display, progress_display, *answer_boxes, push_btn]
    )
    
    submit_btn.click(
        fn=save_annotation,
        inputs=radio_buttons,
        outputs=[query_display, progress_display, *answer_boxes, push_btn]
    ).then(
        # The '*' unpacks the list so Gradio applies gr.update() to EACH radio button
        fn=lambda: [gr.update(value=None)] * len(CONFIG["answer_columns"]),
        outputs=radio_buttons
    )
    
    push_btn.click(fn=push_to_hf, outputs=status_output)

if __name__ == "__main__":
    demo.launch()
