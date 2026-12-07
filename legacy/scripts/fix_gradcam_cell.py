import json
import os

with open('notebooks/02_current_colab_pipeline.ipynb.bak', 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Cell 15 is the Grad-CAM visualization cell
cell_15 = nb['cells'][15]
code = ''.join(cell_15['source'])

old_snippet = """if "eval_model" in globals():
    gradcam_model = eval_model
elif "model" in globals():
    gradcam_model = model
else:
    raise NameError(
        "No model found. Make sure your Phase 2 model is loaded "
        "as `model` or `eval_model` before running this cell."
    )"""

new_snippet = """if "eval_model" in globals():
    gradcam_model = eval_model
elif "model" in globals():
    gradcam_model = model
else:
    # Robust fallback: automatically load best_p2.keras checkpoint if not in memory
    ckpt_path = "/content/outputs/best_p2.keras"
    if not os.path.exists(ckpt_path):
        ckpt_path = "outputs/weights/best_p2.keras"
    print(f"[INFO] Model not in memory. Automatically loading checkpoint: {ckpt_path}")
    gradcam_model = tf.keras.models.load_model(
        ckpt_path,
        custom_objects={"AsymmetricLoss": AsymmetricLoss if "AsymmetricLoss" in globals() else tf.keras.losses.Loss},
        compile=False
    )"""

if old_snippet in code:
    code = code.replace(old_snippet, new_snippet)
    cell_15['source'] = [line + '\n' for line in code.splitlines()]
    cell_15['outputs'] = []
    print("Cell 15 fixed successfully!")
else:
    print("WARNING: Pattern not matched in cell 15.")

with open('notebooks/02_current_colab_pipeline.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=2)
print("Updated notebooks/02_current_colab_pipeline.ipynb successfully.")
